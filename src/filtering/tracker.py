"""Pose tracking for the main loop: wheel speeds + camera pose -> filtered pose.

    from src.filtering import PoseTracker, load_calibration
    from src.vision import Vision

    tracker = PoseTracker(load_calibration(thymio_name=node.props["name"]))
    vision = Vision(); vision.setup()
    while True:
        left, right = node.v.motor.left.speed, node.v.motor.right.speed
        pose = tracker.update(left, right, vision.get_robot_pose(), t_camera=vision.t_capture)
        if pose is None:            # the camera has not seen the robot yet: do not move
            ...
        x, y, theta = pose          # tracker.std, tracker.P: its uncertainty
        ...                         # global navigation, motion control, FSM
        await client.sleep(0.05)

What it adds around PoseEKF:
- Start: the filter starts at the first camera pose. Until then update() returns None.
- dt: measured with time.monotonic() between two calls, so the first prediction uses the time since the
  previous call (never since the creation of the tracker), and a long pause of the program (> max_dt)
  is clipped instead of being integrated at the speed of one sample.
- Camera delay: a camera pose describes the robot when the image was taken, not now. With t_camera
  (vision.t_capture, same clock: time.monotonic()), the motion measured by the odometry since that time
  is added to the camera pose before the update. `camera_extra_delay` adds the part of the delay that
  t_capture does not see (the webcam itself, before OpenCV receives the image; 70 ms measured).
- Camera accuracy: it depends on where the robot is (measured on the final arena, see camera_std_at):
  each camera pose is used with the standard deviation of its place.
- Bad camera poses: a camera pose too far from the prediction compared with the uncertainty of both
  (innovation distance above `gate`) is ignored. If this happens `reset_after` times in a row, the robot
  was really moved (kidnapping, e.g. moved by hand) and the filter restarts at the camera pose.
- Log: with `log_path` (e.g. new_log_path("fsm")), every call is written to a CSV file, in the format of
  notebooks/tracker_live.py, so that a real run can be replayed with notebooks/tune_filter.py. Rows are
  written immediately: a crash keeps everything before it. Call close() at the end.
"""
import bisect
import csv
import datetime
import os
import time
from collections import deque
from typing import Callable, Optional, Sequence

import numpy as np

from .ekf import PoseEKF
from .odometry import Calibration, odometry_step, wrap_angle

GATE = 16.3              # chi-square, 3 degrees of freedom, 99.9 %: a correct measurement is above it 1 time in 1000
RESET_AFTER = 3          # consecutive rejected camera poses before restarting the filter on the camera
MAX_DT = 0.5             # s; normal steps are 0.05-0.2 s
# s, delay of the webcam before t_capture (exposure, compression, USB). AUKEY 1080p webcam, measured
# 2026-11-18 with notebooks/webcam_check.py --latency: 94 ms median from the screen flash, minus ~20 ms
# of the screen itself.
CAMERA_EXTRA_DELAY = 0.07
MAX_CAMERA_AGE = 1.0     # s; an older (or future) t_camera is a clock problem: the pose is used as is
# Floor of the standard deviations after a camera update (x, y [mm], theta [rad]), tuned on the live runs
# of 2026-11-18 with notebooks/tune_filter.py.
MIN_STD = (3.0, 3.0, np.radians(1.5))
HISTORY_S = 2.0          # s of odometry kept to compensate the camera delay

# Accuracy of the camera position on the final arena (2026-12-01, notebooks/vision_measurements.ipynb of
# branch vision-tests): the goal marker put at 2 points, its centre measured with a tape from the corner
# markers. Error of the camera (vision - tape): 4.6 mm at (22, 136) mm, near the camera; 27.2 mm at
# (850, 700) mm, at the far end. The error is the same from one image to the next (not noise) and grows with
# the distance to the camera, i.e. with y. The standard deviation of x and of y is interpolated linearly in
# y between these two points and kept constant outside them (no extrapolation beyond the measurements).
# The size of the error is used for each axis: conservative (the filter trusts the camera a bit less than
# it could). Assumption: the error depends on y only (the far point is also near the right edge; a point
# near the camera on the right was not measured). Heading: not measured, 3 deg as before.
CAMERA_STD_POINTS = ((136.0, 4.6), (700.0, 27.2))      # (y [mm], std of x and y [mm])
CAMERA_STD_THETA = np.radians(3.0)                     # rad


def camera_std_at(y: float):
    """Standard deviation (x [mm], y [mm], theta [rad]) of a camera pose at height y [mm] in the arena."""
    (y0, s0), (y1, s1) = CAMERA_STD_POINTS
    s = float(np.interp(y, [y0, y1], [s0, s1]))         # constant below y0 and above y1
    return (s, s, CAMERA_STD_THETA)

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "tracker_logs")
LOG_FIELDS = ["t", "speed_left", "speed_right", "target_left", "target_right", "camera_hidden",
              "cam_x", "cam_y", "cam_theta", "cam_t_capture", "est_x", "est_y", "est_theta",
              "std_x", "std_y", "std_theta", "event", "camera_age"]


def new_log_path(prefix="fsm"):
    """data/tracker_logs/<prefix>_<date>_<time>.csv"""
    return os.path.normpath(os.path.join(LOG_DIR, f"{prefix}_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"))


def relative_motion(pose_from, pose_to):
    """Motion from pose_from to pose_to, expressed in the frame of pose_from (forward, left, turn)."""
    dx, dy = pose_to[0] - pose_from[0], pose_to[1] - pose_from[1]
    c, s = np.cos(pose_from[2]), np.sin(pose_from[2])
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap_angle(pose_to[2] - pose_from[2])])


def apply_motion(pose, motion):
    """Move `pose` by a motion (forward, left, turn) expressed in its own frame."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.array([pose[0] + c * motion[0] - s * motion[1],
                     pose[1] + s * motion[0] + c * motion[1],
                     wrap_angle(pose[2] + motion[2])])


class PoseTracker:
    def __init__(self, calib: Calibration, camera_std: Optional[Sequence[float]] = None,
                 gate: float = GATE, reset_after: int = RESET_AFTER, max_dt: float = MAX_DT,
                 camera_extra_delay: float = CAMERA_EXTRA_DELAY, min_std: Optional[Sequence[float]] = MIN_STD,
                 log_path: Optional[str] = None, extra_fields: Sequence[str] = (), **ekf_kwargs):
        """ekf_kwargs are passed to PoseEKF (k_distance, k_turn, k_drift, initial_std).

        camera_std: standard deviation (x [mm], y [mm], theta [rad]) of every camera pose, the same in the
        whole arena (tests, notebooks/tune_filter.py). None (default, main.py): it depends on the place of
        the pose, camera_std_at(y).

        log_path: CSV file where every call to update() is written (None: no log).
        extra_fields: names of extra numeric columns, given to update() as `extra` (e.g. the proximity and
        ground sensors in main.py, to replay the FSM with notebooks/replay_fsm.py).

        min_std: floor of the standard deviations (x [mm], y [mm], theta [rad]) after a camera update.
        At 15 images per second the filter averages the camera and its uncertainty drops far below the
        error of one image, as if every image had an independent error; part of the camera error is the
        same from one image to the next (lens distortion, arena measurements), so averaging does not
        remove it. Default: MIN_STD; None: no floor."""
        self.calib = calib
        self.camera_std = None if camera_std is None else tuple(camera_std)
        self.camera_std_of: Callable = ((lambda pose: self.camera_std) if camera_std is not None
                                        else (lambda pose: camera_std_at(pose[1])))
        self.last_camera_std = None      # standard deviation used for the last camera pose
        self.min_var = None if min_std is None else np.square(np.asarray(min_std, dtype=float))
        self.gate, self.reset_after, self.max_dt = gate, reset_after, max_dt
        self.camera_extra_delay = camera_extra_delay
        self.ekf_kwargs = ekf_kwargs
        self.ekf: Optional[PoseEKF] = None
        self.t_prev: Optional[float] = None
        self.rejected_in_a_row = 0
        # Odometry alone (no camera), only used for the motion between two times: (t, pose). Never moved to
        # the camera, else the motion over a restart would be wrong
        self._odo = None
        self._history = deque()
        # Odometry alone shown to the user (odometry_pose): the same wheels, restarted with the filter
        self._alone = None
        # What happened at the last call, for display and logs:
        # "waiting" (no camera pose yet), "init", "camera" (pose used), "no camera" (None),
        # "rejected" (camera pose ignored), "reset" (restarted on the camera)
        self.last_event = "waiting"
        self.last_distance = None        # innovation distance of the last camera pose
        self.last_camera_age = None      # s between the capture of the last image and now
        self.n_long_dt = 0               # number of clipped dt (pauses of the program)
        self.n_bad_camera_time = 0       # camera poses whose t_camera was unusable (not compensated)
        self.log_path, self._log_file, self._log = log_path, None, None
        self.extra_fields = list(extra_fields)
        if log_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
            self._log_file = open(log_path, "w", newline="", buffering=1)     # line-buffered
            self._log = csv.writer(self._log_file)
            self._log.writerow(LOG_FIELDS + self.extra_fields)

    def close(self):
        """Close the log file (if any)."""
        if self._log_file is not None:
            self._log_file.close()
            self._log_file, self._log = None, None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def initialized(self) -> bool:
        return self.ekf is not None

    @property
    def pose(self):
        return None if self.ekf is None else self.ekf.pose

    @property
    def std(self):
        return None if self.ekf is None else self.ekf.std

    @property
    def P(self):
        return None if self.ekf is None else self.ekf.P.copy()

    @property
    def odometry_pose(self):
        """Pose given by the odometry alone: the wheels integrated from the first camera pose, never corrected
        by the camera, except when the filter restarts on the camera ("reset": the robot was moved by hand,
        kidnapping), where it starts again from the camera pose as at the start of a trial. None before the
        first camera pose. Its gap with `pose` shows how the odometry drifts."""
        return None if self._alone is None else self._alone.copy()

    def update(self, left_raw: float, right_raw: float, camera_pose: Optional[Sequence[float]],
               t: Optional[float] = None, t_camera: Optional[float] = None, targets: Optional[Sequence] = None,
               extra: Optional[Sequence] = None):
        """One iteration: measured wheel speeds (Thymio units) and the camera pose (or None).
        `t` is the time of the speed reading (default: now, time.monotonic()).
        `t_camera` is the capture time of the camera image (vision.t_capture), same clock; None = now.
        `targets`: (left, right) motor commands, only written to the log.
        `extra`: values of the extra_fields, only written to the log.
        Returns the estimated pose (x, y, theta), or None while the camera has not seen the robot."""
        t = time.monotonic() if t is None else t
        pose = self._update(left_raw, right_raw, camera_pose, t, t_camera)
        if self._log is not None:
            cam = tuple(camera_pose) if camera_pose is not None else (None, None, None)
            tl, tr = targets if targets is not None else (None, None)
            std = self.std if self.initialized else (None, None, None)
            more = list(extra) if extra is not None else [None] * len(self.extra_fields)
            self._log.writerow([t, left_raw, right_raw, tl, tr, 0, *cam,
                                t_camera if camera_pose is not None else None,
                                *(pose if pose is not None else (None, None, None)), *std,
                                self.last_event, self.last_camera_age, *more])
        return pose

    def _update(self, left_raw, right_raw, camera_pose, t, t_camera):
        dt = None if self.t_prev is None else t - self.t_prev
        self.t_prev = t

        if self.ekf is None:
            if camera_pose is None:
                self.last_event = "waiting"
                return None
            std = self.last_camera_std = self.camera_std_of(camera_pose)
            kwargs = {"initial_std": std, **self.ekf_kwargs}
            self.ekf = PoseEKF(self.calib, camera_pose, camera_std=std, **kwargs)
            self._odo = self._alone = self.ekf.pose
            self._remember(t)
            self.last_event = "init"
            return self.ekf.pose

        if dt > self.max_dt:
            dt = self.max_dt
            self.n_long_dt += 1
        self.ekf.predict(left_raw, right_raw, dt)
        self._odo = odometry_step(self._odo, left_raw, right_raw, dt, self.calib)
        self._alone = odometry_step(self._alone, left_raw, right_raw, dt, self.calib)
        self._remember(t)

        if camera_pose is None:
            self.last_event = "no camera"
            return self.ekf.pose

        z = self._compensate_delay(np.asarray(camera_pose, dtype=float), t, t_camera)
        std = self.last_camera_std = self.camera_std_of(z)
        self.last_distance = self.ekf.innovation_distance(z, std)
        if self.last_distance <= self.gate:
            self.ekf.update(z, std)
            self.rejected_in_a_row = 0
            self.last_event = "camera"
        else:
            self.rejected_in_a_row += 1
            self.last_event = "rejected"
            if self.rejected_in_a_row >= self.reset_after:
                self.ekf.reset(z, std)
                self._alone = self.ekf.pose          # the odometry alone starts again here too
                self.rejected_in_a_row = 0
                self.last_event = "reset"
        self._apply_floor()
        return self.ekf.pose

    def _apply_floor(self):
        """Raise the variances below min_std² up to it (adds to the diagonal, keeps P positive)."""
        if self.min_var is None:
            return
        missing = np.clip(self.min_var - np.diag(self.ekf.P), 0.0, None)
        if missing.any():
            self.ekf.P = self.ekf.P + np.diag(missing)

    # ------------------------------------------------------------------ camera delay
    def _remember(self, t):
        self._history.append((t, self._odo.copy()))
        while self._history and self._history[0][0] < t - HISTORY_S:
            self._history.popleft()

    def _odometry_at(self, t_query):
        """Odometry pose at time t_query, interpolated in the history."""
        times = [h[0] for h in self._history]
        i = bisect.bisect_right(times, t_query)
        if i == 0:
            return self._history[0][1]
        if i == len(times):
            return self._history[-1][1]
        (t0, p0), (t1, p1) = self._history[i - 1], self._history[i]
        a = (t_query - t0) / (t1 - t0)
        return apply_motion(p0, a * relative_motion(p0, p1))

    def _compensate_delay(self, z, t_now, t_camera):
        """Camera pose taken at t_camera - camera_extra_delay -> moved to t_now with the odometry."""
        if t_camera is None:
            self.last_camera_age = None
            t_taken = t_now - self.camera_extra_delay
        else:
            self.last_camera_age = t_now - t_camera
            if not 0.0 <= self.last_camera_age <= MAX_CAMERA_AGE:
                self.n_bad_camera_time += 1      # not the same clock, or a frozen camera: no compensation
                return z
            t_taken = t_camera - self.camera_extra_delay
        if t_taken >= t_now:
            return z
        motion = relative_motion(self._odometry_at(t_taken), self._odo)
        return apply_motion(z, motion)
