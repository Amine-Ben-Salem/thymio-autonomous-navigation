"""Pose tracking for the main loop: wheel speeds + camera pose -> filtered pose.

    from src.filtering import PoseTracker, load_calibration
    from src.vision import Vision

    tracker = PoseTracker(load_calibration(thymio_name=node.props["name"]))
    vision = Vision(); vision.setup()
    while True:
        left, right = node.v.motor.left.speed, node.v.motor.right.speed
        pose = tracker.update(left, right, vision.get_robot_pose())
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
- Bad camera poses: a camera pose too far from the prediction compared with the uncertainty of both
  (innovation distance above `gate`) is ignored. If this happens `reset_after` times in a row, the robot
  was really moved (kidnapping, e.g. moved by hand) and the filter restarts at the camera pose.
"""
import time
from typing import Optional, Sequence

from .ekf import DEFAULT_CAMERA_STD, PoseEKF
from .odometry import Calibration

GATE = 16.3          # chi-square, 3 degrees of freedom, 99.9 %: a correct measurement is above it 1 time in 1000
RESET_AFTER = 3      # consecutive rejected camera poses before restarting the filter on the camera
MAX_DT = 0.5         # s; normal steps are 0.05-0.2 s


class PoseTracker:
    def __init__(self, calib: Calibration, camera_std: Sequence[float] = DEFAULT_CAMERA_STD,
                 gate: float = GATE, reset_after: int = RESET_AFTER, max_dt: float = MAX_DT, **ekf_kwargs):
        """ekf_kwargs are passed to PoseEKF (k_distance, k_turn, k_drift, initial_std)."""
        self.calib = calib
        self.camera_std = tuple(camera_std)
        self.gate, self.reset_after, self.max_dt = gate, reset_after, max_dt
        self.ekf_kwargs = ekf_kwargs
        self.ekf: Optional[PoseEKF] = None
        self.t_prev: Optional[float] = None
        self.rejected_in_a_row = 0
        # What happened at the last call, for display and logs:
        # "waiting" (no camera pose yet), "init", "camera" (pose used), "no camera" (None),
        # "rejected" (camera pose ignored), "reset" (restarted on the camera)
        self.last_event = "waiting"
        self.last_distance = None        # innovation distance of the last camera pose
        self.n_long_dt = 0               # number of clipped dt (pauses of the program)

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

    def update(self, left_raw: float, right_raw: float, camera_pose: Optional[Sequence[float]],
               t: Optional[float] = None):
        """One iteration: measured wheel speeds (Thymio units) and the camera pose (or None).
        `t` is the time of the speed reading (default: now, time.monotonic()).
        Returns the estimated pose (x, y, theta), or None while the camera has not seen the robot."""
        t = time.monotonic() if t is None else t
        dt = None if self.t_prev is None else t - self.t_prev
        self.t_prev = t

        if self.ekf is None:
            if camera_pose is None:
                self.last_event = "waiting"
                return None
            kwargs = {"initial_std": self.camera_std, **self.ekf_kwargs}
            self.ekf = PoseEKF(self.calib, camera_pose, camera_std=self.camera_std, **kwargs)
            self.last_event = "init"
            return self.ekf.pose

        if dt > self.max_dt:
            dt = self.max_dt
            self.n_long_dt += 1
        self.ekf.predict(left_raw, right_raw, dt)

        if camera_pose is None:
            self.last_event = "no camera"
            return self.ekf.pose

        self.last_distance = self.ekf.innovation_distance(camera_pose)
        if self.last_distance <= self.gate:
            self.ekf.update(camera_pose)
            self.rejected_in_a_row = 0
            self.last_event = "camera"
        else:
            self.rejected_in_a_row += 1
            self.last_event = "rejected"
            if self.rejected_in_a_row >= self.reset_after:
                self.ekf.reset(camera_pose)
                self.rejected_in_a_row = 0
                self.last_event = "reset"
        return self.ekf.pose
