"""Public interface of the vision module.

    vision = Vision()                 # opens the camera
    vision.setup()                    # waits until the 4 corner markers are seen
    world_map = vision.build_map()    # once, robot and goal OFF the arena
    pose = vision.get_robot_pose()    # (x, y, theta) in mm, mm, rad  or None
    goal = vision.get_goal()          # (x, y) in mm                  or None
    vision.close()

get_robot_pose() returns None when there is no usable measurement:
  * no new camera frame since the last call (a frame is never used twice),
  * the robot marker is not detected (camera hidden, blur, occlusion),
  * the marker does not look like a square of the right size once mapped to mm
    (partly hidden or blurred -> the pose would be wrong),
  * the pose falls outside the arena,
  * the camera moved while a corner marker is hidden (mapping not trustworthy).
The reason of the last None is in vision.status["reason"].
vision.t_capture is the capture time (time.monotonic()) of the image the last
pose comes from, so the filter can measure the camera delay and compensate it.

The pixel -> mm mapping is recomputed on every frame where the 4 corner
markers are visible, so a hand-held or bumped camera is fine; otherwise the
last good mapping is kept.
"""

import time

import numpy as np

from . import config
from .camera import Camera
from .geometry import ArenaFrame, corner_marker_world, inside_arena, marker_pose, wrap_angle
from .map_builder import Map, build_map
from .markers import detect


class Vision:
    def __init__(self, source=None):
        """source: anything with .latest() -> (frame, frame_id, t). Default: the camera."""
        self.source = source if source is not None else Camera()
        self.arena = None           # ArenaFrame (pixel <-> mm), None until the 4 corners are seen
        self.frame = None           # last analysed image
        self.detections = {}        # its markers: {id: (4, 2) pixel corners}
        self.goal = None            # last seen goal (x, y), kept when the goal is hidden
        self.status = {"reason": "not started"}
        self.t_capture = None       # time.monotonic() when self.frame was captured
        self._processed_id = -1     # last frame that was analysed
        self._returned_id = -1      # last frame whose robot pose was handed out
        self._robot = None          # (x, y, theta) of the last analysed frame, or None

    # ------------------------------------------------------------------ setup
    def setup(self, timeout=10.0):
        """Block until the 4 corner markers have been seen once."""
        if hasattr(self.source, "wait_first_frame"):
            self.source.wait_first_frame()
        t0 = time.monotonic()
        while self.arena is None:
            self._update()
            if self.arena is None:
                if time.monotonic() - t0 > timeout:
                    seen = sorted(self.detections)
                    raise RuntimeError(f"Corner markers {list(config.CORNER_IDS)} not all visible (seen: {seen}).")
                time.sleep(0.03)

    def build_map(self) -> Map:
        """Build the static obstacle map from the newest frame. Call once, arena empty."""
        self._update()
        if self.arena is None:
            raise RuntimeError("Call setup() first: corner markers not found.")
        return build_map(self.frame, self.arena, self.detections)

    # ------------------------------------------------------------------ outputs
    def get_robot_pose(self):
        self._update()
        if self._processed_id == self._returned_id:
            self.status["reason"] = "no new frame"
            return None
        self._returned_id = self._processed_id
        return self._robot

    def get_goal(self):
        """Last seen goal (x, y), even if it is now hidden (e.g. by the robot on top of it)."""
        self._update()
        return self.goal

    # ------------------------------------------------------------------ internals
    def _update(self):
        frame, frame_id, t = self.source.latest()
        if frame is None or frame_id == self._processed_id:
            return
        self.frame, self.t_capture = frame, t
        self._processed_id = frame_id

        det = detect(frame)
        self.detections = det
        h, w = frame.shape[:2]
        new_arena = ArenaFrame.from_detections(det, (w, h))
        if new_arena is not None:
            self.arena = new_arena
        if self.arena is None:
            self._robot = None
            self.status["reason"] = "corner markers not found yet"
            return
        if new_arena is None and self._camera_moved(det):
            # A corner marker is hidden AND the visible ones moved: the old
            # mapping is wrong for this frame, so no pose rather than a wrong one.
            self._robot = None
            self.status["reason"] = "camera moved and a corner marker is hidden"
            return

        if config.GOAL_ID in det:
            gx, gy, _, ok, _ = marker_pose(self.arena, det[config.GOAL_ID],
                                           config.GOAL_MARKER_HEIGHT_MM, config.GOAL_SIZE_MM)
            if ok and inside_arena(gx, gy):
                self.goal = (gx, gy)

        self._robot = self._robot_pose(det)

    def _camera_moved(self, det):
        """Do the visible corner markers still map to their known positions?"""
        seen = [i for i in config.CORNER_IDS if i in det]
        if not seen:
            return False  # nothing to compare with: keep the last mapping
        pts = self.arena.to_floor(np.array([det[i].mean(axis=0) for i in seen]))
        ref = np.array([corner_marker_world(i).mean(axis=0) for i in seen])
        return np.max(np.linalg.norm(pts - ref, axis=1)) > config.CAMERA_MOVED_MM

    def _robot_pose(self, det):
        if config.ROBOT_ID not in det:
            self.status["reason"] = "robot marker not detected"
            return None
        x, y, theta, ok, info = marker_pose(self.arena, det[config.ROBOT_ID],
                                            config.ROBOT_MARKER_HEIGHT_MM, config.ROBOT_SIZE_MM)
        if not ok:
            self.status["reason"] = (f"marker deformed (size err {info['size_err']:.0%}, "
                                     f"square err {info['square_err']:.0%})")
            return None
        c, s = np.cos(theta), np.sin(theta)
        dx, dy = config.MARKER_TO_AXLE_MM
        x, y = x + c * dx - s * dy, y + s * dx + c * dy
        if not inside_arena(x, y):
            self.status["reason"] = "pose outside the arena"
            return None
        self.status["reason"] = "ok"
        return (float(x), float(y), float(wrap_angle(theta)))

    def close(self):
        if hasattr(self.source, "close"):
            self.source.close()


class StaticSource:
    """Feeds images you choose (photos, synthetic tests) instead of the camera.
    Each call to set() counts as a new frame."""

    def __init__(self, frame=None):
        self.frame, self.frame_id = frame, (0 if frame is not None else -1)
        self.t = time.monotonic()

    def set(self, frame):
        self.frame, self.frame_id, self.t = frame, self.frame_id + 1, time.monotonic()

    def latest(self):
        return self.frame, self.frame_id, self.t


class MockVision:
    """Same API as Vision, no camera: a scripted robot for testing other modules.

    The robot drives around a rectangle at ~50 mm/s. Gaussian noise
    (sigma 2 mm, 1 deg) is added, and the camera is 'hidden' (None) for 2 s
    every 10 s. A new measurement is available at 30 Hz. To change these,
    set the constants on the instance, e.g. mv = MockVision(); mv.NOISE_MM = 5.0
    """

    NOISE_MM = 2.0          # sigma on x and y
    NOISE_DEG = 1.0         # sigma on theta
    HIDDEN_EVERY_S = 10.0   # the camera is hidden for HIDDEN_FOR_S seconds every HIDDEN_EVERY_S
    HIDDEN_FOR_S = 2.0

    def __init__(self):
        self.t0 = time.time()       # start of the scripted motion: true_pose(time.time() - t0)
        self.rng = np.random.default_rng(0)
        self._last_frame = -1
        self.status = {"reason": "mock"}
        self.t_capture = None
        self.corners = np.array([[200.0, 120.0], [1040.0, 120.0], [1040.0, 450.0], [200.0, 450.0]])

    def setup(self, timeout=10.0):
        pass

    def build_map(self):
        obstacles = [np.array([[450.0, 200.0], [650.0, 200.0], [650.0, 380.0], [450.0, 380.0]]),
                     np.array([[800.0, 300.0], [900.0, 250.0], [950.0, 400.0]])]
        return Map(config.ARENA_W_MM, config.ARENA_H_MM, obstacles)

    def true_pose(self, t):
        seg = np.linalg.norm(np.roll(self.corners, -1, axis=0) - self.corners, axis=1)
        d = (50.0 * t) % seg.sum()
        i = int(np.searchsorted(np.cumsum(seg), d, side="right"))
        a, b = self.corners[i], self.corners[(i + 1) % 4]
        f = (d - (np.cumsum(seg)[i] - seg[i])) / seg[i]
        p = a + f * (b - a)
        return p[0], p[1], np.arctan2(*(b - a)[::-1])

    def get_robot_pose(self):
        now = time.time()
        t = now - self.t0
        frame = int(t * 30)
        if frame == self._last_frame:
            self.status["reason"] = "no new frame"
            return None
        self._last_frame = frame
        self.t_capture = time.monotonic() - (t - frame / 30.0)  # when this 30 Hz frame was 'taken'
        if (t % self.HIDDEN_EVERY_S) > self.HIDDEN_EVERY_S - self.HIDDEN_FOR_S:
            self.status["reason"] = "robot marker not detected"
            return None
        x, y, th = self.true_pose(t)
        n = self.rng.normal(size=3)
        self.status["reason"] = "ok"
        return (x + n[0] * self.NOISE_MM, y + n[1] * self.NOISE_MM,
                float(wrap_angle(th + n[2] * np.radians(self.NOISE_DEG))))

    def get_goal(self):
        return (1100.0, 500.0)

    def close(self):
        pass
