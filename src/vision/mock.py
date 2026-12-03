"""MockVision: the API of Vision without a camera, for testing the other modules."""

import time

import numpy as np

from . import config
from .geometry import wrap_angle
from .map_builder import Map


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
        self.corners = np.array([[150.0, 120.0], [720.0, 120.0], [720.0, 700.0], [150.0, 700.0]])

    def setup(self, timeout=10.0):
        pass

    def build_map(self):
        obstacles = [np.array([[300.0, 250.0], [500.0, 250.0], [500.0, 430.0], [300.0, 430.0]]),
                     np.array([[520.0, 480.0], [620.0, 440.0], [650.0, 590.0]])]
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
        return (780.0, 740.0)

    def close(self):
        pass
