"""Panel of the filter in the live window (src/filter_panel.py) and the odometry alone of PoseTracker.

Run from the repository root:   python -m pytest notebooks/test_filter_panel.py -q
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.filter_panel import BLUE, ORANGE, FilterPanel  # noqa: E402
from src.filtering import Calibration, PoseTracker, odometry_step  # noqa: E402
from src.live_view import PANEL_W, LiveView  # noqa: E402
from src.vision import Map  # noqa: E402

CALIB = Calibration(speed_factor=0.35164, wheelbase_mm=94.61)
CAMERA_STD = (3.0, 3.0, np.radians(2.0))
MAP = Map(870.0, 820.0, [np.array([[400.0, 300.0], [500.0, 300.0], [500.0, 400.0], [400.0, 400.0]])])


def drive(tracker, panel, n, left, right, camera, t0=0.0, dt=0.1):
    """n iterations at (left, right) Thymio units; camera(t) gives the camera pose or None."""
    for k in range(n):
        t = t0 + k * dt
        tracker.update(left, right, camera(t), t=t)
        panel.record(tracker, t=t)
    return t0 + n * dt


def test_odometry_alone_is_not_corrected_by_the_camera():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
    assert tracker.odometry_pose is None                         # before the first camera pose
    tracker.update(100, 100, (100.0, 100.0, 0.0), t=0.0)
    odo = np.array([100.0, 100.0, 0.0])
    for k in range(1, 41):                                       # the camera sees the robot go 40 % faster
        tracker.update(100, 100, (100.0 + 1.4 * 3.5164 * k, 100.0, 0.0), t=0.1 * k)
        assert tracker.last_event == "camera"                    # used, never a restart
        odo = odometry_step(odo, 100, 100, 0.1, CALIB)
    assert np.allclose(tracker.odometry_pose, odo)               # wheels only
    assert tracker.pose[0] > odo[0] + 40                         # the filter followed the camera


def test_odometry_alone_starts_again_at_the_camera_after_a_kidnapping():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
    for k in range(20):
        tracker.update(100, 100, (100.0 + 3.5164 * k, 100.0, 0.0), t=0.1 * k)
    k0 = 20
    for k in range(k0, k0 + 3):                                  # moved by hand: 3 rejections, then reset
        tracker.update(0, 0, (600.0, 500.0, 1.0), t=0.1 * k)
    assert tracker.last_event == "reset"
    assert np.allclose(tracker.odometry_pose, tracker.pose)      # starts again where the filter restarted
    odo = tracker.odometry_pose
    for k in range(k0 + 3, k0 + 13):                             # then the wheels only again
        tracker.update(100, 100, (600.0 + 3.5164 * np.cos(1.0) * (k - k0 - 2), 500.0, 1.0), t=0.1 * k)
        odo = odometry_step(odo, 100, 100, 0.1, CALIB)
    assert np.allclose(tracker.odometry_pose, odo)
    # the filter still uses the camera after the restart (delay compensation unchanged)
    assert tracker.last_event == "camera"


def test_panel_records_trails_history_and_splits_both_trails_at_a_reset():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
    panel = FilterPanel()
    panel.record(tracker)                                        # not initialized: nothing
    assert panel.pose is None and panel.odometry_trail == [[]]
    t = drive(tracker, panel, 50, 100, 100, lambda t: (100.0 + 35.164 * t, 100.0, 0.0))
    assert len(panel.filter_trail) == 1 and len(panel.filter_trail[0]) == 50 and len(panel.odometry_trail[0]) == 50
    x_end = 100.0 + 35.164 * 4.9                                 # where the camera saw it last
    t = drive(tracker, panel, 400, 0, 0, lambda t: (x_end, 100.0, 0.0), t0=t)    # 40 s still
    assert panel.history[-1][0] - panel.history[0][0] <= 30.0                   # last 30 s only
    drive(tracker, panel, 5, 0, 0, lambda t: (600.0, 600.0, 1.0), t0=t)         # moved by hand: reset
    assert "reset" in [h[3] for h in panel.history]
    assert len(panel.filter_trail) == 2                          # no line across the jump
    assert np.allclose(panel.filter_trail[1][-1], (600.0, 600.0), atol=1.0)
    assert len(panel.odometry_trail) == 2                        # the odometry alone starts again there too
    assert np.allclose(panel.odometry_trail[1][0], (600.0, 600.0), atol=1.0)


def test_panel_draws_the_filter_and_the_odometry_alone():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
    panel = FilterPanel()
    t = drive(tracker, panel, 30, 100, 100, lambda t: (100.0 + 35.164 * t, 100.0, 0.0))
    drive(tracker, panel, 30, 100, 80, lambda t: None, t0=t)                    # camera hidden: a turn
    img = panel.draw(PANEL_W, 648, MAP, None, [(100.0, 100.0), (800.0, 700.0)])
    assert img.shape == (648, PANEL_W, 3)
    assert (img == ORANGE).all(axis=2).sum() > 50 and (img == BLUE).all(axis=2).sum() > 20
    assert panel.std[0] > 3.0                                    # grew while the camera was hidden
    assert FilterPanel().draw(PANEL_W, 648).shape == (648, PANEL_W, 3)          # no map, no filter yet


class Vision:
    frame = arena = goal = None

    def get_robot_pose(self):
        return None

    def get_goal(self):
        return None


def test_live_view_has_the_panel_on_the_right_and_keeps_the_last_trial_until_the_next():
    view = LiveView(Vision(), show=False)
    view.set_map(MAP)
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
    view.start_trial(None, 1)
    for k in range(10):
        tracker.update(100, 100, (100.0 + 3.5 * k, 100.0, 0.0), t=0.1 * k)
        view.set_state(tracker.pose, None, tracker, None)
    view.end_trial("stopped, 1 s")
    view.refresh()
    scene_w = int(1920 * view.scale)
    assert view.last_image.shape[1] == scene_w + PANEL_W
    assert len(view.panel.odometry_trail[0]) == 10               # still shown after the trial
    view.start_trial(None, 2)
    assert view.panel.odometry_trail == [[]]                     # cleared for the next one
    assert LiveView(Vision(), show=False, panel=False).panel is None
