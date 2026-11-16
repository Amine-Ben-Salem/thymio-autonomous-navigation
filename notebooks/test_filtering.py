"""Filtering tests on a simulated robot and camera (no robot, no camera needed).

Run from the repository root:   python -m pytest notebooks/test_filtering.py -q
"""

import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.filtering import Calibration, PoseEKF, PoseTracker, wrap_angle  # noqa: E402

CALIB = Calibration(speed_factor=0.35164, wheelbase_mm=94.61, motor_speed_var=9.0)
CAMERA_STD = (3.0, 3.0, np.radians(2.0))


def simulate(tracker, segments, seed=0, start=(300.0, 300.0, 0.3), hidden=(), kidnap=None,
             outlier_at=None, first_seen=0.0):
    """Drive a simulated robot through `segments` = [(target_left, target_right, duration)] and feed the
    tracker with the measured speeds and a noisy camera. The camera returns None during the `hidden`
    intervals and before `first_seen`. `kidnap` = (t, (dx, dy, dtheta)) moves the robot by hand once.
    `outlier_at` = t: one wrong camera pose (40 mm off). Returns a log of (t, true, estimate, event, std)."""
    rng = np.random.default_rng(seed)
    f, L = CALIB.speed_factor, CALIB.wheelbase_mm
    true = np.array(start, dtype=float)
    t, log = 0.0, []
    for tl, tr, duration in segments:
        slip = (1 + rng.normal(0, 0.05),) * 2 if tl * tr < 0 else tuple(1 + rng.normal(0, 0.01, 2))
        t_end = t + duration
        while t < t_end:
            dt = rng.uniform(0.05, 0.17) if rng.random() < 0.1 else rng.uniform(0.055, 0.075)
            t += dt
            vl, vr = tl * f * slip[0], tr * f * slip[1]
            d, w = (vl + vr) / 2 * dt, (vr - vl) / L * dt
            true = np.array([true[0] + d * np.cos(true[2]), true[1] + d * np.sin(true[2]), wrap_angle(true[2] + w)])
            if kidnap is not None and t >= kidnap[0]:
                true = true + kidnap[1]
                true[2] = wrap_angle(true[2])
                kidnap = None
            meas_l = tl + rng.normal(0, 3) if tl else -5 + rng.normal(0, 1)
            meas_r = tr + rng.normal(0, 3) if tr else -5 + rng.normal(0, 1)
            cam = None
            if t >= first_seen and not any(a < t < b for a, b in hidden) and rng.random() > 0.1:
                cam = true + rng.normal(0, CAMERA_STD)
                if outlier_at is not None and t >= outlier_at:
                    cam = cam + [40.0, -40.0, 0.0]
                    outlier_at = None
            est = tracker.update(meas_l, meas_r, cam, t=t)
            log.append((t, true.copy(), None if est is None else est.copy(), tracker.last_event, tracker.std))
    return log


def pos_err(entry):
    _, true, est = entry[:3]
    return np.nan if est is None else np.hypot(*(est[:2] - true[:2]))


MISSION = [(100, 100, 6), (-100, 100, 2.1), (100, 100, 5), (0, 0, 1), (100, 60, 6), (100, 100, 4)]


def test_waits_for_the_camera():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD)
    log = simulate(tracker, [(0, 0, 1.0), (100, 100, 3)], first_seen=2.0)
    before = [e for e in log if e[0] < 2.0]
    assert all(e[2] is None and e[3] == "waiting" for e in before)
    assert not np.isnan(log[-1][2]).any() and pos_err(log[-1]) < 10


def test_tracks_through_an_occlusion():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD)
    hidden = (8.0, 15.0)
    log = simulate(tracker, MISSION, hidden=[hidden])
    t = np.array([e[0] for e in log])
    sx = np.array([np.nan if e[4] is None else e[4][0] for e in log])
    errs = np.array([pos_err(e) for e in log])
    seen_before = (t > 1) & (t < hidden[0])
    occluded = (t > hidden[0]) & (t < hidden[1])
    after = t > hidden[1] + 1
    assert np.nanmean(errs[seen_before]) < 5
    assert errs[occluded].max() < 40, "odometry alone keeps the robot close during 7 s"
    assert sx[occluded][-1] > 3 * np.nanmean(sx[seen_before]), "uncertainty grows without the camera"
    assert errs[after].mean() < 5 and sx[after].mean() < 2 * np.nanmean(sx[seen_before]), "and shrinks when it is back"


def test_single_wrong_camera_pose_is_ignored():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD)
    log = simulate(tracker, MISSION, outlier_at=5.0)
    events = [e[3] for e in log]
    i_outlier = next(i for i, e in enumerate(log) if e[0] >= 5.0 and e[3] in ("camera", "rejected"))
    assert events[i_outlier] == "rejected" and "reset" not in events
    # (a correct pose can also fall just above the gate now and then: 1 in 1000 in theory, it is only skipped)
    assert max(pos_err(e) for e in log if e[0] > 1) < 10


def test_robot_moved_by_hand_resets_on_the_camera():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD)
    log = simulate(tracker, MISSION, kidnap=(6.5, (150.0, -80.0, 1.0)))
    events = [e[3] for e in log]
    assert "reset" in events
    i_reset = events.index("reset")
    assert log[i_reset][0] - 6.5 < 1.0, "reset within a few camera frames"
    assert max(pos_err(e) for e in log[i_reset + 1:]) < 10


def test_long_pause_is_clipped():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, max_dt=0.5)
    tracker.update(100, 100, (0.0, 0.0, 0.0), t=0.0)
    pose = tracker.update(100, 100, None, t=3.0)       # the program froze 3 s
    assert tracker.n_long_dt == 1
    assert pose[0] == pytest.approx(100 * CALIB.speed_factor * 0.5)


def test_first_step_uses_time_since_previous_call():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD)
    tracker.update(0, 0, None, t=0.0)                   # waiting for the camera
    tracker.update(0, 0, (0.0, 0.0, 0.0), t=10.0)       # starts 10 s later
    pose = tracker.update(100, 100, None, t=10.1)
    assert pose[0] == pytest.approx(100 * CALIB.speed_factor * 0.1)


def test_innovation_distance_and_angle_wrap():
    ekf = PoseEKF(CALIB, (0.0, 0.0, np.radians(179)), initial_std=(5, 5, np.radians(2)),
                  camera_std=(5, 5, np.radians(2)))
    near = ekf.innovation_distance((0.0, 0.0, np.radians(-179)))    # 2 deg apart, across +-pi
    far = ekf.innovation_distance((100.0, 0.0, np.radians(179)))
    assert near < 1.0 and far > 100


def test_with_mock_vision():
    """The real vision API plugs in directly (MockVision: same API as Vision, no camera)."""
    from src.vision import MockVision
    vision, tracker = MockVision(), PoseTracker(CALIB)
    poses = []
    t_end = time.monotonic() + 0.5
    while time.monotonic() < t_end:
        pose = tracker.update(0, 0, vision.get_robot_pose())
        poses.append(pose)
        time.sleep(0.02)
    assert tracker.initialized and poses[-1] is not None
    assert np.hypot(*(poses[-1][:2] - np.array(vision.true_pose(time.time() - vision.t0))[:2])) < 30
