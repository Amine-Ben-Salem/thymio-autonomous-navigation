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
from src.filtering.tracker import MIN_STD  # noqa: E402

CALIB = Calibration(speed_factor=0.35164, wheelbase_mm=94.61)
CAMERA_STD = (3.0, 3.0, np.radians(2.0))


def simulate(tracker, segments, seed=0, start=(300.0, 300.0, 0.3), hidden=(), kidnap=None,
             outlier_at=None, first_seen=0.0, camera_delay=0.0, give_capture_time=True):
    """Drive a simulated robot through `segments` = [(target_left, target_right, duration)] and feed the
    tracker with the measured speeds and a noisy camera. The camera returns None during the `hidden`
    intervals and before `first_seen`. `kidnap` = (t, (dx, dy, dtheta)) moves the robot by hand once.
    `outlier_at` = t: one wrong camera pose (40 mm off). `camera_delay`: the camera shows the robot as it
    was that many seconds ago; its capture time is given to the tracker if `give_capture_time`.
    Returns a log of (t, true, estimate, event, std)."""
    rng = np.random.default_rng(seed)
    f, L = CALIB.speed_factor, CALIB.wheelbase_mm
    true = np.array(start, dtype=float)
    t, log = 0.0, []
    past = [(0.0, true.copy())]          # true poses, to build a delayed camera image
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
            past.append((t, true.copy()))
            meas_l = tl + rng.normal(0, 3) if tl else -5 + rng.normal(0, 1)
            meas_r = tr + rng.normal(0, 3) if tr else -5 + rng.normal(0, 1)
            cam, t_cam = None, None
            if t >= first_seen and not any(a < t < b for a, b in hidden) and rng.random() > 0.1:
                t_cam, seen = next(((tp, p) for tp, p in reversed(past) if tp <= t - camera_delay), past[0])
                cam = seen + rng.normal(0, CAMERA_STD)
                cam[2] = wrap_angle(cam[2])
                if outlier_at is not None and t >= outlier_at:
                    cam = cam + [40.0, -40.0, 0.0]
                    outlier_at = None
            est = tracker.update(meas_l, meas_r, cam, t=t, t_camera=t_cam if give_capture_time else None)
            log.append((t, true.copy(), None if est is None else est.copy(), tracker.last_event, tracker.std))
    return log


def pos_err(entry):
    _, true, est = entry[:3]
    return np.nan if est is None else np.hypot(*(est[:2] - true[:2]))


MISSION = [(100, 100, 6), (-100, 100, 2.1), (100, 100, 5), (0, 0, 1), (100, 60, 6), (100, 100, 4)]


def test_waits_for_the_camera():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
    log = simulate(tracker, [(0, 0, 1.0), (100, 100, 3)], first_seen=2.0)
    before = [e for e in log if e[0] < 2.0]
    assert all(e[2] is None and e[3] == "waiting" for e in before)
    assert not np.isnan(log[-1][2]).any() and pos_err(log[-1]) < 10


def test_tracks_through_an_occlusion():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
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
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
    log = simulate(tracker, MISSION, outlier_at=5.0)
    events = [e[3] for e in log]
    i_outlier = next(i for i, e in enumerate(log) if e[0] >= 5.0 and e[3] in ("camera", "rejected"))
    assert events[i_outlier] == "rejected" and "reset" not in events
    # (a correct pose can also fall just above the gate now and then: 1 in 1000 in theory, it is only skipped)
    assert max(pos_err(e) for e in log if e[0] > 1) < 10


def test_robot_moved_by_hand_resets_on_the_camera():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
    log = simulate(tracker, MISSION, kidnap=(6.5, (150.0, -80.0, 1.0)))
    events = [e[3] for e in log]
    assert "reset" in events
    i_reset = events.index("reset")
    assert log[i_reset][0] - 6.5 < 1.0, "reset within a few camera frames"
    assert max(pos_err(e) for e in log[i_reset + 1:]) < 10


def test_long_pause_is_clipped():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0, max_dt=0.5)
    tracker.update(100, 100, (0.0, 0.0, 0.0), t=0.0)
    pose = tracker.update(100, 100, None, t=3.0)       # the program froze 3 s
    assert tracker.n_long_dt == 1
    assert pose[0] == pytest.approx(100 * CALIB.speed_factor * 0.5)


def test_first_step_uses_time_since_previous_call():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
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
    vision, tracker = MockVision(), PoseTracker(CALIB, camera_extra_delay=0.0)
    poses = []
    t_end = time.monotonic() + 0.5
    while time.monotonic() < t_end:
        pose = tracker.update(0, 0, vision.get_robot_pose(), t_camera=vision.t_capture)
        poses.append(pose)
        time.sleep(0.02)
    assert tracker.initialized and poses[-1] is not None
    assert np.hypot(*(poses[-1][:2] - np.array(vision.true_pose(time.time() - vision.t0))[:2])) < 30


def test_camera_delay_is_compensated():
    """The camera shows the robot 0.2 s late. With its capture time, the tracker adds the odometry motion
    since then: the estimate stays on the robot, also in the turns."""
    def errors(give_capture_time):
        tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
        log = simulate(tracker, MISSION, camera_delay=0.2, give_capture_time=give_capture_time)
        pos = np.array([pos_err(e) for e in log if e[0] > 1])
        th = np.array([abs(wrap_angle(e[2][2] - e[1][2])) for e in log if e[0] > 1])
        return pos, np.degrees(th), tracker
    pos_late, th_late, _ = errors(False)
    pos_ok, th_ok, tracker = errors(True)
    assert 0.15 < tracker.last_camera_age < 0.35
    assert pos_ok.mean() < 0.5 * pos_late.mean() and th_ok.max() < 0.5 * th_late.max()
    assert pos_ok.mean() < 5 and th_ok.max() < 5


def test_unusable_capture_time_is_ignored():
    """A capture time on another clock (e.g. time.time()) must not break the filter: pose used as is."""
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
    tracker.update(100, 100, (0.0, 0.0, 0.0), t=0.0)
    pose = tracker.update(100, 100, (3.5, 0.0, 0.0), t=0.1, t_camera=1.7e9)
    assert tracker.n_bad_camera_time == 1 and tracker.last_event == "camera"
    assert abs(pose[0] - 3.5) < 1.0


def test_webcam_delay_without_capture_time():
    """Without t_camera, camera_extra_delay alone is compensated (the webcam's own delay, ~70 ms)."""
    def mean_error(extra):
        tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=extra)
        log = simulate(tracker, MISSION, camera_delay=0.07, give_capture_time=False)
        return np.mean([pos_err(e) for e in log if e[0] > 1])
    assert mean_error(0.07) < 0.7 * mean_error(0.0)


def test_uncertainty_floor():
    """With min_std, the camera updates cannot bring the standard deviations below the floor."""
    floor = (3.0, 3.0, np.radians(1.5))
    free = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0, min_std=None)
    held = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0, min_std=floor)
    simulate(free, MISSION[:2])
    simulate(held, MISSION[:2])
    assert (free.std[:2] < np.array(floor[:2])).all()  # 15 images per second: far below one image's error
    assert (held.std >= np.array(floor) - 1e-9).all()


def test_log_replays_to_the_same_poses(tmp_path):
    """A run logged by PoseTracker(log_path=...) is read by tune_filter.py and replayed to the same poses."""
    sys.path.insert(0, os.path.dirname(__file__))
    import tune_filter
    path = str(tmp_path / "fsm_test.csv")
    with PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0, log_path=path) as tracker:
        simulate(tracker, MISSION, camera_delay=0.2, hidden=[(8, 12)], first_seen=1.0)
    d = tune_filter.load_log(path)
    assert len(d["t"]) > 300 and np.isnan(d["est_x"][0])          # nothing before the camera
    est, std, events = tune_filter.replay(d, tune_filter.hidden_mask(d, 0, 0), CALIB, CAMERA_STD, 0.0,
                                          MIN_STD, {})
    logged = np.c_[d["est_x"], d["est_y"], d["est_theta"]]
    assert np.allclose(est, logged, atol=1e-9, equal_nan=True)
    assert np.allclose(std, np.c_[d["std_x"], d["std_y"], d["std_theta"]], atol=1e-9, equal_nan=True)


# ------------------------------------------------------------------ camera accuracy depending on the place
def test_camera_std_follows_the_measured_points_and_stays_within_them():
    from src.filtering import camera_std_at
    assert camera_std_at(0.0)[0] == pytest.approx(4.6) and camera_std_at(136.0)[0] == pytest.approx(4.6)
    assert camera_std_at(418.0)[0] == pytest.approx((4.6 + 6.6) / 2)           # linear in between
    assert camera_std_at(700.0)[0] == pytest.approx(6.6) and camera_std_at(820.8)[0] == pytest.approx(6.6)
    assert camera_std_at(400.0)[0] == camera_std_at(400.0)[1]                    # same for x and y
    assert camera_std_at(400.0)[2] == pytest.approx(np.radians(3.0))


def _corrected_after_one_image(y, offset_mm):
    """Tracker started at (400, y) with the same uncertainty everywhere, then one camera pose offset_mm off
    in x: returns (x correction [mm], event)."""
    tracker = PoseTracker(CALIB, camera_extra_delay=0.0, min_std=None, initial_std=(10.0, 10.0, np.radians(3)))
    tracker.update(0, 0, (400.0, y, 0.0), t=0.0)
    pose = tracker.update(0, 0, (400.0 + offset_mm, y, 0.0), t=0.1)
    return pose[0] - 400.0, tracker.last_event


def test_the_camera_counts_less_at_the_far_end_than_near_it():
    near, _ = _corrected_after_one_image(100.0, 8.0)
    far, _ = _corrected_after_one_image(780.0, 8.0)
    # gain sigma_P^2 / (sigma_P^2 + sigma_camera^2): 100 / (100 + 4.6^2) near, 100 / (100 + 6.6^2) far
    assert near == pytest.approx(8.0 * 100 / (100 + 4.6 ** 2), rel=1e-6)
    assert far == pytest.approx(8.0 * 100 / (100 + 6.6 ** 2), rel=1e-6)
    assert near > far


def test_the_gate_uses_the_accuracy_of_the_place():
    """46 mm off: d^2 = 46^2 / (10^2 + 4.6^2) = 17.5 > 16.3 near the camera (rejected),
    46^2 / (10^2 + 6.6^2) = 14.7 at the far end (used)."""
    assert _corrected_after_one_image(100.0, 46.0)[1] == "rejected"
    assert _corrected_after_one_image(780.0, 46.0)[1] == "camera"


def test_a_given_camera_std_is_used_everywhere():
    tracker = PoseTracker(CALIB, camera_std=CAMERA_STD, camera_extra_delay=0.0)
    tracker.update(0, 0, (400.0, 780.0, 0.0), t=0.0)
    tracker.update(0, 0, (401.0, 780.0, 0.0), t=0.1)
    assert tracker.last_camera_std == CAMERA_STD
