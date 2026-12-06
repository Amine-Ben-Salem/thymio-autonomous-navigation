"""Vision tests on synthetic images (no camera needed).

Run from the repository root:   python -m pytest notebooks/test_vision.py -q
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vision import MockVision, StaticSource, Vision  # noqa: E402
from src.vision import config, synthetic  # noqa: E402
from src.vision.geometry import wrap_angle  # noqa: E402


@pytest.fixture(autouse=True)
def default_arena():
    """The synthetic scenes of this file are drawn on the default arena (6 A3 sheets)."""
    config.use_default()
    yield
    config.use_default()

OBSTACLES = [np.array([[200, 200], [380, 200], [400, 380], [220, 360]], float),
             np.array([[500, 450], [650, 410], [690, 590], [540, 620]], float),
             np.array([[600, 120], [700, 90], [730, 270]], float)]


def vision_on(img):
    v = Vision(StaticSource(img))
    v.setup(timeout=0.5)
    return v


def ang_err(a, b):
    return abs(wrap_angle(a - b))


@pytest.mark.parametrize("pose", [(650, 330, 0.52), (120, 700, -2.9), (436, 410, np.pi / 2),
                                  (800, 560, -1.2), (300, 650, 3.1)])
def test_robot_pose_accuracy(pose):
    v = vision_on(synthetic.render(robot=pose, goal=(760, 760), obstacles=OBSTACLES))
    p = v.get_robot_pose()
    assert p is not None, v.status["reason"]
    assert np.hypot(p[0] - pose[0], p[1] - pose[1]) < 3.0
    assert np.degrees(ang_err(p[2], pose[2])) < 1.5
    assert -np.pi < p[2] <= np.pi


def test_height_correction_matters(monkeypatch):
    """Without the parallax correction a robot 0.45 m from the nadir is off by ~2 cm."""
    pose = (800, 150, 0.0)  # ~450 mm from the nadir (436, 410) -> 450*60/1300 ~ 21 mm
    img = synthetic.render(robot=pose)
    good = vision_on(img).get_robot_pose()
    monkeypatch.setattr(config, "ROBOT_MARKER_HEIGHT_MM", 0.0)
    bad = vision_on(img).get_robot_pose()
    e_good = np.hypot(good[0] - pose[0], good[1] - pose[1])
    e_bad = np.hypot(bad[0] - pose[0], bad[1] - pose[1])
    assert e_good < 3.0 and e_bad > 12.0, (e_good, e_bad)


def test_goal():
    v = vision_on(synthetic.render(robot=(300, 300, 0), goal=(700, 700)))
    g = v.get_goal()
    assert np.hypot(g[0] - 700, g[1] - 700) < 3.0


def test_goal_kept_when_hidden():
    src = StaticSource(synthetic.render(goal=(700, 700)))
    v = Vision(src)
    v.setup(timeout=0.5)
    assert v.get_goal() is not None
    src.set(synthetic.render(robot=(700, 700, 0)))  # robot now on top of the goal marker
    assert v.get_goal() is not None


def test_none_when_robot_absent():
    v = vision_on(synthetic.render(robot=None))
    assert v.get_robot_pose() is None
    assert v.status["reason"] == "robot marker not detected"


def test_none_when_partly_hidden():
    v = vision_on(synthetic.render(robot=(600, 400, 0.3), hide_robot_fraction=0.45))
    assert v.get_robot_pose() is None


def test_same_frame_used_once():
    v = vision_on(synthetic.render(robot=(600, 400, 0.3)))
    assert v.get_robot_pose() is not None
    assert v.get_robot_pose() is None
    assert v.status["reason"] == "no new frame"


def test_capture_time_follows_the_analysed_frame():
    """t_capture = monotonic time of the image the pose comes from (the filter measures the delay with it)."""
    import time
    src = StaticSource(synthetic.render(robot=(600, 400, 0.3)))
    v = Vision(src)
    v.setup(timeout=0.5)
    t1 = v.t_capture
    assert t1 == src.t and abs(time.monotonic() - t1) < 5.0
    v.get_robot_pose()
    src.set(synthetic.render(robot=(610, 400, 0.3)))
    assert v.get_robot_pose() is not None
    assert v.t_capture == src.t > t1
    assert v.get_robot_pose() is None and v.t_capture == src.t  # no new frame: time unchanged


def test_handheld_camera_moves():
    """The mapping is recomputed every frame, so moving the camera does not move the pose."""
    pose = (600, 300, 1.0)
    src = StaticSource(synthetic.render(robot=pose))
    v = Vision(src)
    v.setup(timeout=0.5)
    v.get_robot_pose()
    src.set(synthetic.render(robot=pose, camera_centre=(420, 425, 1330), yaw_deg=-2, tilt_deg=-1))
    p = v.get_robot_pose()
    assert np.hypot(p[0] - pose[0], p[1] - pose[1]) < 3.0


def test_moved_camera_with_hidden_corner_gives_none():
    """Camera moved so that marker 0 leaves the image: the old mapping must not be reused."""
    src = StaticSource(synthetic.render(robot=(600, 400, 1.0)))
    v = Vision(src)
    v.setup(timeout=0.5)
    v.get_robot_pose()
    src.set(synthetic.render(robot=(600, 400, 1.0), camera_centre=(470, 560, 1250), yaw_deg=-4, tilt_deg=-2))
    assert v.get_robot_pose() is None
    assert v.status["reason"] == "camera moved and a corner marker is hidden"


def test_corner_markers_define_the_arena_by_their_outer_corner():
    """Arena corners = OUTER corners of the corner markers' black squares (squares inside the arena)."""
    from src.vision.geometry import corner_marker_world
    for i, (cx, cy) in config.CORNER_IDS.items():
        sq = corner_marker_world(i)
        assert tuple(sq[0]) == (cx, cy)                                   # outer corner first
        assert np.all(sq >= 0) and np.all(sq <= [config.ARENA_W_MM, config.ARENA_H_MM])  # inside
        assert np.allclose(np.ptp(sq, axis=0), config.CORNER_SIZE_MM)
    v = vision_on(synthetic.render())
    for i, (cx, cy) in config.CORNER_IDS.items():
        found = v.arena.to_floor(v.detections[i])
        assert np.min(np.linalg.norm(found - [cx, cy], axis=1)) < 1.5


@pytest.mark.parametrize("turns", [(0, 0, 0, 0), (3, 2, 1, 0), (1, 3, 0, 2)])
def test_corner_markers_any_rotation(turns):
    """The corner markers can be laid in any rotation: the pose does not change."""
    pose = (650, 330, 0.52)
    p = vision_on(synthetic.render(robot=pose, corner_turns=turns)).get_robot_pose()
    assert p is not None
    assert np.hypot(p[0] - pose[0], p[1] - pose[1]) < 3.0
    assert np.degrees(ang_err(p[2], pose[2])) < 1.5


def _vertex_error(found, true):
    """Largest distance from a true vertex to the closest found vertex (mm)."""
    return max(np.min(np.linalg.norm(found - t, axis=1)) for t in true)


@pytest.mark.parametrize("light", [dict(), dict(light_gradient=0.4),
                                   dict(shadow=(600, 250, 200), light_gradient=0.2),
                                   dict(shadow=(1050, 300, 180), light_gradient=0.3)])  # shadow over an obstacle
def test_map(light):
    v = vision_on(synthetic.render(obstacles=OBSTACLES, **light))
    m = v.build_map()
    assert len(m.obstacles) == len(OBSTACLES)
    for true in OBSTACLES:
        found = min(m.obstacles, key=lambda o: np.linalg.norm(o.mean(0) - true.mean(0)))
        assert _vertex_error(found, true) < 8.0
        assert len(found) <= 8  # only the real corners, not dozens of tiny edges


def test_mock_vision_api():
    mv = MockVision()
    p = mv.get_robot_pose()
    assert p is None or len(p) == 3
    assert len(mv.build_map().obstacles) == 2
    assert mv.get_goal() is not None
    if p is not None:
        assert mv.t_capture is not None


def test_measured_values():
    """The values measured on the set-up: changing one changes every pose and map."""
    assert (config.CORNER_SIZE_MM, config.ROBOT_SIZE_MM, config.GOAL_SIZE_MM) == (38.4, 48.0, 38.4)
    assert config.PAPER_MARGIN_MM == 9.6
    assert (config.ARENA_W_MM, config.ARENA_H_MM) == (871.8, 820.8)
    assert np.isclose(config.ARENA_W_MM, 3 * 297.0 - 2 * config.PAPER_MARGIN_MM)   # 6 A3 portrait, 3 x 2
    assert np.isclose(config.ARENA_H_MM, 2 * 420.0 - 2 * config.PAPER_MARGIN_MM)
    assert config.ROBOT_MARKER_HEIGHT_MM == 60.0 and config.HFOV_DEG == 66.5
