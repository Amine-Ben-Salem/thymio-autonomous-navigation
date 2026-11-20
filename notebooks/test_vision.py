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
def a0_sheet():
    """The synthetic scenes of this file are drawn on a full A0 sheet."""
    config.use_a0()
    yield
    config.use_default()

OBSTACLES = [np.array([[300, 250], [500, 250], [520, 450], [320, 430]], float),
             np.array([[750, 500], [900, 450], [950, 650], [800, 680]], float),
             np.array([[950, 150], [1050, 120], [1080, 300]], float)]


def vision_on(img):
    v = Vision(StaticSource(img))
    v.setup(timeout=0.5)
    return v


def ang_err(a, b):
    return abs(wrap_angle(a - b))


@pytest.mark.parametrize("pose", [(850, 250, 0.52), (150, 700, -2.9), (600, 420, np.pi / 2),
                                  (1050, 400, -1.2), (300, 600, 3.1)])
def test_robot_pose_accuracy(pose):
    v = vision_on(synthetic.render(robot=pose, goal=(1050, 700), obstacles=OBSTACLES))
    p = v.get_robot_pose()
    assert p is not None, v.status["reason"]
    assert np.hypot(p[0] - pose[0], p[1] - pose[1]) < 3.0
    assert np.degrees(ang_err(p[2], pose[2])) < 1.5
    assert -np.pi < p[2] <= np.pi


def test_height_correction_matters(monkeypatch):
    """Without the parallax correction a robot 0.5 m from the nadir is off by ~1.7 cm."""
    pose = (1060, 180, 0.0)  # ~520 mm from the nadir -> 520*50/1500 ~ 17 mm
    img = synthetic.render(robot=pose)
    good = vision_on(img).get_robot_pose()
    monkeypatch.setattr(config, "ROBOT_MARKER_HEIGHT_MM", 0.0)
    bad = vision_on(img).get_robot_pose()
    e_good = np.hypot(good[0] - pose[0], good[1] - pose[1])
    e_bad = np.hypot(bad[0] - pose[0], bad[1] - pose[1])
    assert e_good < 3.0 and e_bad > 12.0, (e_good, e_bad)


def test_goal():
    v = vision_on(synthetic.render(robot=(300, 300, 0), goal=(1000, 650)))
    g = v.get_goal()
    assert np.hypot(g[0] - 1000, g[1] - 650) < 3.0


def test_goal_kept_when_hidden():
    src = StaticSource(synthetic.render(goal=(1000, 650)))
    v = Vision(src)
    v.setup(timeout=0.5)
    assert v.get_goal() is not None
    src.set(synthetic.render(robot=(1000, 650, 0)))  # robot now on top of the goal marker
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
    pose = (700, 300, 1.0)
    src = StaticSource(synthetic.render(robot=pose, camera_centre=(595, 420, 1500)))
    v = Vision(src)
    v.setup(timeout=0.5)
    v.get_robot_pose()
    src.set(synthetic.render(robot=pose, camera_centre=(580, 430, 1540), yaw_deg=-2, tilt_deg=-1))
    p = v.get_robot_pose()
    assert np.hypot(p[0] - pose[0], p[1] - pose[1]) < 3.0


def test_moved_camera_with_hidden_corner_gives_none():
    """Camera moved so that marker 0 leaves the image: the old mapping must not be reused."""
    src = StaticSource(synthetic.render(robot=(700, 300, 1.0)))
    v = Vision(src)
    v.setup(timeout=0.5)
    v.get_robot_pose()
    src.set(synthetic.render(robot=(700, 300, 1.0), camera_centre=(560, 450, 1560), yaw_deg=-4, tilt_deg=-2))
    assert v.get_robot_pose() is None
    assert v.status["reason"] == "camera moved and a corner marker is hidden"


def _vertex_error(found, true):
    """Largest distance from a true vertex to the closest found vertex (mm)."""
    return max(np.min(np.linalg.norm(found - t, axis=1)) for t in true)


@pytest.mark.parametrize("light", [dict(), dict(light_gradient=0.4),
                                   dict(shadow=(900, 300, 200), light_gradient=0.2),
                                   dict(shadow=(700, 300, 180), light_gradient=0.3)])  # shadow touching an obstacle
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


# --------------------------------------------------------------------------- iPad test arena
IPAD_W, IPAD_H = 190.0, 120.0
IPAD_OBS = [np.array([[66, 55], [93, 52], [95, 78], [68, 80]], float),
            np.array([[114, 27], [146, 31], [128, 53]], float)]


@pytest.fixture
def ipad(monkeypatch):
    """Switch to the iPad settings for one test, then back to the default."""
    config.use_ipad_test(IPAD_W, IPAD_H)
    monkeypatch.setattr(synthetic, "TEX_PX_PER_MM", 8.0)   # finer texture for the small arena
    monkeypatch.setattr(synthetic, "TABLE_MARGIN_MM", 30.0)
    yield dict(camera_centre=(IPAD_W / 2, IPAD_H / 2, 400.0), yaw_deg=4.0, tilt_deg=8.0)
    config.use_default()


@pytest.mark.parametrize("pose", [(40, 30, 0.0), (150, 90, 2.0), (100, 60, -1.0), (150, 30, 3.0)])
def test_ipad_pose(ipad, pose):
    v = vision_on(synthetic.render(robot=pose, goal=(160, 95), obstacles=IPAD_OBS, **ipad))
    p = v.get_robot_pose()
    assert p is not None, v.status["reason"]
    assert np.hypot(p[0] - pose[0], p[1] - pose[1]) < 0.5
    assert np.degrees(ang_err(p[2], pose[2])) < 1.0


def test_ipad_map_and_graph(ipad):
    from src.vision.graph import visibility_graph
    v = vision_on(synthetic.render(obstacles=IPAD_OBS, goal=(160, 95), **ipad))
    m = v.build_map()
    assert len(m.obstacles) == len(IPAD_OBS)
    for true in IPAD_OBS:
        found = min(m.obstacles, key=lambda o: np.linalg.norm(o.mean(0) - true.mean(0)))
        assert _vertex_error(found, true) < 1.5
    segments, S, G = visibility_graph(m, (25, 25), v.get_goal())
    assert len(segments) > 0 and S != G


def test_ipad_settings_switch_back():
    height = config.ROBOT_MARKER_HEIGHT_MM             # measured on the robot, not a fixed value
    config.use_ipad_test(IPAD_W, IPAD_H)
    assert config.CORNER_IDS[2] == (IPAD_W, IPAD_H) and config.ROBOT_MARKER_HEIGHT_MM == 0.0
    config.use_default()
    default = config._DEFAULT_SETTINGS
    assert config.CORNER_IDS[2] == (default["ARENA_W_MM"], default["ARENA_H_MM"])
    assert config.ROBOT_MARKER_HEIGHT_MM == height


def test_ipad_page_markers():
    """The marker bits written in ipad_test_arena.html are the OpenCV DICT_4X4_50 markers."""
    import json
    import re
    from src.vision.markers import marker_image
    html = open(os.path.join(os.path.dirname(__file__), "ipad_test_arena.html")).read()
    bits = json.loads(re.sub(r"(\d):", r'"\1":', re.search(r"const BITS = (\{.*?\});", html, re.S).group(1)
                             ).replace(",\n}", "\n}"))
    for mid in range(6):
        expected = ["".join("1" if v == 0 else "0" for v in row) for row in marker_image(mid, 6)]
        assert bits[str(mid)] == expected
    sizes = {k: float(v) for k, v in re.findall(r"(CORNER|ROBOT|GOAL) = (\d+)", html)}
    assert sizes == {"CORNER": config.IPAD_CORNER_SIZE_MM, "ROBOT": config.IPAD_ROBOT_SIZE_MM,
                     "GOAL": config.IPAD_GOAL_SIZE_MM}


def test_ipad_map_grey_obstacles(ipad):
    """Filmed screen: obstacles only ~40 % darker than the white (seen on the real iPad test,
    15 Nov). With the A0 cap (35 %) the triangle was missed; the iPad cap (60 %) finds both."""
    img = synthetic.render(obstacles=IPAD_OBS, obstacle_level=95, **ipad)   # 95 / 235 = 40 %
    m = vision_on(img).build_map()
    assert len(m.obstacles) == len(IPAD_OBS)
    for true in IPAD_OBS:
        found = min(m.obstacles, key=lambda o: np.linalg.norm(o.mean(0) - true.mean(0)))
        assert _vertex_error(found, true) < 1.5
    config.MAX_OBSTACLE_RATIO = 0.35       # the A0 value reproduces the failure
    assert len(vision_on(img).build_map().obstacles) < len(IPAD_OBS)
