"""Smaller test arena with the printed markers (config.use_arena), on synthetic images.

Run from the repository root:   python -m pytest notebooks/test_arena.py -q
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vision import StaticSource, Vision, config, synthetic  # noqa: E402
from src.vision.geometry import wrap_angle  # noqa: E402

W, H = 700.0, 500.0                     # rectangle of outer corner-marker corners on a table
CAMERA = (350.0, 250.0, 1000.0)         # camera 1 m above the middle (sees the 4 whole markers)


@pytest.fixture
def small_arena():
    config.use_arena(W, H)
    yield
    config.use_default()


def pose_from(img):
    v = Vision(StaticSource(img))
    v.setup(timeout=0.5)
    return v.get_robot_pose(), v.status["reason"]


@pytest.mark.parametrize("robot", [(350, 250, 0.0), (200, 150, 1.2), (520, 360, -2.5)])
def test_pose_in_a_smaller_arena(small_arena, robot):
    img = synthetic.render(robot=robot, camera_centre=CAMERA)
    p, reason = pose_from(img)
    assert p is not None, reason
    assert np.hypot(p[0] - robot[0], p[1] - robot[1]) < 3.0
    assert np.degrees(abs(wrap_angle(p[2] - robot[2]))) < 1.5


def test_only_the_corners_change(small_arena):
    assert config.CORNER_IDS == {0: (0.0, 0.0), 1: (W, 0.0), 2: (W, H), 3: (0.0, H)}
    default = config._DEFAULT_SETTINGS
    assert config.ROBOT_SIZE_MM == default["ROBOT_SIZE_MM"] and config.CORNER_SIZE_MM == default["CORNER_SIZE_MM"]


def test_forgetting_the_size_gives_wrong_poses(small_arena):
    """With the corner positions of an A0-sized arena, the same image gives poses scaled by 1189 / 700."""
    img = synthetic.render(robot=(350, 250, 0.0), camera_centre=CAMERA)
    config.use_arena(1189.0, 841.0)
    p, reason = pose_from(img)
    assert p is None or np.hypot(p[0] - 350, p[1] - 250) > 100


def test_another_arena_and_back_to_default():
    default = (config.ARENA_W_MM, config.ARENA_H_MM)
    config.use_arena(1189.0, 841.0)
    assert config.ARENA_W_MM == 1189.0 and config.CORNER_IDS[2] == (1189.0, 841.0)
    config.use_arena(W, H)
    config.use_default()
    assert config.CORNER_IDS[2] == default
