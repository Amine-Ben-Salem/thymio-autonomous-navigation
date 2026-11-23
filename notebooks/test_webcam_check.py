"""webcam_check.py: field of view from the camera height, position from tape distances, on synthetic images.

Run from the repository root:   python -m pytest notebooks/test_webcam_check.py -q
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from src.vision import StaticSource, Vision, config, synthetic  # noqa: E402
from webcam_check import fov_from_height, position_from_distances  # noqa: E402


@pytest.fixture(autouse=True)
def restore_config():
    yield
    config.use_default()


@pytest.mark.parametrize("true_fov, height", [(67.5, 1400.0), (78.0, 1150.0), (60.0, 1700.0)])
@pytest.mark.parametrize("offset", [-10.0, 10.0])
def test_fov_from_the_camera_height(true_fov, height, offset):
    """Image of a camera with `true_fov`; the vision assumes a fov 10 deg off: the estimated camera height is
    wrong, and the real height gives back the true field of view."""
    assumed = true_fov + offset
    config.HFOV_DEG = true_fov
    img = synthetic.render(robot=(600, 300, 0.3), camera_centre=(config.ARENA_W_MM / 2, config.ARENA_H_MM / 2, height),
                           yaw_deg=3.0, tilt_deg=3.0)
    config.HFOV_DEG = assumed
    v = Vision(StaticSource(img))
    v.setup(timeout=0.5)
    estimated = v.arena.camera_centre[2]
    assert abs(estimated - height) > 50                       # the assumed fov is wrong...
    assert fov_from_height(estimated, height, assumed) == pytest.approx(true_fov, abs=0.5)   # ...and corrected


def test_position_from_tape_distances():
    W, H = config.ARENA_W_MM, config.ARENA_H_MM
    x, y = 400.0, 250.0
    d0, d1, d3 = np.hypot(x, y), np.hypot(x - W, y), np.hypot(x, y - H)
    assert position_from_distances(d0, d1, d3, W, H) == pytest.approx((x, y))
