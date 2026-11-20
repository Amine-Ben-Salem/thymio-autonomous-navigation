"""Motion control: turn size, turning in place, and closed-loop runs of the FSM in the simulator.

Run from the repository root:   python -m pytest notebooks/test_motion_control.py -q
"""

import math
import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.fsm import RobotFSM, State  # noqa: E402
from src.local_navigation.simulation import World, box, move  # noqa: E402
from src.motion_control import MotionConfig, MotionController  # noqa: E402
from src.vision import Map, config  # noqa: E402

ARENA = (1000.0, 700.0)
HALF_WHEELBASE = 94.61 / 2


@pytest.fixture(autouse=True)
def arena():
    w0, h0, c0 = config.ARENA_W_MM, config.ARENA_H_MM, dict(config.CORNER_IDS)
    config.use_arena(*ARENA)
    yield
    config.ARENA_W_MM, config.ARENA_H_MM, config.CORNER_IDS = w0, h0, c0


def turn_radius(left, right):
    return HALF_WHEELBASE * (left + right) / (right - left)


def test_tightest_arc_is_about_63_mm():
    ctrl = MotionController()
    left, right = ctrl.compute((0.0, 0.0, 0.0), (300.0, 300.0))      # 45 deg off: forward arc to the left
    assert left > 0 and right > left
    assert turn_radius(left, right) == pytest.approx(HALF_WHEELBASE / 0.75, rel=0.02)


@pytest.mark.parametrize("target, sign", [((0.0, 300.0), 1), ((0.0, -300.0), -1), ((-300.0, 10.0), 1)])
def test_turns_in_place_when_far_off(target, sign):
    left, right = MotionController().compute((0.0, 0.0, 0.0), target)
    assert left == -right and math.copysign(1, right) == sign


def test_small_error_both_wheels_forward():
    left, right = MotionController().compute((0.0, 0.0, 0.0), (500.0, 100.0))
    assert left > 0 and right > 0


def seg_dist(p, a, b):
    a, b, p = (np.asarray(v, float) for v in (a, b, p))
    e = b - a
    t = np.clip(np.dot(p - a, e) / np.dot(e, e), 0, 1)
    return float(np.linalg.norm(p - (a + t * e)))


def drive(black, start, goal, controller, t_max=120.0, dt=0.1):
    """Closed loop with a perfect pose: (final state, time, max distance to the planned path,
    min clearance of the body to the black obstacles)."""
    fsm = RobotFSM(Map(*ARENA, black), goal, motion_controller=controller)
    blk = World(black)
    pose, t, path, dev, min_black = tuple(start), 0.0, None, 0.0, np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while t < t_max:
            cmd = fsm.step(pose, [0] * 7, dt)
            if path is None and fsm.global_nav is not None:
                path = list(fsm.global_nav.path)
            if cmd.state in (State.GOAL, State.ERROR):
                break
            pose = move(pose, cmd.left, cmd.right, dt)
            t += dt
            min_black = min(min_black, blk.clearance(pose))
            dev = max(dev, min(seg_dist(pose[:2], a, b) for a, b in zip(path[:-1], path[1:])))
    return cmd.state, t, dev, min_black


ZIGZAG = ([box(330, 220, 160, 260), box(650, 470, 160, 260)], (100, 600, 0.0), (900, 100))
FACING_AWAY = ([box(500, 350, 120, 120)], (300, 350, math.pi), (850, 350))


def test_old_wide_turns_never_reach_the_goal():
    """With the former settings (105 mm minimum radius, no turn in place) the robot circles."""
    old = MotionController(MotionConfig(heading_gain=95.0, max_turn_fraction=0.45, pivot_heading_deg=180.0))
    state, _, dev, _ = drive(*ZIGZAG, old)
    assert state != State.GOAL and dev > 100


@pytest.mark.parametrize("scenario", [ZIGZAG, FACING_AWAY], ids=["zigzag", "start facing away"])
def test_follows_the_path(scenario):
    state, t, dev, min_black = drive(*scenario, MotionController())
    assert state == State.GOAL and t < 40
    assert dev < 40 and min_black > 10
