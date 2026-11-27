"""The FSM keeps the local navigation off the map obstacles (flat black paper, invisible to the IR sensors).

Full closed loop in the local-navigation simulator: RobotFSM (global plan, motion control, local
navigation) drives a simulated robot; the proximity sensors only see the physical obstacles.

Run from the repository root:   python -m pytest notebooks/test_fsm_map_obstacles.py -q
"""

import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.fsm import RobotFSM, State  # noqa: E402
from src.local_navigation.simulation import World, box, cylinder, move  # noqa: E402
from src.vision import Map, config  # noqa: E402

ARENA = (1000.0, 700.0)


@pytest.fixture(autouse=True)
def arena():
    w0, h0, c0 = config.ARENA_W_MM, config.ARENA_H_MM, dict(config.CORNER_IDS)
    config.use_arena(*ARENA)
    yield
    config.ARENA_W_MM, config.ARENA_H_MM, config.CORNER_IDS = w0, h0, c0


def drive(black, physical, start, goal, map_sensors, t_max=120.0, dt=0.1):
    """Returns (final state, min clearance of the body to the black obstacles, to the physical ones)."""
    fsm = RobotFSM(Map(*ARENA, [np.asarray(b, float) for b in black]), goal, map_sensors=map_sensors)
    phys, blk = World([np.asarray(p, float) for p in physical]), World([np.asarray(b, float) for b in black])
    pose, t, state = tuple(start), 0.0, State.INIT
    min_black = min_phys = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while t < t_max:
            cmd = fsm.step(pose, list(phys.prox(pose)), dt)
            state = cmd.state
            if state in (State.GOAL, State.ERROR):
                break
            pose = move(pose, cmd.left, cmd.right, dt)
            t += dt
            min_black, min_phys = min(min_black, blk.clearance(pose)), min(min_phys, phys.clearance(pose))
    return state, min_black, min_phys


# A physical obstacle (our printed cylinder) on the path, right next to a black obstacle of the map: the local
# navigation turns to the side where the black obstacle is (mirror: the other way round).
SCENARIOS = {
    "black below": dict(black=[box(500, 170, 180, 160)], physical=[cylinder(500, 365)],
                        start=(100, 330, 0), goal=(900, 330)),
    "black above": dict(black=[box(500, 530, 180, 160)], physical=[cylinder(500, 335)],
                        start=(100, 370, 0), goal=(900, 370)),
}


@pytest.mark.parametrize("name", SCENARIOS)
def test_without_map_sensors_the_robot_drives_over_the_black_obstacle(name):
    state, min_black, _ = drive(**SCENARIOS[name], map_sensors=False)
    assert state == State.GOAL and min_black < -30          # the problem seen on the real robot (48 mm over it)


@pytest.mark.parametrize("name", SCENARIOS)
def test_with_map_sensors_it_goes_around_the_other_way(name):
    state, min_black, min_phys = drive(**SCENARIOS[name], map_sensors=True)
    assert state == State.GOAL
    assert min_black > 20 and min_phys > 5      # the circle around the cylinder is tight: planned gap 15 mm


@pytest.mark.parametrize("y0", [330, 400])
def test_no_change_without_black_obstacle_nearby(y0):
    """Far from the black obstacles the virtual readings are 0: same run as without them."""
    sc = dict(black=[box(150, 600, 60, 60)], physical=[box(500, 380, 60, 160)], start=(100, y0, 0), goal=(900, y0))
    assert drive(**sc, map_sensors=True) == drive(**sc, map_sensors=False)
