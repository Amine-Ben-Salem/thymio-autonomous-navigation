"""The FSM adds the physical obstacles seen while avoiding to the map, and keeps the robot in the arena.

Full closed loop in the local-navigation simulator: RobotFSM (global plan, motion control, local
navigation) drives a simulated robot; the proximity sensors only see the physical obstacles.

Run from the repository root:   python -m pytest notebooks/test_fsm_detected_obstacles.py -q
"""

import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.fsm import RobotFSM, State  # noqa: E402
from src.fsm.fsm import obstacles_from_points, sensed_points  # noqa: E402
from src.local_navigation.simulation import World, box, move  # noqa: E402
from src.vision import Map, config  # noqa: E402
from src.vision.graph import segment_enters, visibility_graph  # noqa: E402

ARENA = (1000.0, 700.0)


@pytest.fixture(autouse=True)
def arena():
    config.use_arena(*ARENA)
    yield
    config.use_default()


def drive(black, physical, start, goal, t_max=150.0, dt=0.1, **fsm_kwargs):
    """Returns (final state, fsm, poses, min clearance of the body to the physical obstacles)."""
    fsm = RobotFSM(Map(*ARENA, black), goal, **fsm_kwargs)
    phys = World(physical)
    pose, t, poses, min_phys = tuple(start), 0.0, [start], np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while t < t_max:
            cmd = fsm.step(pose, list(phys.prox(pose)), dt)
            if cmd.state in (State.GOAL, State.ERROR):
                break
            pose = move(pose, cmd.left, cmd.right, dt)
            poses.append(pose)
            min_phys = min(min_phys, phys.clearance(pose))
            t += dt
    return cmd.state, fsm, np.array(poses), min_phys


# A black obstacle in the middle leaves a passage below and one above. The path takes the one below; a
# physical box (unknown to the map) closes it: 120 mm left between the box and the black obstacle.
CLOSED = dict(black=[box(500, 350, 200, 200)], physical=[box(500, 0, 140, 260)], start=(100, 200, 0.0),
              goal=(900, 200))


def test_the_path_takes_the_passage_below():
    fsm = RobotFSM(Map(*ARENA, CLOSED["black"]), CLOSED["goal"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fsm.step(CLOSED["start"], [0] * 7, 0.1)
    assert max(p[1] for p in fsm.global_nav.path) < 250


def test_closed_passage_without_remembering_the_obstacle_stays_stuck():
    """Replanning on the map of the start gives the same passage again and again: the robot goes back and
    forth behind the box (the problem the FSM had)."""
    state, fsm, poses, _ = drive(**CLOSED, remember_obstacles=False)
    assert state != State.GOAL and poses[:, 0].max() < 500


def test_closed_passage_takes_the_other_one():
    state, fsm, poses, min_phys = drive(**CLOSED)
    assert state == State.GOAL
    assert len(fsm.detected_obstacles) >= 1 and poses[:, 1].max() > 450      # went round above
    assert min_phys > 10


def test_robot_stays_in_the_arena():
    """The box touches the edge of the arena: without the virtual walls along the edges, the local navigation
    goes around it by driving off the arena."""
    _, _, poses, _ = drive(**CLOSED, arena_edges=False, remember_obstacles=False, t_max=60.0)
    assert poses[:, 1].min() < 0
    _, _, poses, _ = drive(**CLOSED)
    assert poses[:, 1].min() > 0 and poses[:, 0].min() > 0


@pytest.mark.parametrize("size, dx", [(110, 0), (200, 60), (260, 80)])
def test_box_on_a_waypoint_is_still_passed(size, dx):
    black = [box(500, 350, 180, 160)]
    fsm = RobotFSM(Map(*ARENA, black), (900, 600))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fsm.step((100, 100, 0.0), [0] * 7, 0.1)
    wp = fsm.global_nav.path[1]
    state, _, _, min_phys = drive(black, [box(wp[0] + dx, wp[1], size, size)], (100, 100, 0.0), (900, 600))
    assert state == State.GOAL and min_phys > 5


def test_sensed_points_lie_on_the_wall():
    """The beam of a sensor is ~24 deg wide (3 rays in the simulator): a wall seen at an angle is nearer
    than along the axis, so the point falls up to ~12 mm short of it, on the robot side (safe side)."""
    wall = box(150, 0, 40, 400)                       # face at x = 130
    pose = (0.0, 0.0, 0.0)
    pts = sensed_points(World([wall]).prox(pose), pose)
    assert len(pts) >= 3
    assert np.all(pts[:, 0] <= 130.5) and np.all(pts[:, 0] > 117)
    assert pts[:, 0].max() == pytest.approx(130, abs=1)               # the centre sensor, head-on


def test_obstacles_from_points_groups_and_wraps_them():
    a = np.c_[np.full(10, 100.0), np.linspace(0, 90, 10)]           # a wall seen from one side: a line
    b = a + [400, 0]
    polys = obstacles_from_points(np.vstack([a, b]))
    assert len(polys) == 2
    for poly, pts in zip(sorted(polys, key=lambda p: p[:, 0].mean()), (a, b)):
        n = len(poly)
        area = 0.5 * sum(poly[i, 0] * poly[(i + 1) % n, 1] - poly[(i + 1) % n, 0] * poly[i, 1] for i in range(n))
        assert area > 0                                              # counter-clockwise, with an area
        assert pts[:, 0].min() > poly[:, 0].min() and pts[:, 0].max() < poly[:, 0].max()


def test_start_next_to_an_obstacle_does_not_cut_through_it():
    """Right after an avoidance the robot is closer to the obstacle than the clearance: the edges leaving the
    start may cross its grown border, but not go through the obstacle itself."""
    obstacle = box(500, 350, 200, 200)
    start, goal = (500, 220, 0.0), (500, 560)                        # just below it, goal just above
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        segments, S, G = visibility_graph(Map(*ARENA, [obstacle]), start[:2], goal)
    from_start = [b if a == S else a for a, b in segments if S in (a, b)]
    assert from_start and not any(segment_enters(S, q, obstacle) for q in from_start)
