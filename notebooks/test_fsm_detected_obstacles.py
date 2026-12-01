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
from src.local_navigation.simulation import World, box, cylinder, move  # noqa: E402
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
    forth behind the box (the problem the FSM had). With the local navigation made for the cylinder (25 Nov),
    it tries the closed passage again and again (here 11 avoidances in 70 s) instead of taking the other one."""
    fsm = RobotFSM(Map(*ARENA, CLOSED["black"]), CLOSED["goal"], remember_obstacles=False)
    phys, pose, avoidances, was_local = World(CLOSED["physical"]), tuple(CLOSED["start"]), 0, False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(600):
            cmd = fsm.step(pose, list(phys.prox(pose)), 0.1)
            avoidances += cmd.state == State.LOCAL and not was_local
            was_local = cmd.state == State.LOCAL
            if cmd.state in (State.GOAL, State.ERROR):
                break
            pose = move(pose, cmd.left, cmd.right, 0.1)
    assert avoidances >= 5


def test_closed_passage_takes_the_other_one():
    state, fsm, poses, min_phys = drive(**CLOSED)
    assert state == State.GOAL
    assert len(fsm.detected_obstacles) >= 1 and poses[:, 1].max() > 450      # went round above
    assert min_phys > 10


def test_robot_stays_in_the_arena():
    """The box touches the edge of the arena: without the virtual walls along the edges, the local navigation
    goes around it by driving off the arena."""
    _, _, poses, _ = drive(**CLOSED, arena_edges=False, remember_obstacles=False, t_max=60.0)
    assert poses[:, 1].min() < 30                 # wheel axle 30 mm from the edge: half the body is off
    _, _, poses, _ = drive(**CLOSED)
    assert poses[:, 1].min() > 0 and poses[:, 0].min() > 0


@pytest.mark.parametrize("size, dx", [("cylinder", 0), (200, 60), (260, 80)])
def test_box_on_a_waypoint_is_still_passed(size, dx):
    """size "cylinder": the printed cylinder of the project (radius 65 mm), which the local navigation is made
    for (25 Nov; it replaced a 110 mm box, whose corners stick out of that radius)."""
    black = [box(500, 350, 180, 160)]
    fsm = RobotFSM(Map(*ARENA, black), (900, 600))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fsm.step((100, 100, 0.0), [0] * 7, 0.1)
    wp = fsm.global_nav.path[1]
    obstacle = cylinder(wp[0] + dx, wp[1]) if size == "cylinder" else box(wp[0] + dx, wp[1], size, size)
    state, _, _, min_phys = drive(black, [obstacle], (100, 100, 0.0), (900, 600))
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


# ------------------------------------------------------------------ robustness of the detected obstacles
def test_two_avoidances_of_the_same_obstacle_give_one_polygon():
    """Seen on the robot with a bottle: a second avoidance of the same obstacle added a second, overlapping
    polygon. Its points now complete the first one."""
    fsm = RobotFSM(Map(*ARENA, []), (900, 600))
    side_a = np.c_[np.full(8, 400.0), np.linspace(300, 370, 8)]          # left face, first avoidance
    side_b = np.c_[np.linspace(400, 470, 8), np.full(8, 370.0)]          # top face, second avoidance
    fsm._seen_points = [side_a]
    assert fsm._remember_seen_obstacles() and len(fsm.detected_obstacles) == 1
    fsm._seen_points = [side_b]
    assert fsm._remember_seen_obstacles() and len(fsm.detected_obstacles) == 1
    poly = fsm.detected_obstacles[0]
    assert poly[:, 0].max() > 470 and poly[:, 1].min() < 300                 # covers both faces
    far = np.c_[np.full(5, 800.0), np.linspace(100, 140, 5)]
    fsm._seen_points = [far]
    fsm._remember_seen_obstacles()
    assert len(fsm.detected_obstacles) == 2                                   # another obstacle: its own


def test_weak_readings_give_no_point():
    pose = (0.0, 0.0, 0.0)
    prox = [0, 0, 1100, 0, 0, 0, 0]                                           # ~105 mm: weak, imprecise
    assert len(sensed_points(prox, pose)) == 1 and len(sensed_points(prox, pose, 1200)) == 0
    assert len(sensed_points([0, 0, 2500, 0, 0, 0, 0], pose, 1200)) == 1      # ~60 mm: kept


def test_points_only_with_a_reliable_pose():
    fsm = RobotFSM(Map(*ARENA, []), (900, 600))
    assert fsm._pose_reliable((100, 100, 0.0), (3, 3, 0.02), 0.1)
    assert not fsm._pose_reliable((100, 100, 0.0), (25, 25, 0.1), 0.1)       # filter unsure (camera hidden)
    assert fsm._pose_reliable((100, 100, 0.04), (3, 3, 0.02), 0.1)           # 0.4 rad/s: kept
    assert not fsm._pose_reliable((100, 100, 0.20), (3, 3, 0.02), 0.1)      # 1.6 rad/s: turning fast


def test_logged_run_replays_to_the_same_obstacles(tmp_path):
    """main.py logs the inputs of the FSM (SENSOR_FIELDS) and saves the map: replay_fsm.py then finds the
    same detected obstacles as on the (simulated) robot."""
    sys.path.insert(0, os.path.dirname(__file__))
    import replay_fsm
    from src.filtering import Calibration, PoseTracker
    from src.fsm import SENSOR_FIELDS, save_map

    sc = CLOSED
    world_map, goal = Map(*ARENA, sc["black"]), sc["goal"]
    log = str(tmp_path / "fsm_test.csv")
    save_map(log.replace(".csv", "_map.json"), world_map, goal)
    calib = Calibration(speed_factor=0.35164, wheelbase_mm=94.61, motor_speed_var=9.0)
    fsm, phys = RobotFSM(world_map, goal), World(sc["physical"])
    true, t, dt, left, right = tuple(sc["start"]), 0.0, 0.1, 0.0, 0.0
    with warnings.catch_warnings(), PoseTracker(calib, camera_extra_delay=0.0, log_path=log,
                                                  extra_fields=SENSOR_FIELDS) as tracker:
        warnings.simplefilter("ignore")
        while t < 150:
            prox = list(phys.prox(true))
            pose = tracker.update(left, right, true, t=t, t_camera=t, extra=[*prox, None, None, dt])
            cmd = fsm.step(pose, prox, dt, tracker.last_event, None, pose_std=tracker.std)
            if cmd.state in (State.GOAL, State.ERROR):
                break
            left, right = cmd.left, cmd.right
            true = move(true, left, right, dt)
            t += dt
    assert cmd.state == State.GOAL and len(fsm.detected_obstacles) >= 1

    rows, m, g = replay_fsm.load_run(log)
    again, _ = replay_fsm.replay(rows, m, g)
    assert len(again.detected_obstacles) == len(fsm.detected_obstacles)
    for a, b in zip(again.detected_obstacles, fsm.detected_obstacles):
        assert np.allclose(a, b)


# ------------------------------------------------------------------ arena edges in the global path
def test_path_does_not_run_along_the_edge():
    """Seen on the robot (23 Nov): an obstacle close to the edge, the path went between them and half of the
    robot was off the arena. The path now keeps half the width + EDGE_MARGIN_MM from the edges."""
    from src.vision.graph import edge_clearance
    near_edge = box(500, 190, 160, 160)                 # 110 mm from the bottom edge: grown, 30 mm short of it
    m = Map(*ARENA, [near_edge])
    fsm = RobotFSM(m, (900, 120))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fsm.step((100, 120, 0.0), [0] * 7, 0.1)
    path = np.array(fsm.global_nav.path)
    e = edge_clearance()
    assert e == pytest.approx(55.0)                     # half the width: it may run along the edge
    inner = path[1:-1]
    assert np.all(inner[:, 1] >= e) and np.all(inner[:, 1] <= ARENA[1] - e)
    assert inner[:, 1].max() > 270                      # it goes around above the obstacle, not below


def test_robot_body_stays_in_the_arena_along_the_path():
    state, _, poses, _ = drive([box(500, 190, 160, 160)], [], (100, 120, 0.0), (900, 120))
    assert state == State.GOAL
    assert poses[:, 1].min() > 55 - 10                  # half-width 55 mm: body at most ~1 cm off the edge


# ------------------------------------------------------------------ bottle on the robot (23 Nov)
# Map, start and goal of the run fsm_20261123_141803; a 74 mm bottle just after a waypoint, 143 mm from the
# bottom edge of the arena: room below it for the 110 mm robot. On the robot, the avoidance was ended by a false
# "target blocked", the bottle was added with the 80 mm margin, and the replanned path went the long way round.
BOTTLE_ARENA = (871.8, 820.8)
BOTTLE_MAP = [np.array(p, float) for p in ([[340, 409], [257, 243], [425, 261], [466, 348]],
                                           [[610, 405], [709, 371], [698, 451], [671, 512], [656, 534]],
                                           [[183, 591], [320, 660], [317, 667], [150, 726]])]
BOTTLE_START, BOTTLE_GOAL = (679.0, 265.0, -2.4365), (124.0, 254.0)


def bottle(cy=180.0, cx=352.0, r=37.0):
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def drive_bottle(t_max=150.0, **fsm_kwargs):
    config.use_arena(*BOTTLE_ARENA)
    fsm, phys = RobotFSM(Map(*BOTTLE_ARENA, BOTTLE_MAP), BOTTLE_GOAL, **fsm_kwargs), World([bottle()])
    pose, t, poses, min_phys = BOTTLE_START, 0.0, [BOTTLE_START], np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while t < t_max:
            cmd = fsm.step(pose, list(phys.prox(pose)), 0.1)
            if cmd.state in (State.GOAL, State.ERROR):
                break
            pose = move(pose, cmd.left, cmd.right, 0.1)
            poses.append(pose)
            min_phys = min(min_phys, phys.clearance(pose))
            t += 0.1
    return cmd.state, t, np.array(poses), min_phys


@pytest.mark.skip(reason="25 Nov: the local navigation is made for the printed cylinder (radius 65 mm), and the "
                         "FSM maps the whole cylinder: a 74 mm bottle is handled as a 130 mm cylinder, for which there "
                         "is no room below it here, so the long way round is right (55 s with the cylinder at that place)")
def test_bottle_passed_on_the_side(monkeypatch):
    state, t, poses, min_phys = drive_bottle()
    assert state == State.GOAL and t < 45
    assert poses[:, 1].max() < 400                       # below the bottle, not around the black obstacles
    assert min_phys > 5 and poses[:, 1].min() > 45        # does not touch the bottle, stays in the arena


@pytest.mark.skip(reason="local navigation v2 (turns and straight lines around our 65 mm object) no longer takes "
                         "the long way round the bottle with these former settings")
def test_bottle_with_the_former_settings_goes_the_long_way(monkeypatch):
    from src.fsm import fsm as fsm_module
    monkeypatch.setattr(fsm_module, "DETECTED_PAD_MM", 10.0)
    state, t, poses, _ = drive_bottle(blocked_target_mm=1e9, detected_margin=25.0, resume_path=False)
    assert state == State.GOAL and poses[:, 1].max() > 550 and t > 55


def test_target_behind_the_obstacle_is_not_blocked():
    """'Target blocked' only when the obstacle seen is within BLOCKED_TARGET_MM of the target."""
    fsm = RobotFSM(Map(*ARENA, []), (900, 600))
    fsm._seen_points = [np.c_[np.full(5, 400.0), np.linspace(300, 340, 5)]]   # a wall at x = 400
    assert not fsm._target_blocked_possible((600.0, 320.0))                    # 20 cm behind it
    assert fsm._target_blocked_possible((440.0, 320.0))                        # against it


def test_old_path_resumed_when_still_free():
    from src.global_navigation import GlobalNavigator
    fsm = RobotFSM(Map(*ARENA, []), (900, 100))
    fsm.global_nav = GlobalNavigator([(100.0, 100.0), (500.0, 300.0), (900.0, 100.0)])
    fsm.global_nav.index = 1
    fsm._set_detected([box(300, 450, 60, 60)])                                # an obstacle off the path
    assert fsm._resume_path((350.0, 250.0, 0.0)) == [(350.0, 250.0), (900.0, 100.0)]   # shortcut to the goal
    fsm._set_detected([box(700, 200, 60, 60)])                                # now on the last segment
    assert fsm._resume_path((350.0, 250.0, 0.0)) is None                      # replan


# ------------------------------------------------------------------ filter reset during an avoidance (24 Nov)
def _avoiding_fsm():
    """FSM in the middle of an avoidance: our object (a cylinder) on the straight path."""
    fsm, phys = RobotFSM(Map(*ARENA, []), (900, 350)), World([cylinder(500, 350)])
    pose = (100.0, 350.0, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(400):
            cmd = fsm.step(pose, list(phys.prox(pose)), 0.1)
            if fsm.local_nav.active:
                break
            pose = move(pose, cmd.left, cmd.right, 0.1)
    assert fsm.local_nav.active
    return fsm, phys, pose


def test_small_filter_reset_does_not_cancel_the_avoidance():
    """On the robot the bottle turned the robot by ~15 deg, the filter reset on the camera, and the FSM cancelled
    the avoidance (half-turn). A correction of 2 cm and 15 deg is not a kidnapping."""
    fsm, phys, pose = _avoiding_fsm()
    corrected = (pose[0] + 20.0, pose[1], pose[2] + np.radians(15))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cmd = fsm.step(corrected, list(phys.prox(corrected)), 0.1, localization_event="reset")
    assert "Localization reset" not in cmd.reason and fsm.local_nav.active


def test_filter_reset_after_a_real_jump_replans():
    fsm, phys, pose = _avoiding_fsm()
    moved = (pose[0] - 250.0, pose[1] + 200.0, pose[2])           # put down elsewhere
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cmd = fsm.step(moved, list(phys.prox(moved)), 0.1, localization_event="reset")
    assert cmd.reason == "Localization reset: path replanned" and not fsm.local_nav.active


def test_ir_readings_ignored_while_the_robot_is_lifted():
    """24 Nov: the first iteration read the IR sensors from while the robot was held (ground sensors 0):
    the FSM started an avoidance and put two obstacles that did not exist on the map."""
    held = [3439, 0, 4377, 3272, 2455, 3158, 0]
    states = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, ground in (("lifted", [0, 0]), ("on the floor", [800, 790])):
            fsm = RobotFSM(Map(*ARENA, []), (900, 350))
            states[name] = [fsm.step((100, 350, 0.0), held, 0.1, ground=ground).state for _ in range(3)]
            states[name + " points"] = sum(len(p) for p in fsm._seen_points)
    assert State.LOCAL in states["on the floor"] and states["on the floor points"] > 0   # an obstacle, on the floor
    assert State.LOCAL not in states["lifted"] and states["lifted points"] == 0
