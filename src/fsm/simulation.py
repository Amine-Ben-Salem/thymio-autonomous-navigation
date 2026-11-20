
from types import SimpleNamespace

import pytest

import src.fsm.fsm as fsm_module
from .fsm import RobotFSM, State


class FakeGlobalNavigation:
    def __init__(self, path, tolerance=20.0):
        self.path = path
        self.index = 0

    def get_target(self, position):
        return self.path[-1]


class FakeLocalNavigator:
    def __init__(self):
        self.result = self.command()
        self.reset_count = 0

    @staticmethod
    def command(active=False, finished=False,
                target_blocked=False, left=0, right=0):
        return SimpleNamespace(
            active=active,
            finished=finished,
            target_blocked=target_blocked,
            left=left,
            right=right,
            reason=""
        )

    def step(self, proximity, pose, target, dt, can_skip=True):
        return self.result

    def reset(self):
        self.reset_count += 1


@pytest.fixture
def setup_fsm(monkeypatch):
    plans = []
    motion_calls = []

    # Replace vision and global planning.
    monkeypatch.setattr(
        fsm_module, "grow_obstacles", lambda world_map: []
    )

    monkeypatch.setattr(
        fsm_module,
        "visibility_graph",
        lambda world_map, start, goal, grown: ([], start, goal)
    )

    def fake_pathfinding(segments, start, goal, planner):
        plans.append((start, goal))
        return [start, goal], [], 0

    monkeypatch.setattr(
        fsm_module, "global_path_find", fake_pathfinding
    )
    monkeypatch.setattr(
        fsm_module, "GlobalNavigator", FakeGlobalNavigation
    )

    def motion_controller(pose, target):
        motion_calls.append((pose, target))
        return 100, 100

    local = FakeLocalNavigator()

    fsm = RobotFSM(
        world_map={},
        goal=(500, 100),
        motion_controller=motion_controller,
        local_nav=local
    )

    return fsm, local, plans, motion_calls


POSE = (100, 100, 0)
NO_OBSTACLE = [0] * 7
DT = 0.1


def test_global_navigation(setup_fsm):
    fsm, local, plans, motion_calls = setup_fsm

    cmd = fsm.step(POSE, NO_OBSTACLE, DT)

    assert cmd.state == State.GLOBAL
    assert (cmd.left, cmd.right) == (100, 100)
    assert cmd.target == (500, 100)
    assert len(plans) == 1
    assert len(motion_calls) == 1


def test_local_navigation_priority(setup_fsm):
    fsm, local, plans, motion_calls = setup_fsm

    local.result = local.command(
        active=True, left=60, right=130
    )

    cmd = fsm.step(POSE, [0, 0, 4000, 0, 0, 0, 0], DT)

    assert cmd.state == State.LOCAL
    assert (cmd.left, cmd.right) == (60, 130)
    assert len(motion_calls) == 0


def test_avoidance_finished(setup_fsm):
    fsm, local, plans, motion_calls = setup_fsm

    local.result = local.command(active=True, left=60, right=130)
    fsm.step(POSE, NO_OBSTACLE, DT)

    # Local navigation reports the end of avoidance.
    local.result = local.command(finished=True)
    cmd = fsm.step((150, 120, 0), NO_OBSTACLE, DT)

    assert cmd.state == State.GLOBAL
    assert (cmd.left, cmd.right) == (0, 0)
    assert len(plans) == 2

    # Normal waypoint tracking resumes.
    local.result = local.command()
    cmd = fsm.step((150, 120, 0), NO_OBSTACLE, DT)

    assert cmd.state == State.GLOBAL
    assert (cmd.left, cmd.right) == (100, 100)


def test_goal_reached(setup_fsm):
    fsm, local, plans, motion_calls = setup_fsm

    cmd = fsm.step((495, 100, 0), NO_OBSTACLE, DT)

    assert cmd.state == State.GOAL
    assert (cmd.left, cmd.right) == (0, 0)


def test_tracker_reset(setup_fsm):
    fsm, local, plans, motion_calls = setup_fsm

    fsm.step(POSE, NO_OBSTACLE, DT)

    cmd = fsm.step(
        (200, 150, 0),
        NO_OBSTACLE,
        DT,
        tracker_event="reset"
    )

    assert cmd.state == State.GLOBAL
    assert (cmd.left, cmd.right) == (0, 0)
    assert len(plans) == 2
    assert local.reset_count == 1


def test_no_initial_pose(setup_fsm):
    fsm, local, plans, motion_calls = setup_fsm

    cmd = fsm.step(None, NO_OBSTACLE, DT)

    assert cmd.state == State.INIT
    assert (cmd.left, cmd.right) == (0, 0)
    assert len(plans) == 0
