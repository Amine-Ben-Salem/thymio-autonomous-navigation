"""Tests of the local navigation, in the simulator (no robot needed). From the repository root:

    python -m pytest src/local_navigation -q
    python -m src.local_navigation.test_local_navigation      # same, without pytest
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root, to import src/

from src.local_navigation import (ALIGN, FORWARD, IDLE, LEFT, RIGHT, TURN, LocalNavigator, bearing_to,  # noqa: E402
                                  config)
from src.local_navigation.sensors import PROX_MIN_READING, distance_to_prox, prox_to_distance  # noqa: E402
from src.local_navigation.simulation import (SCENARIOS, World, cylinder, goto_command, move, run,  # noqa: E402
                                             run_scenario)

START, TARGET = (0.0, 0.0, 0.0), (800.0, 0.0)
NOISY = dict(noise_std=60, pose_noise=(5.0, 0.03))      # proximity noise, pose noise (camera + filter)


def drive_until_finished(world, nav, pose=START, target=TARGET, t_max=60.0, dt=0.1):
    """Go-to-target + local navigation until the avoidance ends. Returns (pose at the end, min gap)."""
    gap = math.inf
    for _ in range(int(t_max / dt)):
        cmd = nav.step(world.prox(pose), pose, target, dt)
        if cmd.finished:
            return pose, gap
        left, right = (cmd.left, cmd.right) if cmd.active else goto_command(pose, target, 110)
        pose = move(pose, left, right, dt)
        gap = min(gap, world.clearance(pose))
    raise AssertionError("the avoidance did not end")


# ------------------------------------------------------------------ sensor model
def test_prox_model_roundtrip():
    for d in (5, 20, 45, 65):
        assert abs(prox_to_distance(distance_to_prox(d)) - d) < 1e-6
    assert distance_to_prox(math.inf) == 0
    assert prox_to_distance(0) == math.inf


def test_prox_model_has_no_reading_below_its_minimum():
    # The reading is 0 (nothing seen) or at least PROX_MIN_READING (the sensor jumps from 0 to it).
    v = distance_to_prox(np.linspace(0, 200, 401))
    assert np.all((v == 0) | (v >= PROX_MIN_READING))
    world = World([cylinder(200, 0)])
    for x in np.linspace(0, 150, 31):
        p = world.prox((x, 0.0, 0.0), noise_std=150, rng=np.random.default_rng(int(x)))
        assert np.all((p == 0) | (p >= PROX_MIN_READING)), p


# ------------------------------------------------------------------ the path around the object
def test_idle_when_nothing_seen():
    cmd = LocalNavigator().step([0] * 7, (0, 0, 0), TARGET, 0.1)
    assert not cmd.active and not cmd.finished and cmd.state == IDLE


def test_head_on_path_is_the_drawing():
    """Head-on: P1 at (x cos alpha, -h), P2 at y = config.Y past the centre of the object, Q on the line (the
    first diagonal mirrored); the robot passes on the right; X and Y are those of config.py."""
    nav = LocalNavigator()
    world, pose = World([cylinder(400, 0)]), START
    while not nav.active:
        cmd = nav.step(world.prox(pose), pose, TARGET, 0.1)
        if not cmd.active:
            pose = move(pose, 110, 110, 0.1)
    (x1, y1), (x2, y2), (xq, yq) = nav.points
    ahead = nav.center[0] - pose[0]
    assert nav.side == RIGHT
    assert abs(y1 + config.SIDESTEP) < 15 and abs(y2 - y1) < 1e-6 and abs(yq) < 1e-6
    assert abs(math.dist(pose[:2], (x1, y1)) - config.X) < 20                # x
    assert abs((x2 - pose[0]) - (ahead + config.Y)) < 1e-6                   # y past the centre
    assert abs((xq - x2) - (x1 - pose[0])) < 1e-6                             # back: the first diagonal mirrored


def test_head_on_ends_back_on_the_line_behind_it_with_the_start_heading():
    nav = LocalNavigator()
    pose, gap = drive_until_finished(World([cylinder(400, 0)]), nav)
    assert abs(pose[1]) < 15 and pose[0] > 400 + config.OBSTACLE_RADIUS      # back on its line, past the object
    assert abs(math.degrees(pose[2])) <= 4                                  # along it
    assert gap > config.SIDE_GAP - 8, gap


def test_the_first_turn_is_alpha():
    nav, world, pose, turned = LocalNavigator(), World([cylinder(400, 0)]), START, None
    for _ in range(400):
        cmd = nav.step(world.prox(pose), pose, TARGET, 0.1)
        if nav.state == FORWARD and turned is None:
            turned = abs(pose[2])
        pose = move(pose, *((cmd.left, cmd.right) if cmd.active else (110, 110)), 0.1)
        if cmd.finished:
            break
    assert abs(math.degrees(turned) - math.degrees(config.ALPHA)) < 6, math.degrees(turned)


def test_offset_object_also_ends_back_on_the_line_without_touching_it():
    for offset in (-60, -30, -15, 15, 30, 60):
        nav = LocalNavigator()
        pose, gap = drive_until_finished(World([cylinder(400, offset)]), nav)
        assert abs(pose[1]) < 20 and abs(math.degrees(pose[2])) <= 4, (offset, pose)
        assert gap > 2, (offset, gap)        # planned SIDE_GAP; the centre can be ~15 mm off


def test_side_is_away_from_the_object_and_right_when_head_on():
    for offset, side in ((30, RIGHT), (-30, LEFT), (0, RIGHT)):   # object on the left: pass on the right
        nav, world, pose = LocalNavigator(), World([cylinder(400, offset)]), START
        while not nav.active:
            nav.step(world.prox(pose), pose, TARGET, 0.1)
            pose = move(pose, 110, 110, 0.1)
        assert nav.side == side, (offset, nav.side)


def test_virtual_readings_on_one_side_make_it_pass_on_the_other_side():
    # The FSM adds virtual readings for the black map obstacles: strong on the right -> pass on the left.
    nav = LocalNavigator()
    real = [0, 0, 3800, 0, 0, 0, 0]
    nav.step([0, 0, 3800, 3500, 4500, 0, 0], (0, 0, 0), TARGET, 0.1, real_prox=real)
    assert nav.side == LEFT


def test_centre_of_the_object_is_estimated_within_20_mm():
    for offset in (-40, -20, 0, 20, 40):
        world, nav, pose = World([cylinder(400, offset)]), LocalNavigator(), START
        while not nav.active:
            nav.step(world.prox(pose), pose, TARGET, 0.1)
            pose = move(pose, 110, 110, 0.1)
        assert math.dist(nav.center, (400, offset)) < 20, (offset, nav.center)


def test_no_room_on_either_side_turns_then_gives_up():
    nav = LocalNavigator()
    nav.path_is_free = lambda points: False
    world, pose = World([cylinder(400, 0)]), START
    for _ in range(200):
        cmd = nav.step(world.prox(pose), pose, TARGET, 0.1)
        if cmd.finished:
            break
        pose = move(pose, *((cmd.left, cmd.right) if cmd.active else (110, 110)), 0.1)
    assert cmd.finished and "no room" in cmd.reason and nav.no_room
    assert abs(abs(math.degrees(bearing_to(pose, nav.center))) - 90) < 6    # the object is now beside it


def test_the_map_check_picks_the_other_side():
    nav = LocalNavigator()
    nav.path_is_free = lambda points: all(p[1] > -20 for p in points)        # nothing below the line
    world, pose = World([cylinder(400, 0)]), START
    while not nav.active:
        nav.step(world.prox(pose), pose, TARGET, 0.1)
        pose = move(pose, 110, 110, 0.1)
    assert nav.side == LEFT and not nav.no_room


def test_waypoint_on_the_object_is_reported_blocked_and_behind_it_is_not():
    on = run_scenario("waypoint on it")
    assert on.reached and any("skip to waypoint" in e for _, e in on.events), on.events
    behind = run_scenario("waypoint behind it")
    assert behind.reached and not any("skip" in e for _, e in behind.events), behind.events


def test_final_goal_is_never_reported_blocked():
    nav = LocalNavigator()
    world, pose = World([cylinder(400, 0)]), START
    for _ in range(600):
        cmd = nav.step(world.prox(pose), pose, (400.0, 0.0), 0.1, can_skip=False)
        if cmd.finished:
            assert not cmd.target_blocked
            return
        pose = move(pose, *((cmd.left, cmd.right) if cmd.active else (110, 110)), 0.1)
    raise AssertionError("never finished")


def test_all_scenarios_reach_the_target_without_touching_the_object():
    for name in SCENARIOS:
        for kwargs in ({}, dict(NOISY, seed=1), dict(NOISY, seed=2)):
            r = run_scenario(name, **kwargs)
            assert r.reached and not r.collided, (name, kwargs, r.events)


def test_one_finished_per_object():
    r = run_scenario("two cylinders")
    starts = [e for _, e in r.events if e.startswith("start")]
    ends = [e for _, e in r.events if e.startswith("end")]
    assert len(starts) == len(ends) >= 2, r.events


def test_without_pose_it_goes_around_with_its_own_dead_reckoning():
    # Robot tested alone (no camera, no target): the navigator integrates its own wheel commands.
    r = run(World([cylinder(400, 0)]), LocalNavigator(), START, None, max_time=40)
    ends = [e for _, e in r.events if e.startswith("end")]
    assert not r.collided and ends and "back on the path" in ends[0], r.events


def test_state_sequence_is_turn_forward_three_times_then_align():
    nav, world, pose, seen = LocalNavigator(), World([cylinder(400, 0)]), START, []
    for _ in range(500):
        cmd = nav.step(world.prox(pose), pose, TARGET, 0.1)
        if not seen or seen[-1] != nav.state:
            seen.append(nav.state)
        if cmd.finished:
            break
        pose = move(pose, *((cmd.left, cmd.right) if cmd.active else (110, 110)), 0.1)
    assert seen == [IDLE, TURN, FORWARD, TURN, FORWARD, TURN, FORWARD, ALIGN, IDLE], seen


def test_whole_fsm_goes_around_an_object_on_its_path():
    """RobotFSM (global path + motion control + this local navigation): an object on the straight path."""
    import warnings
    from src.fsm import RobotFSM, State
    from src.vision import Map, config as vision_config

    saved = vision_config.ARENA_W_MM, vision_config.ARENA_H_MM, dict(vision_config.CORNER_IDS)
    vision_config.use_arena(1000.0, 700.0)
    try:
        fsm = RobotFSM(Map(1000.0, 700.0, []), goal=(900.0, 350.0))
        world, pose, states, gap = World([cylinder(500, 350)]), (100.0, 350.0, 0.0), set(), math.inf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(1500):
                cmd = fsm.step(pose, list(world.prox(pose)), 0.1)
                states.add(cmd.state)
                if cmd.state in (State.GOAL, State.ERROR):
                    break
                pose = move(pose, cmd.left, cmd.right, 0.1)
                gap = min(gap, world.clearance(pose))
        assert cmd.state == State.GOAL and State.LOCAL in states, (cmd.state, cmd.reason)
        assert gap > 8, gap
    finally:
        vision_config.ARENA_W_MM, vision_config.ARENA_H_MM, vision_config.CORNER_IDS = saved


def test_object_next_to_a_black_obstacle_is_passed_on_the_free_side():
    """The FSM's map check: the object a bit to the right of the path, a black obstacle above it -> the sensors
    alone would pass on the left, over the black paper; the map check makes the robot pass on the right."""
    import warnings
    from src.fsm import RobotFSM, State
    from src.local_navigation.simulation import box
    from src.vision import Map, config as vision_config

    saved = vision_config.ARENA_W_MM, vision_config.ARENA_H_MM, dict(vision_config.CORNER_IDS)
    vision_config.use_arena(1000.0, 700.0)
    try:
        black = [box(500, 530, 200, 140)]                     # y 460..600, the path at y 350 below it
        fsm = RobotFSM(Map(1000.0, 700.0, black), (900.0, 350.0))
        phys, blk, pose = World([cylinder(500, 340)]), World(black), (100.0, 350.0, 0.0)
        gap_obj = gap_black = math.inf
        sides = set()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(1500):
                cmd = fsm.step(pose, list(phys.prox(pose)), 0.1)
                if fsm.local_nav.active:
                    sides.add(fsm.local_nav.side)
                if cmd.state in (State.GOAL, State.ERROR):
                    break
                pose = move(pose, cmd.left, cmd.right, 0.1)
                gap_obj, gap_black = min(gap_obj, phys.clearance(pose)), min(gap_black, blk.clearance(pose))
        assert cmd.state == State.GOAL, cmd.reason
        assert sides == {RIGHT}, sides
        assert gap_obj > 5 and gap_black > 10, (gap_obj, gap_black)
    finally:
        vision_config.ARENA_W_MM, vision_config.ARENA_H_MM, vision_config.CORNER_IDS = saved


# ------------------------------------------------------------------ robot test code, on a fake Thymio
class FakeThymio:
    """Stands in for tdmclient's client and node: the robot lives in the simulator."""

    def __init__(self, world, start=(0.0, 0.0, 0.0)):
        from types import SimpleNamespace as NS
        self.world, self.pose, self.clock = world, tuple(start), 0.0
        self.targets = [0, 0]
        self.v = NS(prox=NS(horizontal=[0] * 7, ground=NS(delta=list(FLOOR))),
                    motor=NS(left=NS(speed=0), right=NS(speed=0)))
        self.lifted = False      # set True to simulate a kidnapping (ground sensors see nothing)
        self.props = {"name": "fake"}
        self.locked = False
        self.running = False
        self.events, self.program, self.led = {}, None, None
        self.variable_writes = 0
        self._sense()

    def _sense(self):
        self.v.prox.horizontal = [int(v) for v in self.world.prox(self.pose)]
        self.v.prox.ground.delta = list(AIR if self.lifted else FLOOR)
        self.v.motor.left.speed, self.v.motor.right.speed = self.targets

    # client API
    async def sleep(self, duration):
        from src.local_navigation.simulation import move
        self.pose = move(self.pose, *self.targets, duration)
        self.clock += duration
        self._sense()

    # node API
    async def wait_for_node(self):
        return self

    async def lock(self):
        self.locked = True

    async def unlock(self):
        self.locked = False

    async def wait_for_variables(self, names):
        pass

    async def set_variables(self, values):
        self.targets = [values["motor.left.target"][0], values["motor.right.target"][0]]
        self.variable_writes += 1

    # program on the robot (robot_test.load_driver): the `drive` event sets the motors and the LED
    async def register_events(self, events):
        self.events = dict(events)

    async def compile(self, program):
        self.program = program
        return None

    async def run(self):
        self.running = True

    async def stop(self):
        self.running = False

    async def send_events(self, events):
        assert self.running and set(events) <= set(self.events), events
        left, right, *led = events["drive"]
        assert len(led) == 3 and all(-500 <= v <= 500 for v in (left, right))
        self.targets, self.led = [left, right], led


def test_robot_test_code_on_fake_thymio():
    import asyncio
    import src.local_navigation.robot_test as rt

    fake = FakeThymio(World([cylinder(400, 0)]))

    class FakeTime:          # robot_test measures dt with time.monotonic(): use the simulated clock
        @staticmethod
        def monotonic():
            return fake.clock

    real_time = rt.time
    rt.time = FakeTime
    try:
        async def scenario():
            client, node = await rt.connect(client=fake)
            log = await rt.run_test(client, node, mode="target", dist=800, max_time=120, verbose=False)
            await rt.disconnect(node)
            return log
        log = asyncio.run(scenario())
    finally:
        rt.time = real_time
    assert log["arrived"], log["events"]
    assert any(log["active"]) and any("start" in e for _, e in log["events"])
    assert fake.targets == [0, 0] and not fake.locked, "motors must be stopped and the node unlocked"
    assert fake.variable_writes == 0, "the motors must be driven with events, not set_variables"
    assert not fake.running, "the driver program must be stopped at disconnect"
    assert math.dist(fake.pose[:2], (800, 0)) < 40, "dead reckoning should match the (perfect) fake robot"
    assert fake.world.clearance(fake.pose) > 0


def test_driver_program_transpiles_to_thymio_aseba():
    from tdmclient.atranspiler import ATranspiler
    import src.local_navigation.robot_test as rt
    from src.robot.connection import DRIVER_PROGRAM      # moved to src/robot (shared with main.py)
    aseba = ATranspiler.simple_transpile(DRIVER_PROGRAM)
    for expected in ("onevent drive", "motor.left.target", "motor.right.target", "call leds.top(",
                     "timer.period[0] = 100", "onevent timer0", "watchdog >= 10"):
        assert expected in aseba, (expected, aseba)


def test_set_motors_clips_to_thymio_range():
    import asyncio
    import src.local_navigation.robot_test as rt
    fake = FakeThymio(World([]))

    async def scenario():
        await rt.load_driver(fake)
        await rt.set_motors(fake, 900, -700, rt.LED_GO)
        await rt.disconnect(fake)
        return fake.targets
    fake_targets = []
    real_send = fake.send_events

    async def spy(events):
        fake_targets.append(list(events["drive"][:2]))
        await real_send(events)
    fake.send_events = spy
    asyncio.run(scenario())
    assert fake_targets[0] == [500, -500]


# ------------------------------------------------------------------ kidnapping (ground sensors)
FLOOR, AIR = [800, 790], [3, 0]          # prox.ground.delta on white paper / robot lifted


def _steps(nav, n, ground, prox=(0,) * 7, dt=0.1, **kw):
    return [nav.step(list(prox), dt=dt, ground=ground, **kw) for _ in range(n)]


def test_kidnapping_detected_after_lifted_time_and_while_lifted():
    nav = LocalNavigator()
    assert not any(c.kidnapping_detected for c in _steps(nav, 5, FLOOR))
    cmds = _steps(nav, 6, AIR)
    assert [c.kidnapping_detected for c in cmds] == [False] + [True] * 5     # 0.2 s = 2 steps
    assert cmds[1].reason.startswith("kidnapping") and cmds[2].reason == ""
    assert all(not c.active and not c.kidnapping_finished for c in cmds)


def test_kidnapping_finished_once_after_on_floor_time():
    nav = LocalNavigator()
    _steps(nav, 3, AIR)
    cmds = _steps(nav, 15, FLOOR)
    finished = [c.kidnapping_finished for c in cmds]
    assert finished.count(True) == 1 and finished.index(True) == 9           # 1 s = 10 steps
    assert all(c.kidnapping_detected for c in cmds[:9])                      # still kidnapped
    assert not any(c.kidnapping_detected for c in cmds[9:])
    assert cmds[9].reason.startswith("kidnapping finished")


def test_put_down_and_lifted_again_restarts_the_wait():
    nav = LocalNavigator()
    _steps(nav, 3, AIR)
    _steps(nav, 5, FLOOR)                                                    # 0.5 s on the floor
    _steps(nav, 1, AIR)                                                      # lifted again
    finished = [c.kidnapping_finished for c in _steps(nav, 15, FLOOR)]
    assert finished.index(True) == 9                                         # a full second again


def test_one_sensor_on_the_floor_or_a_dark_floor_is_not_a_kidnapping():
    for ground in ([3, 800], [800, 3], [120, 110]):                          # edge / black paper
        assert not any(c.kidnapping_detected for c in _steps(LocalNavigator(), 20, ground)), ground


def test_no_ground_readings_means_no_kidnapping_detection():
    nav = LocalNavigator()
    cmds = [nav.step([0] * 7, dt=0.1) for _ in range(20)]
    assert not any(c.kidnapping_detected or c.kidnapping_finished for c in cmds)


def test_kidnapping_during_avoidance_forgets_the_avoidance():
    nav = LocalNavigator()
    assert _steps(nav, 1, FLOOR, prox=(0, 3800, 4300, 3800, 0, 0, 0))[0].active
    lifted = _steps(nav, 2, AIR, prox=(0, 3800, 4300, 3800, 0, 0, 0))
    assert nav.center is None                                                # the object is forgotten
    assert lifted[-1].kidnapping_detected and not lifted[-1].active and not nav.active
    _steps(nav, 10, FLOOR)                                                   # back, nothing in front
    cmd = _steps(nav, 1, FLOOR)[0]
    assert not cmd.active and not cmd.kidnapping_detected


def test_kidnapping_goes_through_the_fsm():
    """Gabin's RobotFSM: lifted -> KIDNAPPING with the motors stopped; put down elsewhere -> path
    replanned from the new pose -> GLOBAL again."""
    from src.fsm import RobotFSM, State
    from src.vision import Map, config

    saved = config.ARENA_W_MM, config.ARENA_H_MM, dict(config.CORNER_IDS)
    config.use_arena(1000.0, 700.0)
    try:
        fsm = RobotFSM(Map(1000.0, 700.0, []), goal=(900.0, 350.0), map_sensors=False)
        pose, prox = (100.0, 350.0, 0.0), [0] * 7
        cmds = [fsm.step(pose, prox, 0.1, ground=FLOOR) for _ in range(3)]
        assert cmds[-1].state == State.GLOBAL and max(cmds[-1].left, cmds[-1].right) > 0

        cmds = [fsm.step(pose, prox, 0.1, ground=AIR) for _ in range(5)]
        assert all(c.state == State.KIDNAPPING and c.left == 0 and c.right == 0 for c in cmds[1:])

        pose = (500.0, 150.0, 1.0)                                           # put down elsewhere
        cmds = [fsm.step(pose, prox, 0.1, ground=FLOOR) for _ in range(12)]
        reasons = [c.reason for c in cmds]
        assert "Kidnapping finished: path replanned" in reasons, reasons
        i = reasons.index("Kidnapping finished: path replanned")
        assert all(c.state == State.KIDNAPPING and c.left == c.right == 0 for c in cmds[:i])
        assert cmds[-1].state == State.GLOBAL
        assert np.allclose(fsm.global_nav.path[0], pose[:2])                 # replanned from the new pose
    finally:
        config.ARENA_W_MM, config.ARENA_H_MM, config.CORNER_IDS = saved


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, f in tests:
        try:
            f()
            print(f"ok    {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
