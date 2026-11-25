"""Tests of the local navigation, in the simulator (no robot needed). From the repository root:

    python -m pytest src/local_navigation -q
    python -m src.local_navigation.test_local_navigation      # same, without pytest
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root, to import src/

from src.local_navigation import ALIGN, AROUND, BACK, IDLE, LEFT, RIGHT, TURN, LocalNavigator, config  # noqa: E402
from src.local_navigation.sensors import distance_to_prox, prox_to_distance  # noqa: E402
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
    for d in (5, 20, 45, 80, 110):
        assert abs(prox_to_distance(distance_to_prox(d)) - d) < 1e-6
    assert distance_to_prox(math.inf) == 0
    assert prox_to_distance(0) == math.inf


def test_prox_model_has_no_reading_below_1000():
    # Course tutorial: the reading is 0 (nothing seen) or between ~1000 (far) and 4000+ (close).
    v = distance_to_prox(np.linspace(0, 200, 401))
    assert np.all((v == 0) | (v >= 1000))
    world = World([cylinder(200, 0)])
    for x in np.linspace(0, 150, 31):
        p = world.prox((x, 0.0, 0.0), noise_std=150, rng=np.random.default_rng(int(x)))
        assert np.all((p == 0) | (p >= 1000)), p


# ------------------------------------------------------------------ the manoeuvre around the cylinder
def test_idle_when_nothing_seen():
    cmd = LocalNavigator().step([0] * 7, (0, 0, 0), TARGET, 0.1)
    assert not cmd.active and not cmd.finished and cmd.state == IDLE


def test_all_scenarios_reach_the_target_without_touching_the_cylinder():
    for name in SCENARIOS:
        for kwargs in ({}, dict(NOISY, seed=1), dict(NOISY, seed=2)):
            r = run_scenario(name, **kwargs)
            assert r.reached and not r.collided, (name, kwargs, r.events)
            assert r.min_clearance > 3, (name, kwargs, round(r.min_clearance, 1))   # planned gap 15 mm
            assert r.active.any(), name


def test_head_on_ends_back_on_the_line_behind_it_with_the_start_heading():
    nav = LocalNavigator()
    pose, gap = drive_until_finished(World([cylinder(400, 0)]), nav)
    assert math.radians(30) < nav.turned_away < math.radians(55)         # turned to the tangent, ~40 deg
    assert abs(pose[1]) < 25 and pose[0] > 500                           # back on its line, behind it
    assert abs(math.degrees(pose[2])) <= 6                               # same heading as before
    assert gap > 5


def test_offset_cylinder_also_ends_back_on_the_line_with_the_start_heading():
    for offset in (-90, -40, 40, 90):
        nav = LocalNavigator()
        pose, gap = drive_until_finished(World([cylinder(400, offset)]), nav)
        assert abs(pose[1]) < 30 and pose[0] > 450, (offset, pose)
        assert abs(math.degrees(pose[2])) <= 6, (offset, pose)
        assert gap > 5, (offset, gap)


def test_diagonal_path_ends_on_the_diagonal_with_its_heading():
    heading = math.atan2(230, 400)
    nav = LocalNavigator()
    pose, _ = drive_until_finished(World([cylinder(400, 0)]), nav, pose=(0.0, -230.0, heading),
                                   target=(800.0, 230.0))
    off_line = -(pose[0] - 0.0) * math.sin(heading) + (pose[1] + 230.0) * math.cos(heading)
    assert abs(off_line) < 30 and abs(math.degrees(pose[2] - heading)) <= 6, pose


def test_robot_never_strays_more_than_the_circle_radius_from_its_path():
    for name in ("head-on", "offset left 40", "offset right 40", "diagonal path", "waypoint behind it"):
        r = run_scenario(name, **NOISY, seed=3)
        assert r.max_deviation < config.ORBIT_RADIUS + 15, (name, round(r.max_deviation))


def test_goes_around_by_the_free_side():
    for offset, side in ((40, LEFT), (-40, RIGHT)):     # cylinder on the left: kept on the left, passes right
        nav = LocalNavigator()
        world = World([cylinder(400, offset)])
        pose = START
        while not nav.active:
            nav.step(world.prox(pose), pose, TARGET, 0.1)
            pose = move(pose, 110, 110, 0.1)
        assert nav.side == side, (offset, nav.side)


def test_virtual_readings_on_one_side_make_it_pass_on_the_other_side():
    # The FSM adds virtual readings for the black map obstacles: strong on the right -> pass on the left.
    nav = LocalNavigator()
    nav.step([0, 2000, 2600, 2400, 3500, 0, 0], (0, 0, 0), TARGET, 0.1)
    assert nav.side == RIGHT          # cylinder kept on the right: the robot goes around by the left


def test_centre_of_the_cylinder_is_estimated_within_15_mm():
    # The beam is wide (~24 deg): seen from the side, the points are placed a bit off -> up to ~13 mm.
    for offset in (-80, -40, 0, 40, 80):
        world, nav, pose = World([cylinder(400, offset)]), LocalNavigator(), START
        while nav.state != AROUND:
            cmd = nav.step(world.prox(pose), pose, TARGET, 0.1)
            pose = move(pose, *((cmd.left, cmd.right) if cmd.active else (110, 110)), 0.1)
        assert math.dist(nav.center, (400, offset)) < 15, (offset, nav.center)


def test_circle_is_widened_when_the_cylinder_is_closer_than_estimated():
    # Wrong estimate on purpose: the centre placed 35 mm too far. The front sensors then see the cylinder
    # too close, the circle is widened, and the robot still does not touch it.
    class Wrong(LocalNavigator):
        def fit_center(self, points, guess):
            return 400.0, -35.0 if self.side == LEFT else 35.0
    nav = Wrong()
    r = run(World([cylinder(400, 0)]), nav, START, TARGET)
    assert r.reached and not r.collided, r.events


def test_waypoint_on_the_cylinder_is_reported_blocked_and_behind_it_is_not():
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


def test_one_finished_per_cylinder():
    r = run_scenario("two cylinders")
    starts = [e for _, e in r.events if e.startswith("start")]
    ends = [e for _, e in r.events if e.startswith("end")]
    assert len(starts) == len(ends) == 2, r.events


def test_without_pose_it_goes_around_with_its_own_dead_reckoning():
    # Robot tested alone (no camera, no target): the navigator integrates its own wheel commands.
    r = run(World([cylinder(400, 0)]), LocalNavigator(), START, None, max_time=40)
    ends = [e for _, e in r.events if e.startswith("end")]
    assert not r.collided and ends and "back on its line" in ends[0], r.events


def test_state_goes_idle_turn_around_back_align_idle():
    nav, world, pose, seen = LocalNavigator(), World([cylinder(400, 0)]), START, []
    for _ in range(500):
        cmd = nav.step(world.prox(pose), pose, TARGET, 0.1)
        if not seen or seen[-1] != nav.state:
            seen.append(nav.state)
        if cmd.finished:
            break
        pose = move(pose, *((cmd.left, cmd.right) if cmd.active else (110, 110)), 0.1)
    assert seen == [IDLE, TURN, AROUND, BACK, ALIGN, IDLE], seen


def test_whole_fsm_goes_around_a_cylinder_on_its_path():
    """RobotFSM (global path + motion control + this local navigation): a cylinder on the straight path."""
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


def test_cylinder_closing_a_passage_next_to_a_black_obstacle_takes_the_other_way():
    """No room for the half circle on either side (black obstacle above, arena edge below): the FSM's map check
    tells the local navigation, which turns towards the cylinder and gives up; the cylinder is added to the
    map, the path is replanned above the black obstacle. The robot keeps off the black paper."""
    import warnings
    from src.fsm import RobotFSM, State
    from src.local_navigation.simulation import box
    from src.vision import Map, config as vision_config

    saved = vision_config.ARENA_W_MM, vision_config.ARENA_H_MM, dict(vision_config.CORNER_IDS)
    vision_config.use_arena(1000.0, 700.0)
    try:
        black = [box(500, 350, 200, 200)]                     # y 250..450: passage below it
        for cy in (65, 40):                                   # passage of 120 / 145 mm between them
            fsm = RobotFSM(Map(1000.0, 700.0, black), (900.0, 200.0))
            phys, blk, pose, ys, no_room = World([cylinder(500, cy)]), World(black), (100.0, 200.0, 0.0), [], False
            gap_cyl = gap_black = math.inf
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(1500):
                    cmd = fsm.step(pose, list(phys.prox(pose)), 0.1)
                    no_room = no_room or fsm.local_nav.no_room
                    if cmd.state in (State.GOAL, State.ERROR):
                        break
                    pose = move(pose, cmd.left, cmd.right, 0.1)
                    ys.append(pose[1])
                    gap_cyl, gap_black = min(gap_cyl, phys.clearance(pose)), min(gap_black, blk.clearance(pose))
            assert cmd.state == State.GOAL, (cy, cmd.reason)
            assert no_room, cy
            assert max(ys) > 450, cy                          # went round above the black obstacle
            assert gap_cyl > 20 and gap_black > 15, (cy, gap_cyl, gap_black)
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
    assert _steps(nav, 1, FLOOR, prox=(0, 2500, 3000, 1500, 0, 0, 0))[0].active
    lifted = _steps(nav, 2, AIR, prox=(0, 2500, 3000, 1500, 0, 0, 0))
    assert nav.center is None                                                # the cylinder is forgotten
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
