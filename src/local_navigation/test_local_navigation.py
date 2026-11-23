"""Tests of the local navigation, in the simulator (no robot needed). From the repository root:

    python -m pytest src/local_navigation -q
    python -m src.local_navigation.test_local_navigation      # same, without pytest
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root, to import src/

from src.local_navigation import AVOIDING, IDLE, LEFT, RIGHT, LocalNavigator  # noqa: E402
from src.local_navigation.sensors import distance_to_prox, mirror, prox_to_distance  # noqa: E402
from src.local_navigation.simulation import SCENARIOS, World, box, run, run_scenario  # noqa: E402

START, TARGET = (0.0, 0.0, 0.0), (800.0, 0.0)


def check_scenario(name, noise_std=0.0, seed=0):
    r = run_scenario(name, noise_std=noise_std, seed=seed)
    assert r.reached, f"{name}: target not reached ({r.events})"
    assert not r.collided, f"{name}: collision (clearance {r.min_clearance:.1f} mm)"
    assert r.active.any(), f"{name}: the obstacle was never avoided"
    return r


# ------------------------------------------------------------------ sensors
def test_prox_model_roundtrip():
    for d in (5, 20, 45, 80, 110):
        assert abs(prox_to_distance(distance_to_prox(d)) - d) < 1e-6
    assert distance_to_prox(math.inf) == 0
    assert prox_to_distance(0) == math.inf


def test_prox_model_has_no_reading_below_1000():
    # Course tutorial: the reading is 0 (nothing seen) or between ~1000 (far) and 4000+ (close).
    v = distance_to_prox(np.linspace(0, 200, 401))
    assert np.all((v == 0) | (v >= 1000))
    world = World([box(200, 0, 100, 300)])
    for x in np.linspace(0, 150, 31):
        p = world.prox((x, 0.0, 0.0), noise_std=150, rng=np.random.default_rng(int(x)))
        assert np.all((p == 0) | (p >= 1000)), p


def test_mirror():
    p = [1, 2, 3, 4, 5, 6, 7]
    assert list(mirror(p)) == [5, 4, 3, 2, 1, 7, 6]
    assert list(mirror(mirror(p))) == p


# ------------------------------------------------------------------ navigator unit behaviour
def test_idle_when_nothing_seen():
    nav = LocalNavigator()
    cmd = nav.step([0] * 7, pose=(0, 0, 0), target=(500, 0), dt=0.1)
    assert not cmd.active and cmd.state == IDLE and not cmd.finished


def test_detects_front_obstacle_and_turns_away():
    nav = LocalNavigator()
    cmd = nav.step([0, 2500, 3000, 1500, 0, 0, 0], dt=0.1)   # obstacle in front, a bit on the left
    assert cmd.active and cmd.state == AVOIDING and cmd.side == LEFT
    assert cmd.left > cmd.right, "obstacle on the left: should turn right"


def test_side_choice_is_symmetric():
    p = [0, 2500, 3000, 1500, 0, 0, 0]
    a = LocalNavigator().step(p, dt=0.1)
    b = LocalNavigator().step(mirror(p), dt=0.1)
    assert (a.side, b.side) == (LEFT, RIGHT)
    assert math.isclose(a.left, b.right) and math.isclose(a.right, b.left)


def test_side_choice_follows_target_when_obstacle_centred():
    p = [0, 2000, 3000, 2000, 0, 0, 0]
    # Target on the left -> go around by the left -> obstacle kept on the right.
    assert LocalNavigator().step(p, pose=(0, 0, 0), target=(500, 300), dt=0.1).side == RIGHT
    assert LocalNavigator().step(p, pose=(0, 0, 0), target=(500, -300), dt=0.1).side == LEFT


def test_outer_sensor_alone_does_not_trigger():
    # Passing next to an obstacle (seen at 40° on the side, not very close) is not "in the way".
    assert not LocalNavigator().obstacle_in_way([2000, 0, 0, 0, 0, 0, 0])


def test_reactive_mode_finishes_when_clear():
    nav = LocalNavigator()
    nav.step([0, 0, 3000, 0, 0, 0, 0], dt=0.1)
    finished = [nav.step([0] * 7, dt=0.1).finished for _ in range(40)]
    assert any(finished), "should finish once nothing has been seen for clear_time"
    assert not nav.active


# ------------------------------------------------------------------ closed loop in the simulator
def test_no_obstacle_is_never_active():
    r = run(World([]), LocalNavigator(), START, TARGET)
    assert r.reached and not r.active.any()


def test_scenarios():
    for name in SCENARIOS:
        check_scenario(name)


def test_scenarios_with_sensor_noise():
    for name in SCENARIOS:
        for seed in range(3):
            check_scenario(name, noise_std=80.0, seed=seed)


def test_reactive_mode_in_simulator():
    r = run(World([box(400, 0, 150, 150)]), LocalNavigator(), START, None, max_time=40)
    assert not r.collided and r.active.any() and not r.active[-1]


def test_waypoint_under_obstacle_is_skipped():
    # Pitfall from the course: "students go to the next waypoint that is under the obstacle".
    # The obstacle covers waypoint 1: the robot must not circle it forever, but skip to waypoint 2.
    world = World([box(400, 0, 160, 160)])
    for wp1 in [(400, 0), (400, 60), (330, -40)]:
        r = run(world, LocalNavigator(), START, None, waypoints=[wp1, (800, 0)], max_time=90)
        texts = [e for _, e in r.events]
        assert r.reached and not r.collided, (wp1, texts)
        assert "skip to waypoint 1" in texts, (wp1, texts)


def test_reachable_waypoint_behind_obstacle_is_not_skipped():
    # Waypoint just past the obstacle but free: reached normally, never reported blocked.
    world = World([box(400, 0, 150, 150)])
    r = run(world, LocalNavigator(), START, None, waypoints=[(650, 0), (900, 0)])
    assert r.reached and not r.collided
    assert not any("skip" in e for _, e in r.events), r.events


def test_finished_reported_once_per_avoidance():
    r = run_scenario("two boxes")
    starts = [e for _, e in r.events if e.startswith("start")]
    ends = [e for _, e in r.events if e.startswith("end")]
    assert len(starts) == len(ends) >= 1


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

    fake = FakeThymio(World([box(400, 0, 150, 150)]))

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
