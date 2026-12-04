"""main.py: a whole session with the buttons, on a simulated Thymio and a camera that sees it perfectly.

Build map -> Start (the robot goes around a box to the goal) -> Retry (robot put back) -> Stop -> Quit.
Run from the repository root:   python -m pytest notebooks/test_session.py -q
"""

import asyncio
import glob
import os
import sys
import warnings

import numpy as np
import pytest
import src.robot.connection as connection

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import main  # noqa: E402
from src.filtering import Calibration  # noqa: E402
from src.live_view import LiveView  # noqa: E402
from src.local_navigation import LocalNavigator  # noqa: E402
from src.local_navigation.simulation import World, box  # noqa: E402
from src.local_navigation.test_local_navigation import FLOOR, FakeThymio  # noqa: E402
from src.robot import track_updates  # noqa: E402
from src.vision import Map, config  # noqa: E402

ARENA = (1000.0, 700.0)
START, GOAL = (100.0, 350.0, 0.0), (900.0, 350.0)
BOX = box(500, 350, 120, 120)                    # physical, unknown to the map


class Robot(FakeThymio):
    """Also sends its variables like tdmclient (counted to notice a lost link). frozen: the sensors no longer
    update; hung: the motor commands are never acknowledged (the two faults of 24 Nov)."""

    def __init__(self, *args, **kwargs):
        self.listeners, self.frozen, self.hung = [], False, False
        super().__init__(*args, **kwargs)

    def add_variables_changed_listener(self, listener):
        self.listeners.append(listener)

    def _sense(self):
        if not self.frozen:
            super()._sense()
            for listener in self.listeners:
                listener(self, {})

    async def set_variables(self, values):
        if self.hung:
            await asyncio.sleep(3600)
        await super().set_variables(values)

    async def sleep(self, duration):              # the fake robot moves; let the other tasks run too
        await super().sleep(duration)
        await asyncio.sleep(0)

    def disconnect(self):                         # also the client: main.py closes it at the end
        pass


class Camera:
    """Sees the simulated robot exactly; the map has no black obstacle."""

    def __init__(self, robot):
        self.robot, self.source, self.t_capture = robot, None, None
        self.frame, self.arena, self.goal = None, None, GOAL

    def setup(self):
        pass

    def get_robot_pose(self):
        return tuple(self.robot.pose)

    def get_goal(self):
        return GOAL

    def build_map(self):
        return Map(*ARENA, [])

    def close(self):
        self.closed = True


@pytest.fixture
def session(monkeypatch, tmp_path):
    config.use_arena(*ARENA)
    robot = Robot(World([BOX]), START)
    camera = Camera(robot)
    views, logs = [], iter(str(tmp_path / f"fsm_{i}.csv") for i in range(10))
    disconnected = []

    async def connect():
        track_updates(robot)
        return robot, robot

    async def disconnect(node):
        node.targets = [0, 0]
        disconnected.append(True)

    def view_factory(vision):
        views.append(LiveView(vision, show=False, period=0.01))
        return views[-1]

    # main.py measures dt with time.monotonic(); the fake robot moves 0.1 s per step: give main.py its clock
    from types import SimpleNamespace
    monkeypatch.setattr(main, "time", SimpleNamespace(monotonic=lambda: robot.clock))
    monkeypatch.setattr(connection, "time", main.time)
    monkeypatch.setattr(main, "Vision", lambda: camera)
    monkeypatch.setattr(main, "LiveView", view_factory)
    monkeypatch.setattr(main, "connect", connect)
    monkeypatch.setattr(main, "disconnect", disconnect)
    monkeypatch.setattr(main, "load_calibration",
                        lambda **kw: Calibration(speed_factor=0.35164, wheelbase_mm=94.61, motor_speed_var=9.0))
    monkeypatch.setattr(main, "new_log_path", lambda prefix="fsm": next(logs))
    yield robot, views, tmp_path, disconnected
    config.use_default()


async def until(cond, timeout=60.0):
    t0 = asyncio.get_running_loop().time()
    while not cond():
        assert asyncio.get_running_loop().time() - t0 < timeout, "timeout"
        await asyncio.sleep(0.005)


def test_whole_session_with_the_buttons(session):
    robot, views, tmp_path, disconnected = session
    seen = {}

    async def user():
        await until(lambda: views and views[0].phase == "map")
        view = views[0]
        assert not view.allowed("start")                 # no map yet
        view.push("start")                               # ignored
        view.push("map")
        await until(lambda: view.phase == "place")
        seen["map before"] = [p.copy() for p in view.world_map.obstacles]
        view.push("start")
        await until(lambda: view.phase == "running")
        await until(lambda: view.phase == "done")         # trial 1: around the box to the goal
        seen["trial 1"] = view.trial_info
        seen["map after"] = list(view.world_map.obstacles)
        robot.pose = START                               # put back by hand
        view.push("start")                               # Retry
        await until(lambda: view.phase == "running" and view.trial == 2)
        await asyncio.sleep(0.05)
        view.push("stop")
        await until(lambda: view.phase == "done")
        seen["trial 2"] = view.trial_info
        seen["motors after stop"] = list(robot.targets)
        view.push("quit")

    async def both():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            await asyncio.gather(main.main(), user())

    asyncio.run(asyncio.wait_for(both(), 120))
    assert seen["trial 1"].startswith("goal")
    before, after = seen["map before"], seen["map after"]   # the map never changes: the box seen by the sensors
    assert len(before) == len(after)                         # is not added to it
    assert all(np.array_equal(p, q) for p, q in zip(before, after))
    assert seen["trial 2"].startswith("stopped")
    assert seen["motors after stop"] == [0, 0]
    assert disconnected and robot.targets == [0, 0]
    assert len(glob.glob(str(tmp_path / "fsm_*.csv"))) == 2           # one log per trial
    assert len(glob.glob(str(tmp_path / "fsm_*_map.json"))) == 2


def test_buttons_offered_by_phase():
    view = LiveView(Camera(Robot(World([]), START)), show=False)
    view.phase = "running"
    view.push("map")
    assert view.poll_action() is None                                 # not offered while running
    view.push("stop")
    assert view.poll_action() == "stop"
    view.phase = "done"
    view._on_key(ord("k"))
    assert view.poll_action() is None                                 # K does nothing (switch removed)
    view._on_key(ord(" "))
    assert view.poll_action() == "start"                              # Space = Start / Retry


def test_window_draws_the_buttons_and_the_mouse_clicks_them():
    view = LiveView(Camera(Robot(World([]), START)), show=False)
    view.phase = "place"
    view.refresh()
    assert view.last_image is not None and view.last_image.shape[0] > 648
    action, x0, y0, x1, y1 = next(b for b in view._buttons if b[0] == "start")
    view._on_mouse(4, (x0 + x1) // 2, (y0 + y1) // 2, 0, None)        # 4 = cv2.EVENT_LBUTTONUP
    assert view.poll_action() == "start"


def run_main(user):
    async def both():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            await asyncio.gather(main.main(), user())

    asyncio.run(asyncio.wait_for(both(), 120))


async def start_trial(view):
    await until(lambda: view.phase == "map")
    view.push("map")
    await until(lambda: view.phase == "place")
    view.push("start")
    await until(lambda: view.phase == "running")


@pytest.mark.parametrize("fault, why", [("frozen", "no sensor values"), ("hung", "not acknowledged")])
def test_lost_link_ends_the_trial(session, fault, why):
    """24 Nov: the sensor values froze and a motor command hung for 166 s; the robot stood still in "LOCAL"."""
    robot, views, tmp_path, disconnected = session
    seen = {}

    async def user():
        await until(lambda: views)
        view = views[0]
        await start_trial(view)
        await until(lambda: robot.clock > 2.0)
        setattr(robot, fault, True)
        await until(lambda: view.phase == "done", timeout=20)
        seen["info"], seen["message"] = view.trial_info, view.message
        view.push("quit")

    run_main(user)
    assert seen["info"].startswith("link lost") and why in seen["info"]
    assert "Thymio link lost" in seen["message"]


def test_old_sensor_values_are_not_used_at_the_start(session, monkeypatch):
    """The values read before the trial (here: an obstacle right in front) are replaced by fresh ones first."""
    robot, views, tmp_path, disconnected = session
    seen = {}
    starts = []                                      # where each avoidance starts (the map is not changed in main.py)
    original_plan = LocalNavigator.plan

    def recording_plan(self, real, prox, pose, target):
        starts.append(pose)
        return original_plan(self, real, prox, pose, target)
    monkeypatch.setattr(LocalNavigator, "plan", recording_plan)

    async def user():
        await until(lambda: views)
        view = views[0]
        robot.frozen = True
        robot.v.prox.horizontal = [3439, 0, 4377, 3272, 2455, 3158, 0]
        robot.v.prox.ground.delta = list(FLOOR)
        robot.frozen = False                         # fresh values come with the next message
        await start_trial(view)
        await until(lambda: view.phase == "done")
        seen["info"] = view.trial_info
        view.push("quit")

    run_main(user)
    assert seen["info"].startswith("goal")
    assert starts and all(p[0] > 200 for p in starts)   # only for the box at x = 500, never at the start (x = 100)
