"""Demonstrators of the Kalman filter (src/filtering/demo.py, report section 5.15).

The live part runs on a simulated Thymio and a camera that sees it, so that the cells of the report are known
to work before the robot is connected. Run from the repository root:
    python -m pytest notebooks/test_filter_demo.py -q
"""

import asyncio
import os
import sys

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib.pyplot as plt  # noqa: E402

from src.filtering import demo  # noqa: E402
from src.local_navigation.simulation import World  # noqa: E402
from src.local_navigation.test_local_navigation import FakeThymio  # noqa: E402
from src.vision import config  # noqa: E402

ARENA = (871.8, 820.8)


class Robot(FakeThymio):
    """Sends its variables like tdmclient (counted to notice a lost link)."""

    def __init__(self, *args, **kwargs):
        self.listeners = []
        super().__init__(*args, **kwargs)

    def add_variables_changed_listener(self, listener):
        self.listeners.append(listener)

    def _sense(self):
        super()._sense()
        for listener in self.listeners:
            listener(self, {})

    def disconnect(self):
        pass


class Camera:
    """Sees the simulated robot exactly, at every iteration."""

    def __init__(self, robot):
        self.robot, self.t_capture, self.frame = robot, None, None

    def get_robot_pose(self):
        self.t_capture = self.robot.clock
        return tuple(self.robot.pose)

    def close(self):
        pass


@pytest.fixture
def rig(monkeypatch, tmp_path):
    config.use_arena(*ARENA)
    monkeypatch.setattr(demo, "LOG_DIR", str(tmp_path))
    robot = Robot(World([]), (300.0, 300.0, 0.0))
    rig = asyncio.run(demo.connect_rig(robot="baptiste", vision=Camera(robot), client=robot))
    yield rig, robot
    config.use_default()


@pytest.fixture
def no_plots(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda *a, **k: plt.close("all"))


def record(rig, robot, **kwargs):
    async def run():
        return await demo.drive_and_record(rig, show=False, clock=lambda: robot.clock, **kwargs)
    return asyncio.run(run())


def test_drives_around_the_rectangle_and_logs_the_camera_while_hidden(rig):
    rig, robot = rig
    path = record(rig, robot, duration=60, hide=[(20, 8)])
    log = demo.load_log(path)
    hidden = log["camera_hidden"] == 1
    assert 7 < np.sum(np.diff(log["t"])[hidden[1:]]) < 9           # 8 s hidden from the filter
    assert not np.isnan(log["cam_x"][hidden]).any()                 # ... but the camera is still logged
    moved = np.sum(np.hypot(np.diff(log["cam_x"]), np.diff(log["cam_y"])))
    assert moved > 1000                                              # it drives around the rectangle
    corners = demo.rectangle(*ARENA)
    assert np.all((log["cam_x"] > corners[:, 0].min() - 80) & (log["cam_x"] < corners[:, 0].max() + 80))
    assert "reset" not in log["event"] and robot.targets == [0, 0]  # stopped at the end


def test_lifting_the_robot_stops_it_and_moving_it_restarts_the_filter(rig):
    rig, robot = rig

    async def kidnap():
        await asyncio.sleep(0)
        while robot.clock < 15:
            await asyncio.sleep(0)
        robot.lifted = True
        while robot.clock < 17:
            await asyncio.sleep(0)
        assert robot.targets == [0, 0]                               # lifted: motors off
        x, y, th = robot.pose
        robot.pose, robot.lifted = (x + 250.0, y + 100.0, th), False

    async def both():
        task = asyncio.create_task(kidnap())
        path = await demo.drive_and_record(rig, duration=25, show=False, clock=lambda: robot.clock)
        await task
        return path

    original_sleep = robot.sleep

    async def sleep(duration):                                       # let the kidnapper run between steps
        await original_sleep(duration)
        await asyncio.sleep(0)
    robot.sleep = sleep
    log = demo.load_log(asyncio.run(both()))
    assert "reset" in log["event"]


def test_demonstrators_run_on_the_saved_runs(no_plots):
    r = demo.hidden_camera(demo.DEFAULT_LOG, 20, 10)
    assert r.hidden.sum() > 0 and "camera" in r.event
    r = demo.kidnapping(demo.DEFAULT_LOG, at=30, shift=(200, 0, 0))
    assert r.event.count("rejected") == 2 and r.event.count("reset") == 1
    r = demo.kidnapping(demo.REAL_KIDNAPPING_LOG)
    assert "reset" in r.event


def test_a_small_shift_is_absorbed_without_restart(no_plots):
    r = demo.kidnapping(demo.DEFAULT_LOG, at=30, shift=(15, 0, 0))
    assert "reset" not in r.event
