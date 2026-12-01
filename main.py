"""The whole project: vision, map, Kalman filter, FSM (global and local navigation, motion control), Thymio.

    python main.py

One session: the camera is opened and the Thymio connected once, then as many trials as wanted, driven
from the buttons of the window (or their keys):
    Build map (M)   robot and goal off the arena: build the obstacle map
    Start (Space)   robot and goal placed (the window previews the path): start a trial
    Stop (S)        stop the robot, end the trial (camera, map and Thymio stay ready)
    Retry (Space)   after a trial: put the robot (and the goal) back, start a new trial on the same map
    K               keep the obstacles detected while avoiding for the next trials, or not
    Quit (Q)        stop everything (Ctrl+C in the terminal too)
Every trial is logged to data/tracker_logs/fsm_<date>_<time>.csv (+ _map.json): replay the filter with
notebooks/tune_filter.py, the FSM with notebooks/replay_fsm.py.
"""
import asyncio
import os
import sys
import time
import traceback

import numpy as np

from src.filtering import PoseTracker, load_calibration, new_log_path
from src.fsm import SENSOR_FIELDS, RobotFSM, State, save_map
from src.live_view import LiveView
from src.robot import connect, disconnect, set_motors, variable_updates
from src.vision import Vision

CONTROL_PERIOD = 0.1
ENABLE_MOTORS = True  # False: dry run (vision, filter and FSM, the robot does not move)
GOAL_TIMEOUT = 3.0    # s to find the goal marker when a trial starts

# Link with the Thymio. On 24 Nov (wireless Thymio) its sensor values froze and a motor command hung for 166 s:
# the robot, stopped by its own watchdog (1 s without a command), stayed still while the window showed "LOCAL".
LINK_TIMEOUT_S = 1.5   # s without new sensor values: link lost (normal runs: at most 0.7 s)
SEND_TIMEOUT_S = 1.0   # s for a motor command: beyond, the robot's watchdog has stopped it anyway
FRESH_TIMEOUT_S = 3.0  # s to receive fresh sensor values when a trial starts


class StepTimer:
    """Prints how long each step of the start takes (the start used to take minutes)."""

    def __init__(self):
        self.t0 = self.t = time.monotonic()

    def done(self, what):
        now = time.monotonic()
        print(f"[{now - self.t0:6.1f} s] {what} ({now - self.t:.1f} s)", flush=True)
        self.t = now


class LinkLost(Exception):
    """The Thymio no longer sends its sensors or no longer answers the motor commands."""


class ThymioLink:
    """Notices when the Thymio stops sending its sensors (does nothing on a simulated robot, whose messages
    are not counted)."""

    def __init__(self, node):
        self.node = node
        self.count = variable_updates(node)
        self.t_last = time.monotonic()

    def new_values(self):
        """New sensor values arrived since the last call (always True when the messages are not counted)."""
        count = variable_updates(self.node)
        if count is None:
            return True
        if count != self.count:
            self.count, self.t_last = count, time.monotonic()
            return True
        return False

    def check(self):
        if not self.new_values() and time.monotonic() - self.t_last > LINK_TIMEOUT_S:
            raise LinkLost(f"no sensor values for {time.monotonic() - self.t_last:.1f} s")

    async def wait_fresh(self, client):
        """Wait for sensor values sent from now on. The ones in node.v can be old: on 24 Nov the first
        iteration read values from while the robot was held in the air (ground sensors 0): the FSM started
        an avoidance and put two obstacles that did not exist on the map."""
        t0 = time.monotonic()
        self.new_values()
        while not self.new_values():
            if time.monotonic() - t0 > FRESH_TIMEOUT_S:
                raise LinkLost(f"no sensor values within {FRESH_TIMEOUT_S:.0f} s")
            await client.sleep(CONTROL_PERIOD)


async def send_motors(node, left, right):
    """set_motors, but a command the Thymio does not acknowledge in time is a lost link (not a hung loop)."""
    try:
        await asyncio.wait_for(set_motors(node, left, right), SEND_TIMEOUT_S)
    except asyncio.TimeoutError:
        raise LinkLost(f"motor command not acknowledged within {SEND_TIMEOUT_S:.0f} s") from None


async def find_goal(vision, timeout=GOAL_TIMEOUT):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        goal = vision.get_goal()
        if goal is not None:
            return goal
        await asyncio.sleep(CONTROL_PERIOD)
    return None


async def run_trial(number, vision, client, node, view, world_map, goal, calibration, known_points=()):
    """One trial, until the goal, an error, Stop or Quit. Returns (result, fsm): result is "goal", "error",
    "link lost", "stopped" or "quit"."""
    tracker = PoseTracker(calibration, log_path=new_log_path("fsm"), extra_fields=SENSOR_FIELDS)
    save_map(tracker.log_path.replace(".csv", "_map.json"), world_map, goal)
    # remember_obstacles=False: the local navigation's cylinders are never added to the map (the map stays the
    # camera's); after an avoidance the robot is back on its path and the FSM resumes it
    fsm = RobotFSM(world_map=world_map, goal=goal, remember_obstacles=False)
    #fsm.add_known_points(known_points)
    view.start_trial(fsm, number)
    print(f"Trial {number}: goal {tuple(round(v) for v in goal)}, log {tracker.log_path}", flush=True)
    left, right, result, last_line, lost = 0, 0, "stopped", None, None
    link = ThymioLink(node)
    t_start = time.monotonic()
    try:
        await link.wait_fresh(client)
        previous_time = time.monotonic()
        while True:
            now = time.monotonic()
            dt = now - previous_time
            previous_time = now

            # Thymio sensors and measured wheel speeds; latest camera pose.
            left_speed = node.v.motor.left.speed
            right_speed = node.v.motor.right.speed
            proximity = list(node.v.prox.horizontal)
            ground = list(node.v.prox.ground.delta)    # floor under the robot: kidnapping detection
            camera_pose = vision.get_robot_pose()
            link.check()

            # Pose estimate (odometry + EKF). The FSM inputs are logged too, to replay it.
            pose = tracker.update(left_speed, right_speed, camera_pose,
                                  t_camera=vision.t_capture if camera_pose is not None else None,
                                  targets=(left, right),          # commands sent at the previous iteration
                                  extra=[*proximity, *ground, dt])
            # FSM with the filtered pose (LOCAL navigation overrides GLOBAL motion control).
            cmd = fsm.step(pose=pose, proximity=proximity, dt=dt, localization_event=tracker.last_event,
                           ground=ground, pose_std=tracker.std)

            left, right = (cmd.left, cmd.right) if ENABLE_MOTORS else (0, 0)
            await send_motors(node, left, right)
            view.set_state(pose, camera_pose, tracker, cmd)

            line = f"  {cmd.state.name}: {cmd.reason}" if cmd.reason else f"  {cmd.state.name}"
            if line != last_line:                            # print the changes only
                print(line, flush=True)
                last_line = line

            if cmd.state == State.GOAL:
                result = "goal"
                break
            if cmd.state == State.ERROR:
                result = "error"
                break
            action = view.poll_action()
            if action in ("stop", "quit"):
                result = "stopped" if action == "stop" else "quit"
                break
            await client.sleep(CONTROL_PERIOD)
    except LinkLost as e:
        result, lost = "link lost", str(e)
    finally:
        try:
            await send_motors(node, 0, 0)
        except LinkLost:
            pass                                             # its watchdog stops it within 1 s
        tracker.close()
    summary = (f"{result}, {time.monotonic() - t_start:.0f} s, "
               f"{len(fsm.detected_obstacles)} obstacle(s) detected" + (f" ({lost})" if lost else ""))
    view.end_trial(summary)
    print(f"Trial {number}: {summary}", flush=True)
    return result, fsm


async def main():
    timer = StepTimer()
    vision = client = node = view = None
    try:
        vision = Vision()
        opening = getattr(getattr(vision, "source", None), "open_time_s", 0.0)
        timer.done(f"camera opened (OpenCV: {opening:.1f} s)")
        vision.setup()
        timer.done("arena found (4 corner markers)")

        # Live window with the buttons, refreshed in the background during the whole session.
        view = LiveView(vision)
        view_task = asyncio.create_task(view.run())
        view.message = "Connecting to the Thymio..."

        client, node = await connect()
        calibration = load_calibration(thymio_name=node.props["name"])
        view.robot_status = f"Thymio: {node.props['name']}"
        timer.done(f"Thymio connected ({node.props['name']})")

        world_map, known_points, trial = None, np.empty((0, 2)), 0
        view.phase = "map"
        view.message = "Remove the robot and the goal from the arena, then Build map (M)."
        while True:
            action = await view.wait_action()
            if action == "quit":
                break
            if action == "map":
                world_map, known_points = vision.build_map(), np.empty((0, 2))
                view.set_map(world_map)
                view.phase = "place"
                print(f"Map built: {len(world_map.obstacles)} obstacle(s)", flush=True)
                view.message = "Place the robot and the goal (the path is previewed), then Start (Space)."
                continue
            if action == "start" and world_map is not None:
                goal = await find_goal(vision)
                if goal is None:
                    view.message = "Goal marker not seen: place it in view, then Start (Space) again."
                    continue
                trial += 1
                kept = known_points if view.keep_obstacles else np.empty((0, 2))
                result, fsm = await run_trial(trial, vision, client, node, view, world_map, goal, calibration,
                                              kept)
                known_points = fsm.detected_points
                view.set_map(world_map, fsm.detected_obstacles if view.keep_obstacles else [])
                if result == "quit":
                    break
                view.message = ("Put the robot (and the goal) back, then Retry (Space). "
                                "New obstacles on the paper: Build map (M).")
                if result == "link lost":
                    view.message = ("Thymio link lost: check its battery and the radio dongle (or use the cable), "
                                    "then Retry (Space). If it happens again: restart the Thymio and main.py.")
    finally:
        # Motors first, then the rest (the camera last: releasing it can take seconds on Windows).
        if node is not None:
            try:
                await asyncio.wait_for(disconnect(node), 2 * SEND_TIMEOUT_S)
            except asyncio.TimeoutError:
                print("The Thymio does not answer: not unlocked (restart it).", flush=True)
        if client is not None:
            client.disconnect()                              # after the Thymio is stopped and unlocked
        if view is not None:
            view.close()
        if vision is not None:
            vision.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Stopped by user.")
    except Exception:
        traceback.print_exc()
        exit_code = 1
    # tdmclient reads the Thymio Device Manager in a thread that is not a daemon and stays blocked on the
    # socket even after client.disconnect(): Python would wait for it forever at exit (and a second Ctrl+C
    # cannot interrupt that wait on Windows). The robot is already stopped and unlocked, the logs closed.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
