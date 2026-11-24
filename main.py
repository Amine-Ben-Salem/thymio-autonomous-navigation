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
import time

import numpy as np

from src.filtering import PoseTracker, load_calibration, new_log_path
from src.fsm import SENSOR_FIELDS, RobotFSM, State, save_map
from src.live_view import LiveView
from src.robot import connect, disconnect, set_motors
from src.vision import Vision

CONTROL_PERIOD = 0.1
ENABLE_MOTORS = True  # False: dry run (vision, filter and FSM, the robot does not move)
GOAL_TIMEOUT = 3.0    # s to find the goal marker when a trial starts


class StepTimer:
    """Prints how long each step of the start takes (the start used to take minutes)."""

    def __init__(self):
        self.t0 = self.t = time.monotonic()

    def done(self, what):
        now = time.monotonic()
        print(f"[{now - self.t0:6.1f} s] {what} ({now - self.t:.1f} s)", flush=True)
        self.t = now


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
    "stopped" or "quit"."""
    tracker = PoseTracker(calibration, log_path=new_log_path("fsm"), extra_fields=SENSOR_FIELDS)
    save_map(tracker.log_path.replace(".csv", "_map.json"), world_map, goal)
    fsm = RobotFSM(world_map=world_map, goal=goal)
    #fsm.add_known_points(known_points)
    view.start_trial(fsm, number)
    print(f"Trial {number}: goal {tuple(round(v) for v in goal)}, log {tracker.log_path}", flush=True)
    left, right, result, last_line = 0, 0, "stopped", None
    t_start = previous_time = time.monotonic()
    try:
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

            # Pose estimate (odometry + EKF). The FSM inputs are logged too, to replay it.
            pose = tracker.update(left_speed, right_speed, camera_pose,
                                  t_camera=vision.t_capture if camera_pose is not None else None,
                                  targets=(left, right),          # commands sent at the previous iteration
                                  extra=[*proximity, *ground, dt])
            # FSM with the filtered pose (LOCAL navigation overrides GLOBAL motion control).
            cmd = fsm.step(pose=pose, proximity=proximity, dt=dt, localization_event=tracker.last_event,
                           ground=ground, pose_std=tracker.std)

            left, right = (cmd.left, cmd.right) if ENABLE_MOTORS else (0, 0)
            await set_motors(node, left, right)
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
    finally:
        await set_motors(node, 0, 0)
        tracker.close()
    summary = (f"{result}, {time.monotonic() - t_start:.0f} s, "
               f"{len(fsm.detected_obstacles)} obstacle(s) detected")
    view.end_trial(summary)
    print(f"Trial {number}: {summary}", flush=True)
    return result, fsm


async def main():
    timer = StepTimer()
    vision = node = view = None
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
    finally:
        # Motors first, then the rest (the camera last: releasing it can take seconds on Windows).
        if node is not None:
            await disconnect(node)
        if view is not None:
            view.close()
        if vision is not None:
            vision.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Stopped by user.")
