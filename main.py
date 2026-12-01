"""Main entry point coordinating vision, filtering, navigation and Thymio.

    python main.py

Controls:
    M       Build map
    Space   Start / Retry
    S       Stop
    Q       Quit

Each trial is logged to data/tracker_logs/ for offline replay.
"""

import asyncio
import os
import sys
import time
import traceback

from src.filtering import PoseTracker, load_calibration, new_log_path
from src.fsm import RobotFSM, State
from src.vision import Vision, save_map
from src.live_view import LiveView
from src.robot import connect, disconnect, ThymioLink, LinkLost, send_motors, SEND_TIMEOUT_S

CONTROL_PERIOD = 0.1
ENABLE_MOTORS = True
GOAL_TIMEOUT = 3.0

SENSOR_FIELDS = [f"prox_{i}" for i in range(7)] + [
    "ground_0", "ground_1", "fsm_dt"
]


async def find_goal(vision, timeout=GOAL_TIMEOUT):
    t0 = time.monotonic()

    while time.monotonic() - t0 < timeout:
        goal = vision.get_goal()

        if goal is not None:
            return goal

        await asyncio.sleep(CONTROL_PERIOD)

    return None


async def run_trial(
    number, vision, client, node, view,
    world_map, goal, calibration
):
    tracker = PoseTracker(
        calibration,
        log_path=new_log_path("fsm"),
        extra_fields=SENSOR_FIELDS
    )

    save_map(
        tracker.log_path.replace(".csv", "_map.json"),
        world_map,
        goal
    )

    fsm = RobotFSM(world_map, goal)
    view.start_trial(fsm, number)

    print(
        f"Trial {number}: goal {tuple(round(v) for v in goal)}, "
        f"log {tracker.log_path}",
        flush=True
    )

    left, right = 0, 0
    result, last_line, lost = "stopped", None, None

    link = ThymioLink(node)
    t_start = time.monotonic()

    try:
        await link.wait_fresh(client, CONTROL_PERIOD)
        previous_time = time.monotonic()

        while True:
            now = time.monotonic()
            dt = now - previous_time
            previous_time = now

            left_speed = node.v.motor.left.speed
            right_speed = node.v.motor.right.speed
            proximity = list(node.v.prox.horizontal)
            ground = list(node.v.prox.ground.delta)
            camera_pose = vision.get_robot_pose()

            link.check()

            pose = tracker.update(
                left_speed,
                right_speed,
                camera_pose,
                t_camera=vision.t_capture if camera_pose is not None else None,
                targets=(left, right),
                extra=[*proximity, *ground, dt]
            )

            cmd = fsm.step(
                pose=pose,
                proximity=proximity,
                dt=dt,
                localization_event=tracker.last_event,
                ground=ground
            )

            left, right = (
                (cmd.left, cmd.right) if ENABLE_MOTORS else (0, 0)
            )

            await send_motors(node, left, right)
            view.set_state(pose, camera_pose, tracker, cmd)

            line = (
                f"  {cmd.state.name}: {cmd.reason}"
                if cmd.reason else f"  {cmd.state.name}"
            )

            if line != last_line:
                print(line, flush=True)
                last_line = line

            if cmd.state in (State.GOAL, State.ERROR):
                result = cmd.state.name.lower()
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
            pass

        tracker.close()

    summary = f"{result}, {time.monotonic() - t_start:.0f} s"

    if lost:
        summary += f" ({lost})"

    view.end_trial(summary)
    print(f"Trial {number}: {summary}", flush=True)

    return result


async def main():
    vision = client = node = view = None

    try:
        vision = Vision()
        vision.setup()

        view = LiveView(vision)
        view_task = asyncio.create_task(view.run())
        view.message = "Connecting to the Thymio..."

        client, node = await connect()
        calibration = load_calibration(thymio_name=node.props["name"])

        view.robot_status = f"Thymio: {node.props['name']}"

        world_map, trial = None, 0

        view.phase = "map"
        view.message = (
            "Remove the robot and the goal from the arena, "
            "then Build map (M)."
        )

        while True:
            action = await view.wait_action()

            if action == "quit":
                break

            if action == "map":
                world_map = vision.build_map()
                view.set_map(world_map)
                view.phase = "place"

                print(
                    f"Map built: {len(world_map.obstacles)} obstacle(s)",
                    flush=True
                )

                view.message = (
                    "Place the robot and the goal "
                    "(the path is previewed), then Start (Space)."
                )

                continue

            if action == "start" and world_map is not None:
                goal = await find_goal(vision)

                if goal is None:
                    view.message = (
                        "Goal marker not seen: place it in view, "
                        "then Start (Space) again."
                    )
                    continue

                trial += 1

                result = await run_trial(
                    trial, vision, client, node, view,
                    world_map, goal, calibration
                )

                if result == "quit":
                    break

                view.message = (
                    "Put the robot (and the goal) back, "
                    "then Retry (Space). "
                    "New obstacles on the paper: Build map (M)."
                )

                if result == "link lost":
                    view.message = (
                        "Thymio link lost: check its battery "
                        "and the radio dongle (or use the cable), "
                        "then Retry (Space). "
                        "If it happens again: restart the Thymio and main.py."
                    )

    finally:
        if node is not None:
            try:
                await asyncio.wait_for(
                    disconnect(node),
                    2 * SEND_TIMEOUT_S
                )
            except asyncio.TimeoutError:
                print(
                    "The Thymio does not answer: not unlocked (restart it).",
                    flush=True
                )

        if client is not None:
            client.disconnect()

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

    # Prevent the tdmclient background thread from blocking Python's exit.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)