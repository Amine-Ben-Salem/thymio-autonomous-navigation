import asyncio
import time

from src.filtering import PoseTracker, load_calibration, new_log_path
from src.fsm import SENSOR_FIELDS, RobotFSM, State, save_map
from src.live_view import LiveView
from src.robot import connect, disconnect, set_motors
from src.vision import Vision, grow_obstacles

CONTROL_PERIOD = 0.1
ENABLE_MOTORS = True  # Set to True for real robot tests

async def main():
    vision = None
    node = None
    view = None
    tracker = None

    try:
        # Initialize the vision system.
        vision = Vision()
        vision.setup()

        # Live window (camera, map, visibility graph, path, poses), refreshed in the background
        # during every step, also while waiting for Enter in the terminal.
        view = LiveView(vision)
        view_task = asyncio.create_task(view.run())

        # Build the static map without the robot or goal marker.
        print("Remove the robot and goal marker from the arena.")
        view.message = "Remove the robot and the goal, then press Enter in the terminal"
        await asyncio.to_thread(input, "Press Enter to build the map...")

        world_map = vision.build_map()
        view.world_map, view.grown = world_map, grow_obstacles(world_map)

        # Detect the goal. The window shows a preview of the visibility graph and of the path
        # from the robot to the goal while they are placed.
        print("Place the robot and goal marker in the arena.")
        view.message = "Place the robot and the goal (path preview), then press Enter in the terminal"
        await asyncio.to_thread(input, "Press Enter to start goal detection...")

        goal = None
        view.message = "Looking for the goal marker..."

        while goal is None:
            goal = vision.get_goal()

            if goal is None:
                await asyncio.sleep(CONTROL_PERIOD)

        print(f"Goal detected: {goal}")
        view.message = "Connecting to the Thymio..."

        # Connect to Thymio.
        client, node = await connect()

        # Initialize the Kalman filter and odometry. Every iteration is written to
        # data/tracker_logs/fsm_<date>_<time>.csv with the sensors, and the map and the goal to
        # fsm_<date>_<time>_map.json: replay the filter with notebooks/tune_filter.py, the FSM (obstacles
        # detected while avoiding) with notebooks/replay_fsm.py.
        calibration = load_calibration(thymio_name=node.props["name"])
        tracker = PoseTracker(calibration, log_path=new_log_path("fsm"), extra_fields=SENSOR_FIELDS)
        save_map(tracker.log_path.replace(".csv", "_map.json"), world_map, goal)
        print(f"Log: {tracker.log_path}")
        left, right = 0, 0

        # Initialize FSM.
        # MotionController is created internally by RobotFSM.
        fsm = RobotFSM(world_map=world_map, goal=goal)
        view.fsm, view.grown = fsm, fsm.grown_obstacles
        view.message = ""

        previous_time = time.monotonic()

        # Main control loop.
        while True:
            now = time.monotonic()
            dt = now - previous_time
            previous_time = now

            # Read Thymio sensors and measured wheel speeds.
            left_speed = node.v.motor.left.speed
            right_speed = node.v.motor.right.speed
            proximity = list(node.v.prox.horizontal)
            ground = list(node.v.prox.ground.delta)    # floor under the robot: kidnapping detection

            # Get the latest camera measurement.
            camera_pose = vision.get_robot_pose()

            # Update the pose estimate (odometry + EKF).
            pose = tracker.update(
                left_speed,
                right_speed,
                camera_pose,
                t_camera=vision.t_capture
                if camera_pose is not None else None,
                targets=(left, right),      # commands sent at the previous iteration
                extra=[*proximity, *ground, dt],      # SENSOR_FIELDS: to replay the FSM
            )

            # Update FSM using the filtered pose.
            # LOCAL navigation overrides GLOBAL motion control.
            cmd = fsm.step(
                pose=pose,
                proximity=proximity,
                dt=dt,
                localization_event=tracker.last_event,
                ground=ground,
                pose_std=tracker.std,       # sensor points are kept only with a reliable pose
            )

            # Apply motor commands.
            if ENABLE_MOTORS:
                left = cmd.left
                right = cmd.right
            else:
                left = 0
                right = 0

            await set_motors(node, left, right)

            # Debug information.
            print(
                f"State: {cmd.state.name} | "
                f"Pose: {pose} | "
                f"Target: {cmd.target} | "
                f"Motors: ({left:.1f}, {right:.1f}) | "
                f"Reason: {cmd.reason}"
            )

            view.set_state(pose, camera_pose, tracker, cmd)

            # Stop at goal, on error, or on 'q' in the window.
            if cmd.state in (State.GOAL, State.ERROR) or view.quit:
                break

            await client.sleep(CONTROL_PERIOD)

        # Keep the window open on the final state until 'q'.
        await set_motors(node, 0, 0)
        view.message = f"Finished: {cmd.state.name} ({cmd.reason}). Press q in this window to close."
        while not view.quit:
            await asyncio.sleep(0.1)

    finally:
        # Always stop the motors and release resources.
        if node is not None:
            await disconnect(node)

        if tracker is not None:
            tracker.close()

        if view is not None:
            view.close()

        if vision is not None:
            vision.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("Stopped by user.")
