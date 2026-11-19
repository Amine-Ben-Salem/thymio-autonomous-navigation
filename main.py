import asyncio
import time

from src.filtering import PoseTracker, load_calibration
from src.fsm import RobotFSM, State
from src.robot import connect, disconnect, set_motors
from src.vision import Vision

CONTROL_PERIOD = 0.1
ENABLE_MOTORS = False  # Set to True for real robot tests

async def main():
    vision = None
    node = None

    try:
        # Initialize the vision system.
        vision = Vision()
        vision.setup()

        # Build the static map without the robot or goal marker.
        print("Remove the robot and goal marker from the arena.")
        await asyncio.to_thread(input, "Press Enter to build the map...")

        world_map = vision.build_map()

        # Detect the goal.
        print("Place the robot and goal marker in the arena.")
        await asyncio.to_thread(input, "Press Enter to start goal detection...")

        goal = None

        while goal is None:
            goal = vision.get_goal()

            if goal is None:
                await asyncio.sleep(CONTROL_PERIOD)

        print(f"Goal detected: {goal}")

        # Connect to Thymio.
        client, node = await connect()

        # Initialize the Kalman filter and odometry.
        calibration = load_calibration(thymio_name=node.props["name"])
        tracker = PoseTracker(calibration)

        # Initialize FSM.
        # MotionController is created internally by RobotFSM.
        fsm = RobotFSM(world_map=world_map, goal=goal)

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

            # Get the latest camera measurement.
            camera_pose = vision.get_robot_pose()

            # Update the pose estimate (odometry + EKF).
            pose = tracker.update(
                left_speed,
                right_speed,
                camera_pose,
                t_camera=vision.t_capture
                if camera_pose is not None else None,
            )

            # Update FSM using the filtered pose.
            # LOCAL navigation overrides GLOBAL motion control.
            cmd = fsm.step(
                pose=pose,
                proximity=proximity,
                dt=dt,
                tracker_event=tracker.last_event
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

            # Stop at goal or on error.
            if cmd.state in (State.GOAL, State.ERROR):
                break

            await client.sleep(CONTROL_PERIOD)

    finally:
        # Always stop the motors and release resources.
        if node is not None:
            await disconnect(node)

        if vision is not None:
            vision.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("Stopped by user.")
