"""The vision module on its own, without the robot (report, section 2.9).

    from src.vision.simulation import simulate_vision
    simulate_vision()             # synthetic camera image: no robot, no webcam
    simulate_vision(live=True)    # the webcam and the real arena

The steps are those of main.py. The 4 corner markers give the homography from
pixels to mm, and the map of the obstacles is built with the robot and the goal
off the arena. Then the robot pose and the goal are read, and the visibility
graph and the A* path are drawn on the camera image as in the live window.
"""

import matplotlib.pyplot as plt
import numpy as np

from ..global_navigation import global_path_find
from . import synthetic
from .camera import StaticSource
from .draw import draw
from .graph import grow_obstacles, visibility_graph
from .vision import Vision

# Synthetic scene, map frame (mm, mm, rad)
OBSTACLES = [np.array([[200, 200], [380, 200], [400, 380], [220, 360]], float),
             np.array([[500, 450], [650, 410], [690, 590], [540, 620]], float),
             np.array([[600, 120], [700, 90], [730, 270]], float)]
TRUE_POSE = (100.0, 95.0, 0.9)
GOAL = (780.0, 740.0)


def _fmt(p):
    return " ".join(f"({x:.0f}, {y:.0f})" for x, y in p)


def simulate_vision(live=False, figsize=(12, 7)):
    """Run the vision as main.py does, print the checks and draw the result.

    Returns (world_map, pose, goal, path)."""
    if live:
        vision = Vision()
        input("Robot and goal OFF the arena, obstacles in place: Enter")
    else:
        # Light falling off by 30 % to the right and a soft shadow: the map must ignore them (2.6)
        empty = synthetic.render(obstacles=OBSTACLES, light_gradient=0.3, shadow=(1050, 300, 180))
        vision = Vision(StaticSource(empty))
    try:
        vision.setup()
        world_map = vision.build_map()
        print(f"markers seen: {sorted(vision.detections)}")
        print("camera centre from the homography: (%.0f, %.0f, %.0f) mm" % tuple(vision.arena.camera_centre))
        print(f"{len(world_map.obstacles)} obstacles found" + ("" if live else f" ({len(OBSTACLES)} in the image)"))
        for i, p in enumerate(world_map.obstacles):
            print(f"  obstacle {i}: {_fmt(p)}")

        if live:
            input("Robot and goal ON the arena, camera not moved: Enter")
        else:
            vision.source.set(synthetic.render(robot=TRUE_POSE, goal=GOAL, obstacles=OBSTACLES))
        pose = vision.get_robot_pose()
        goal = vision.get_goal()
        if pose is None:
            print(f"robot pose: None ({vision.status['reason']})")
        else:
            print(f"robot pose: ({pose[0]:.1f} mm, {pose[1]:.1f} mm, {np.degrees(pose[2]):.1f} deg)")
            if not live:
                err = np.hypot(pose[0] - TRUE_POSE[0], pose[1] - TRUE_POSE[1])
                print(f"  error against the true pose: {err:.2f} mm, "
                      f"{abs(np.degrees(pose[2] - TRUE_POSE[2])):.2f} deg")
        print("goal:", None if goal is None else f"({goal[0]:.1f} mm, {goal[1]:.1f} mm)")

        grown = grow_obstacles(world_map)
        path = None
        if pose is not None and goal is not None:
            segments, S, G = visibility_graph(world_map, pose[:2], goal, grown=grown)
            path, _, _ = global_path_find(segments, S, G, "A*")
            print(f"visibility graph: {len(segments)} edges")
            print("A* path:", "none" if path is None else _fmt(path))

        img = draw(vision.frame, vision, pose=pose, world_map=world_map, grown=grown, path=path)
        plt.figure(figsize=figsize)
        plt.imshow(img[:, :, ::-1])
        plt.axis("off")
        plt.show()
        return world_map, pose, goal, path
    finally:
        vision.close()
