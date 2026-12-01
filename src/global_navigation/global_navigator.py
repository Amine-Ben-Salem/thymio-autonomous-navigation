"""Global path planning and waypoint tracking using the static map."""

import numpy as np

from ..vision import grow_obstacles, visibility_graph
from .pathfinding import global_path_find


class GlobalNavigator:
    def __init__(self, world_map=None, tolerance=10, planner="A*"):
        self.world_map = world_map
        self.tolerance = tolerance
        self.planner = planner

        self.grown_obstacles = (
            grow_obstacles(world_map)
            if world_map is not None
            else None
        )

        self.path = None
        self.index = 1

    def set_path(self, path):
        self.path = path
        self.index = 1

    def plan(self, pose, goal):
        segments, start, goal = visibility_graph(
            self.world_map,
            pose[:2],
            goal,
            grown=self.grown_obstacles
        )

        path, _, _ = global_path_find(
            segments, start, goal, self.planner
        )

        self.set_path(path)

        return path is not None

    def get_target(self, current_pos):
        if self.path is None:
            return None

        while self.index < len(self.path):
            target = self.path[self.index]

            distance = np.linalg.norm(
                np.array(current_pos) - np.array(target)
            )

            if distance > self.tolerance:
                break

            self.index += 1

        if self.index >= len(self.path):
            return None

        return self.path[self.index]