"""FSM coordinator for the project's existing vision/global/local navigation APIs.

All positions are millimetres; angles are radians; wheel commands are Thymio units.
Call step() with the *filtered* pose from PoseTracker, not the raw camera pose.
"""
from dataclasses import dataclass
from enum import Enum, auto
from math import dist
from typing import Callable, Optional

import numpy as np

from ..vision import visibility_graph, grow_obstacles
from ..vision.graph import grow_polygon
from ..global_navigation import GlobalNavigator, global_path_find
from ..local_navigation import LocalNavigator
from ..local_navigation.simulation import World
from ..motion_control import MotionController

# The obstacles of the map are flat (black paper): the proximity sensors do not see them, so the local
# navigation would drive over them while it goes around a physical obstacle. While it avoids, the FSM adds
# the readings the sensors WOULD give if the map obstacles were walls (ray casting from the filtered pose,
# same sensor model as the local-navigation simulator), grown by this margin for the pose error.
MAP_SENSOR_MARGIN_MM = 15.0


class State(Enum):
    INIT = auto()
    GLOBAL = auto()
    LOCAL = auto()
    GOAL = auto()
    ERROR = auto()
    KIDNAPPING = auto() 


@dataclass
class Command:
    left: float = 0.0
    right: float = 0.0
    state: State = State.INIT
    target: Optional[tuple] = None
    reason: str = ""


class RobotFSM:
    def __init__(self, world_map, goal, motion_controller=None,
                 waypoint_tolerance=20.0, goal_tolerance=30.0,
                 planner="A*", local_nav=None, map_sensors=True, map_sensor_margin=MAP_SENSOR_MARGIN_MM):
        """motion_controller(pose, target) -> (left_speed, right_speed).

        The external control module must be adapted to this callable signature.
        world_map is the result of vision.build_map(); goal=(x,y) in mm.
        map_sensors: give the map obstacles to the local navigation as virtual proximity readings
        while it avoids (see MAP_SENSOR_MARGIN_MM).
        """
        self.world_map = world_map
        self.goal = tuple(goal) if goal is not None else None
        self.motion_controller = (motion_controller if motion_controller is not None else MotionController())
        self.waypoint_tolerance = waypoint_tolerance
        self.goal_tolerance = goal_tolerance
        self.planner = planner
        self.local_nav = local_nav if local_nav is not None else LocalNavigator()
        self.grown_obstacles = grow_obstacles(world_map)
        obstacles = getattr(world_map, "obstacles", [])
        self.map_world = (World([grow_polygon(p, map_sensor_margin) for p in obstacles])
                          if map_sensors and len(obstacles) else None)
        self.last_virtual_prox = None      # virtual readings of the last step (None when not used)
        self.global_nav = None
        self.state = State.INIT
        self.reason = ""

    def _proximity_with_map(self, proximity, pose):
        """Real readings, plus the map obstacles seen as walls while the local navigation avoids
        (or is about to start, so that it chooses its side knowing them)."""
        self.last_virtual_prox = None
        if self.map_world is None or pose is None:
            return proximity
        avoiding = getattr(self.local_nav, "active", False)
        in_way = getattr(self.local_nav, "obstacle_in_way", None)
        if not (avoiding or (in_way is not None and in_way(proximity))):
            return proximity
        self.last_virtual_prox = self.map_world.prox(pose[:3])
        return list(np.maximum(np.asarray(proximity, dtype=float), self.last_virtual_prox))

    def _plan(self, pose):
        segments, start, goal = visibility_graph(
            self.world_map, pose[:2], self.goal, grown=self.grown_obstacles
        )
        path, _, _ = global_path_find(segments, start, goal, self.planner)
        if path is None:
            self.global_nav = None
            self.state = State.ERROR
            self.reason = "No global path available"
            return False
        self.global_nav = GlobalNavigator(path, tolerance=self.waypoint_tolerance)
        self.state = State.GLOBAL
        return True
        
    def step(self, pose, proximity, dt, localization_event=None, ground=None):
        """Update FSM using filtered pose and proximity sensors.

        ground: prox.ground.delta (2 values) for the kidnapping detection of the local navigation.
        """

        if self.state in (State.ERROR, State.GOAL):
            return Command(state=self.state, reason=self.reason)

        if self.goal is None:
            self.state, self.reason = State.ERROR, "Goal unknown"
            return Command(state=self.state, reason=self.reason)

        if pose is None:
            return Command(state=self.state, reason="Waiting for filtered pose")

        # Get current target
        target = self.global_nav.get_target(pose[:2]) if self.global_nav is not None else self.goal
        if target is None:
            target = self.goal

        final_target = dist(target, self.goal) < 1e-6

        # Update local navigation
        local = self.local_nav.step(
            self._proximity_with_map(proximity, pose), pose, target, dt, can_skip=not final_target,
            ground=ground,
        )

        # Kidnapping detected
        if getattr(local, "kidnapping_detected", False):
            self.state = State.KIDNAPPING
            return Command(state=self.state, reason="Kidnapping detected")

        # Kidnapping in progress
        if self.state == State.KIDNAPPING:
            if getattr(local, "kidnapping_finished", False):
                self.local_nav.reset()

                if not self._plan(pose):
                    return Command(state=self.state, reason=self.reason)

                return Command(state=State.GLOBAL, reason="Kidnapping finished: path replanned")

            return Command(state=self.state, reason="Kidnapping in progress")

        # Goal reached
        if dist(pose[:2], self.goal) <= self.goal_tolerance:
            self.local_nav.reset()
            self.state = State.GOAL
            return Command(state=self.state, reason="Goal reached")

        # Localization reset
        if localization_event == "reset":
            self.local_nav.reset()

            if not self._plan(pose):
                return Command(state=self.state, reason=self.reason)

            return Command(state=State.GLOBAL, reason="Localization reset: path replanned")

        # Initial path
        if self.state == State.INIT:
            if not self._plan(pose):
                return Command(state=self.state, reason=self.reason)

            return Command(state=State.GLOBAL, reason="Initial path computed")

        # Local avoidance completed
        if local.finished:
            if not self._plan(pose):
                return Command(state=self.state, reason=self.reason)

            return Command(state=State.GLOBAL, reason="Local navigation finished: path replanned")

        # Local navigation overrides motion control
        if local.active:
            self.state = State.LOCAL
            return Command(local.left, local.right, self.state, tuple(target), local.reason)

        # Global waypoint tracking
        self.state = State.GLOBAL
        left, right = self.motion_controller.compute(pose, target)

        return Command(left, right, self.state, tuple(target))
