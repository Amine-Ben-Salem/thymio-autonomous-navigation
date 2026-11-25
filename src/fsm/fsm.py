"""FSM coordinator for the project's existing vision/global/local navigation APIs.

All positions are millimetres; angles are radians; wheel commands are Thymio units.
Call step() with the *filtered* pose from PoseTracker, not the raw camera pose.

Physical obstacles (not on the map) seen by the proximity sensors while the local navigation goes around
them are added to the map when the avoidance ends, before the path is replanned. Without this, the new
path is computed on the map of the start, which does not know them: if an obstacle closes the passage
of the path, the replanned path goes through it again, and the robot goes back and forth behind it
(simulation: 17 replans in 5 min). With it, the replanned path takes another passage. The obstacle is
known only where the sensors saw it (~10 cm range): the polygon is the convex hull of the points seen.

The points of every avoidance are kept, and the obstacles are rebuilt from all of them: when the robot
meets an obstacle again, the new points complete it instead of adding a second, overlapping polygon (seen
on the robot with a bottle). Only reliable points are kept: strong readings (the obstacle is close, where
the reading/distance curve is steep and the ~24 deg beam gives a small side error) and a reliable pose
(small uncertainty of the filter, robot not turning fast).
"""
import json
from dataclasses import dataclass
from enum import Enum, auto
from math import dist, pi
from typing import Callable, Optional

import cv2
import numpy as np

from ..vision import Map, visibility_graph, grow_obstacles
from ..vision.geometry import signed_area
from ..vision.graph import grow_polygon
from ..global_navigation import GlobalNavigator, global_path_find
from ..local_navigation import LocalNavigator
from ..local_navigation import config as local_config
from ..local_navigation.sensors import SENSOR_POSES, prox_to_distance
from ..local_navigation.simulation import World
from ..motion_control import MotionController

# The obstacles of the map are flat (black paper): the proximity sensors do not see them, so the local
# navigation would drive over them while it goes around a physical obstacle. While it avoids, the FSM adds
# the readings the sensors WOULD give if the map obstacles were walls (ray casting from the filtered pose,
# same sensor model as the local-navigation simulator), grown by this margin for the pose error.
# The edges of the arena are given the same way (virtual walls just outside the arena): otherwise the
# robot goes around an obstacle that touches the edge by driving off the paper.
MAP_SENSOR_MARGIN_MM = 15.0
ARENA_WALL_MM = 100.0          # thickness of the virtual walls along the arena edges

# Obstacles detected while avoiding: points closer than this belong to the same obstacle, and each point
# is padded by a small square (a wall seen from one side gives points on a line: no area otherwise).
DETECTED_CLUSTER_MM = 100.0
DETECTED_PAD_MM = 5.0          # gives an area to a wall seen from one side (was 10: see DETECTED_MARGIN_MM)
DETECTED_GRID_MM = 5.0         # points are merged on this grid (the same wall is seen at every step)

# Which points are kept. 1200 ~ 100 mm with the sensor model: it drops the weakest readings (1000-1200,
# 100-120 mm), where the reading/distance curve is flattest (a small change of reading is centimetres) and
# the ~24 deg beam moves a point sideways the most (up to ~2.5 cm). Not higher: the wall following keeps
# ~1800 (wall_setpoint), and in simulation a small box (110 mm) placed on a waypoint was then only partly
# known and brushed (clearance with 0 / 1200 / 1500 / 1800: 21 / 14 / -1 / -4 mm). To tune on the robot
# with notebooks/replay_fsm.py --min-reading.
POINT_MIN_READING = 1200.0
POINT_MAX_STD_MM = 10.0        # filter uncertainty (x, y) above which the pose is not trusted
POINT_MAX_TURN_RATE = 0.8      # rad/s: faster, a small heading error moves the points (pivot: ~0.45)

# Detected obstacles are grown by half the robot width + this margin (55 + 10 = 65 mm), less than the map
# obstacles (55 + 25 = 80 mm): the 25 mm cover the camera error and the drift while the camera is hidden,
# but a physical obstacle is seen live by the proximity sensors, and the local navigation corrects if the
# robot gets too close. On the robot (bottle, 23 Nov) the 80 mm closed a passage on the side of the bottle.
# The detected polygon is already larger than the obstacle: the points fall short of its surface along the
# ~24 deg beam (a 74 mm bottle came out ~100 x 120 mm in simulation), plus DETECTED_PAD_MM. Bottle 130 / 143 mm
# from the arena edge, robot 110 mm wide, in simulation (bottle run of 23 Nov):
#   margin 25, pad 10 (before): the long way round, 61 s, both cases
#   margin 15, pad 10: long way, both;  margin 10, pad 5: long way / below in 34 s, 14 mm from the bottle
#   margin  5, pad 2: below in 34 s, 13 / 10 mm from the bottle
DETECTED_MARGIN_MM = 10.0

# A waypoint is "blocked" (the local navigation may give it up) only if it is this close to the obstacle
# being avoided: the robot cannot put its wheel axle on it. Before, the local navigation alone decided,
# from "came within 25 cm of the waypoint and moving away again": on the robot it fired while the robot was
# backing around a bottle with the waypoint 20 cm behind it, ended the avoidance and made the robot go the
# long way round.
BLOCKED_TARGET_MM = 80.0

# A filter reset ("reset": the camera disagreed with the odometry 3 times in a row) is treated as a kidnapping
# (avoidance cancelled, path replanned) only if the filtered pose jumps by more than this. On the robot (24 Nov)
# a bottle touched while avoiding turned the robot by ~15 deg: the filter reset on the camera (right), and the
# FSM, which replanned on every reset, cancelled the avoidance twice: the robot turned back into the bottle and
# then made a half-turn. A robot picked up and put down elsewhere is also caught by the ground sensors.
RESET_REPLAN_MM = 100.0
RESET_REPLAN_DEG = 45.0


def grow_detected(polys, margin=DETECTED_MARGIN_MM):
    from ..vision import config
    return [grow_polygon(p, config.ROBOT_RADIUS_MM + margin) for p in polys]


def segment_free(a, b, grown):
    """The segment a -> b does not enter any grown obstacle; from an `a` closer than the clearance to an
    obstacle (right after an avoidance), it may cross that one's grown border if it leaves it outwards."""
    from ..vision.graph import _halfplanes, leaves_outwards, segment_enters, strictly_inside
    for g in grown:
        planes = _halfplanes(g)
        if strictly_inside(a, g):
            if not leaves_outwards(a, b, planes):
                return False
        elif segment_enters(a, b, g, planes):
            return False
    return True


def sensed_points(proximity, pose, min_reading=0.0):
    """(N, 2) world points (mm) of the surfaces seen by the proximity sensors (readings > 0, and at least
    min_reading), from the sensor poses and the reading/distance model of the local navigation."""
    v = np.asarray(proximity, dtype=float)[:len(SENSOR_POSES)]
    d = prox_to_distance(v)
    ok = np.isfinite(d) & (v >= min_reading)
    if pose is None or not ok.any():
        return np.empty((0, 2))
    x, y, th = map(float, pose[:3])
    sx, sy, sa = SENSOR_POSES[ok].T
    c, s = np.cos(th), np.sin(th)
    return np.c_[x + c * sx - s * sy + d[ok] * np.cos(th + sa),
                 y + s * sx + c * sy + d[ok] * np.sin(th + sa)]


def obstacles_from_points(points, cluster_mm=DETECTED_CLUSTER_MM, pad_mm=None, grid_mm=DETECTED_GRID_MM):
    """Convex counter-clockwise polygons around the groups of points (single-link: two points closer than
    cluster_mm are in the same group)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return []
    pts = np.unique(np.round(pts / grid_mm) * grid_mm, axis=0)
    near = np.linalg.norm(pts[:, None] - pts[None], axis=2) < cluster_mm
    group = -np.ones(len(pts), dtype=int)
    for i in range(len(pts)):
        if group[i] >= 0:
            continue
        group[i], stack = i, [i]
        while stack:
            j = stack.pop()
            for k in np.flatnonzero(near[j] & (group < 0)):
                group[k] = i
                stack.append(k)
    pad_mm = DETECTED_PAD_MM if pad_mm is None else pad_mm
    pad = pad_mm * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    polys = []
    for g in np.unique(group):
        corners = (pts[group == g][:, None] + pad[None]).reshape(-1, 2)
        hull = cv2.convexHull(corners.astype(np.float32)).reshape(-1, 2).astype(float)
        polys.append(hull if signed_area(hull) > 0 else hull[::-1])
    return polys


# Extra columns of the PoseTracker log in main.py: the inputs of the FSM besides the filtered pose, so that
# a run can be replayed offline (notebooks/replay_fsm.py).
SENSOR_FIELDS = [f"prox_{i}" for i in range(7)] + ["ground_0", "ground_1", "fsm_dt"]


def save_map(path, world_map, goal):
    """The map and the goal of a run, next to its log, to replay the FSM (notebooks/replay_fsm.py)."""
    data = {"width_mm": float(world_map.width_mm), "height_mm": float(world_map.height_mm),
            "obstacles": [np.asarray(p, dtype=float).tolist() for p in world_map.obstacles],
            "goal": [float(goal[0]), float(goal[1])]}
    with open(path, "w") as fp:
        json.dump(data, fp, indent=1)


def load_map(path):
    """(Map, goal) saved by save_map."""
    with open(path) as fp:
        data = json.load(fp)
    return (Map(data["width_mm"], data["height_mm"], [np.array(p, dtype=float) for p in data["obstacles"]]),
            tuple(data["goal"]))


def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def arena_walls(width, height, inset=0.0, thickness=ARENA_WALL_MM):
    """4 rectangles along the outside of the arena, their inner face `inset` mm inside its edge."""
    w, h, t, i = float(width), float(height), float(thickness), float(inset)
    return [_rect(-t, -t, w + t, i), _rect(-t, h - i, w + t, h + t),
            _rect(-t, -t, i, h + t), _rect(w - i, -t, w + t, h + t)]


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
                 planner="A*", local_nav=None, map_sensors=True, map_sensor_margin=MAP_SENSOR_MARGIN_MM,
                 arena_edges=True, remember_obstacles=True, point_min_reading=POINT_MIN_READING,
                 point_max_std=POINT_MAX_STD_MM, point_max_turn_rate=POINT_MAX_TURN_RATE,
                 detected_margin=DETECTED_MARGIN_MM, blocked_target_mm=BLOCKED_TARGET_MM, resume_path=True):
        """motion_controller(pose, target) -> (left_speed, right_speed).

        The external control module must be adapted to this callable signature.
        world_map is the result of vision.build_map(); goal=(x,y) in mm.
        map_sensors: give the map obstacles to the local navigation as virtual proximity readings
        while it avoids (see MAP_SENSOR_MARGIN_MM); with arena_edges, the edges of the arena too.
        remember_obstacles: add the obstacles seen while avoiding to the map before replanning, from the
        points kept by point_min_reading, point_max_std and point_max_turn_rate (see POINT_MIN_READING),
        grown by half the robot width + detected_margin.
        blocked_target_mm: see BLOCKED_TARGET_MM. resume_path: after an avoidance, follow the old path again
        when it is still free (from its farthest reachable waypoint) instead of replanning.
        """
        self.base_map = world_map          # the map built by the vision (black obstacles only)
        self.world_map = world_map         # base map + detected obstacles: used for planning
        self.detected_obstacles = []       # polygons of the physical obstacles seen while avoiding
        self.detected_points = np.empty((0, 2))  # all the points kept so far: the polygons are built from them
        self.remember_obstacles = remember_obstacles and hasattr(world_map, "width_mm")
        self.point_min_reading = point_min_reading
        self.point_max_std = point_max_std
        self.point_max_turn_rate = point_max_turn_rate
        self.detected_margin = detected_margin
        self.blocked_target_mm = blocked_target_mm
        self.resume_path = resume_path
        self._seen_points = []             # sensor points of the current avoidance
        self._last_pose = None             # pose of the previous step, for the turn rate
        self._prev_pose = None             # pose of the previous step, for the jump at a filter reset
        self.goal = tuple(goal) if goal is not None else None
        self.motion_controller = (motion_controller if motion_controller is not None else MotionController())
        self.waypoint_tolerance = waypoint_tolerance
        self.goal_tolerance = goal_tolerance
        self.planner = planner
        self.local_nav = local_nav if local_nav is not None else LocalNavigator()
        self.grown_obstacles = grow_obstacles(world_map)
        obstacles = getattr(world_map, "obstacles", [])
        virtual = [grow_polygon(p, map_sensor_margin) for p in obstacles] if map_sensors else []
        if map_sensors and arena_edges and hasattr(world_map, "width_mm"):
            virtual += arena_walls(world_map.width_mm, world_map.height_mm, inset=map_sensor_margin)
        self.map_world = World(virtual) if virtual else None
        self.last_virtual_prox = None      # virtual readings of the last step (None when not used)
        if self.map_world is not None and hasattr(self.local_nav, "side_is_free"):
            self.local_nav.side_is_free = self._half_circle_free   # local navigation picks a side with room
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

    def _half_circle_free(self, center, side, radius, heading):
        """Room for the local navigation's half circle around a cylinder: on this side ("left": cylinder kept on
        the robot's left, the robot passes on its right), the robot body stays clear of the map obstacles and of
        the arena edges (the virtual walls of map_world, grown by MAP_SENSOR_MARGIN_MM). Checked every 15 deg."""
        cx, cy = center
        r = radius + 5.0                      # the robot reaches the circle from slightly outside it
        for k in range(13):
            if side == "left":                # counter-clockwise, from the robot's side of the cylinder
                a = heading + pi + k * pi / 12
                pose = (cx + r * np.cos(a), cy + r * np.sin(a), a + pi / 2)
            else:                             # clockwise
                a = heading + pi - k * pi / 12
                pose = (cx + r * np.cos(a), cy + r * np.sin(a), a - pi / 2)
            if self.map_world.clearance(pose) < 0:
                return False
        return True

    def _set_detected(self, detected):
        """Planning map = map of the vision + the detected obstacles."""
        self.detected_obstacles = list(detected)
        base = self.base_map
        self.world_map = Map(base.width_mm, base.height_mm, list(base.obstacles) + self.detected_obstacles)
        # map obstacles grown by 80 mm, detected ones by 70 mm (DETECTED_MARGIN_MM)
        self.grown_obstacles = grow_obstacles(base) + grow_detected(self.detected_obstacles,
                                                                    self.detected_margin)

    def _target_blocked_possible(self, target):
        """May the local navigation give up this waypoint? Only if the obstacle seen (this avoidance and the
        known ones) is within BLOCKED_TARGET_MM of it, or after a lap of the obstacle."""
        if abs(getattr(self.local_nav, "turned", 0.0)) > pi:
            return True
        pts = [self.detected_points] + self._seen_points
        pts = np.vstack([p for p in pts if len(p)]) if any(len(p) for p in pts) else np.empty((0, 2))
        if len(pts) == 0:
            return False
        return bool(np.min(np.hypot(pts[:, 0] - target[0], pts[:, 1] - target[1])) < self.blocked_target_mm)

    def _resume_path(self, pose):
        """After an avoidance: the old path from its farthest waypoint that the robot can reach in a straight
        line, if the rest of it is still free (with the obstacle just added). None if there is no such waypoint:
        then the path is replanned."""
        old = getattr(self.global_nav, "path", None)
        if old is None:
            return None
        path = [tuple(map(float, p)) for p in old]
        rest = path[max(getattr(self.global_nav, "index", 1), 1):]
        if not rest:
            return None
        grown = self.grown_obstacles
        free_after = [True] * len(rest)              # free_after[k]: rest[k] -> ... -> goal is free
        for k in range(len(rest) - 2, -1, -1):
            free_after[k] = free_after[k + 1] and segment_free(rest[k], rest[k + 1], grown)
        start = (float(pose[0]), float(pose[1]))
        for k in range(len(rest) - 1, -1, -1):        # farthest first: no going back to a passed waypoint
            if free_after[k] and segment_free(start, rest[k], grown):
                return [start] + rest[k:]
        return None

    def _lifted(self, ground):
        """Neither ground sensor sees the floor (same threshold as the kidnapping detection)."""
        if ground is None:
            return False
        threshold = local_config.GROUND_THRESHOLD
        return bool(np.all(np.asarray(ground, dtype=float) < threshold))

    @staticmethod
    def _pose_jumped(before, after):
        """The filtered pose jumped (filter reset after a kidnapping), rather than being corrected a little."""
        if before is None:
            return True
        turn = abs((after[2] - before[2] + pi) % (2 * pi) - pi)
        return dist(before[:2], after[:2]) > RESET_REPLAN_MM or turn > np.radians(RESET_REPLAN_DEG)

    def add_known_points(self, points):
        """Points of obstacles detected before (e.g. in the previous trials of main.py): their obstacles are
        on the map from the start."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if self.remember_obstacles and len(points):
            self.detected_points = np.vstack([self.detected_points, points])
            self._set_detected(obstacles_from_points(self.detected_points))

    def _remember_seen_obstacles(self):
        """Add the points of the avoidance that just ended to those already kept, and rebuild the detected
        obstacles from all of them: points of an obstacle already known complete it (one polygon), points
        elsewhere make a new one. Returns True if the map changed."""
        new = np.vstack(self._seen_points) if self._seen_points else np.empty((0, 2))
        self._seen_points = []
        if len(new) == 0:
            return False
        self.detected_points = np.vstack([self.detected_points, new])
        self._set_detected(obstacles_from_points(self.detected_points))
        return True

    def _pose_reliable(self, pose, pose_std, dt):
        """The pose can place sensor points: small filter uncertainty and not turning fast."""
        if pose_std is not None and max(pose_std[0], pose_std[1]) > self.point_max_std:
            return False
        last, self._last_pose = self._last_pose, tuple(pose[:3])
        if last is None or not dt or dt <= 0:
            return True
        turn = abs((pose[2] - last[2] + pi) % (2 * pi) - pi)
        return turn / dt <= self.point_max_turn_rate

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
        
    def step(self, pose, proximity, dt, localization_event=None, ground=None, pose_std=None):
        """Update FSM using filtered pose and proximity sensors.

        ground: prox.ground.delta (2 values) for the kidnapping detection of the local navigation.
        pose_std: standard deviations of the filtered pose (PoseTracker.std), to keep only the sensor points
        placed with a reliable pose (None: not checked).
        """

        if self.state in (State.ERROR, State.GOAL):
            return Command(state=self.state, reason=self.reason)

        if self.goal is None:
            self.state, self.reason = State.ERROR, "Goal unknown"
            return Command(state=self.state, reason=self.reason)

        if pose is None:
            return Command(state=self.state, reason="Waiting for filtered pose")
        prev_pose, self._prev_pose = self._prev_pose, tuple(pose[:3])

        # Robot in the air (held, or being put down): what the IR sensors see is not an obstacle on the floor
        # (hands, the robot's own table). On 24 Nov such readings started an avoidance and put two obstacles
        # that did not exist on the map. The kidnapping detection still gets the ground sensors.
        if self._lifted(ground):
            proximity = [0] * len(proximity)

        # Get current target
        target = self.global_nav.get_target(pose[:2]) if self.global_nav is not None else self.goal
        if target is None:
            target = self.goal

        final_target = dist(target, self.goal) < 1e-6

        # Update local navigation
        local = self.local_nav.step(
            self._proximity_with_map(proximity, pose), pose, target, dt,
            can_skip=not final_target and self._target_blocked_possible(target),
            ground=ground, real_prox=proximity,      # the cylinder is located with the real readings only
        )

        # While avoiding, remember where the (real) sensors see the obstacle: strong readings, reliable pose
        if self.remember_obstacles:
            reliable = self._pose_reliable(pose, pose_std, dt)
            if getattr(local, "active", False) and reliable:
                self._seen_points.append(sensed_points(proximity, pose, self.point_min_reading))

        # Kidnapping detected
        if getattr(local, "kidnapping_detected", False):
            self.state = State.KIDNAPPING
            self._seen_points, self._last_pose = [], None   # the pose jumps: these points no longer fit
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

        # Localization reset: a kidnapping only if the pose really jumped (RESET_REPLAN_MM); a small correction
        # (robot turned by an obstacle it touched) must not cancel the avoidance
        if localization_event == "reset" and self._pose_jumped(prev_pose, pose):
            self.local_nav.reset()
            self._seen_points, self._last_pose = [], None

            if not self._plan(pose):
                return Command(state=self.state, reason=self.reason)

            return Command(state=State.GLOBAL, reason="Localization reset: path replanned")

        # Initial path
        if self.state == State.INIT:
            if not self._plan(pose):
                return Command(state=self.state, reason=self.reason)

            return Command(state=State.GLOBAL, reason="Initial path computed")

        # Local avoidance completed: add the obstacle seen to the map, then replan around it
        if local.finished:
            before = self.detected_points
            # The obstacles are the project's cylinder, of known radius: add the whole circle around the centre
            # estimated by the local navigation (the sensors only saw part of it)
            center = getattr(local, "center", None)
            if self.remember_obstacles and center is not None:
                a = np.linspace(0, 2 * pi, 24, endpoint=False)
                r = local_config.OBSTACLE_RADIUS
                self._seen_points.append(np.c_[center[0] + r * np.cos(a), center[1] + r * np.sin(a)])
            added = self._remember_seen_obstacles() if self.remember_obstacles else False
            # Normal end (the way to the target is free): follow the old path again if it still is. Replanning
            # the whole path could pick a long detour for an obstacle already passed.
            if self.resume_path and not getattr(local, "target_blocked", False):
                resumed = self._resume_path(pose)
                if resumed is not None:
                    self.global_nav = GlobalNavigator(resumed, tolerance=self.waypoint_tolerance)
                    self.state = State.GLOBAL
                    note = "obstacle added to the map, " if added else ""
                    return Command(state=State.GLOBAL, reason=f"Local navigation finished: {note}path resumed")
            if added and not self._plan(pose):
                # The obstacle seen closes every way to the goal (or covers it): forget these points
                self.detected_points = before
                self._set_detected(obstacles_from_points(before))
                added = False
            if not added and not self._plan(pose):
                return Command(state=self.state, reason=self.reason)

            reason = ("Local navigation finished: obstacle added to the map, path replanned" if added
                      else "Local navigation finished: path replanned")
            return Command(state=State.GLOBAL, reason=reason)

        # Local navigation overrides motion control
        if local.active:
            self.state = State.LOCAL
            return Command(local.left, local.right, self.state, tuple(target), local.reason)

        # Global waypoint tracking
        self.state = State.GLOBAL
        left, right = self.motion_controller.compute(pose, target)

        return Command(left, right, self.state, tuple(target))
