"""Local navigation: avoid obstacles that are not on the global map, using the proximity sensors.

Algorithm (Bug-style wall following):
1. DETECT: an obstacle is "in the way" when a front sensor exceeds its threshold
   (config.enter_thresholds; the outer sensors need a closer obstacle).
2. CHOOSE A SIDE to go around it: keep the obstacle on the side where the sensors see more of it
   (turn away from its bulk), tie-broken by the side of the target (turn towards the target). If we
   re-hit an obstacle right after leaving one, we keep the previous side (no left/right ping-pong).
3. FOLLOW ITS WALL: proportional control of the wall-side sensors around a setpoint, pivot in place
   when something is in front, back off when touching, curve around corners when the wall is lost.
4. LEAVE when, with a pose and a target, the target is no longer on the obstacle side of the robot
   (it is ahead or on the free side) and the way ahead is clear: heading for the target then moves
   away from the obstacle. Without a pose/target (robot tested alone), leave once nothing has been
   seen for `clear_time`.
5. HAND BACK: on the step where avoidance ends, the command has `finished=True`; the caller (main FSM)
   should then replan from the current pose (see README.md).
6. KIDNAPPING: given the ground sensors (`ground`), when neither of them sees the floor for
   `lifted_time`, the robot was picked up: the avoidance is forgotten and every command has
   `kidnapping_detected=True` until the robot has been back on the floor for `on_floor_time`. That step
   has `kidnapping_finished=True`: the caller relocalises and replans.

Everything is written for "obstacle on the left" and mirrored for the right (sensors and wheels
swapped, bearing negated), so both sides behave identically.

The class does no I/O: give it prox.horizontal (+ optionally pose and target) every loop, apply the
returned wheel speeds when `active` is True. Conventions (docs/conventions.md): map frame, mm, rad,
theta counter-clockwise from +x; wheel speeds in Thymio units.
"""
import math
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .config import LocalNavConfig
from .sensors import as_prox_array, mirror

IDLE = "idle"
AVOIDING = "avoiding"
KIDNAPPED = "kidnapped"

LEFT = "left"     # obstacle kept on the robot's left: the robot goes around it clockwise
RIGHT = "right"   # obstacle kept on the robot's right: counter-clockwise


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def bearing_to(pose, target):
    """Angle of the target seen from the robot, in (-pi, pi], positive = target on the left."""
    x, y, theta = pose
    return wrap_angle(math.atan2(target[1] - y, target[0] - x) - theta)


@dataclass
class LocalCommand:
    """Result of one LocalNavigator.step().

    active:   True -> local navigation drives: send (left, right) to the motors.
              False -> the caller (global navigation / motion control) drives.
    finished: True only on the step where an avoidance ends: replan / resume the global path now.
    target_blocked: with finished, the target given to step() is under/against the obstacle and
              cannot be reached: skip to the next waypoint (do not replan to the same point).
    kidnapping_detected: True while the robot is off the floor (picked up), and until it has been
              back on the floor for config.on_floor_time: stop the motors, do not plan.
    kidnapping_finished: True only on the step where the kidnapping ends (robot back on the floor
              and still): relocalise and replan now. Both need `ground` in step().
    reason:   why the avoidance or the kidnapping started/ended ("obstacle", "target on free side",
              "clear", "target blocked", "too long", "kidnapping: ..."), for logs.
    """
    active: bool
    left: float = 0.0
    right: float = 0.0
    state: str = IDLE
    side: Optional[str] = None
    finished: bool = False
    target_blocked: bool = False
    kidnapping_detected: bool = False
    kidnapping_finished: bool = False
    reason: str = ""


class LocalNavigator:
    def __init__(self, config: Optional[LocalNavConfig] = None):
        self.cfg = config or LocalNavConfig()
        self.reset()

    def reset(self):
        """Forget everything (e.g. after a kidnapping or a new goal)."""
        self._reset_avoidance()
        self.kidnapped = False
        self._no_floor_time = 0.0
        self._floor_time = 0.0

    def _reset_avoidance(self):
        self.state = IDLE
        self.side: Optional[str] = None
        self.avoid_dist = 0.0
        self.avoid_time = 0.0
        self.clear_time = 0.0
        self.turned = 0.0
        self.min_target_dist = math.inf
        self._last_pose = None
        self._last_t = None
        self._last_exit_side = None
        self._last_exit_pose = None
        self._time_since_exit = math.inf

    # ------------------------------------------------------------------ queries
    def obstacle_in_way(self, prox: Sequence[float]) -> bool:
        """True when a front sensor exceeds its detection threshold."""
        p = as_prox_array(prox)
        return bool(np.any(p[:5] > np.asarray(self.cfg.enter_thresholds)))

    @property
    def active(self) -> bool:
        return self.state == AVOIDING

    # ------------------------------------------------------------------ main entry
    def step(self, prox: Sequence[float], pose: Optional[Sequence[float]] = None,
             target: Optional[Sequence[float]] = None, dt: Optional[float] = None,
             can_skip: bool = True, ground: Optional[Sequence[float]] = None) -> LocalCommand:
        """One control step.

        prox:     node.v.prox.horizontal (7 values).
        pose:     (x, y, theta) estimated pose (filtering), or None.
        target:   (x, y) point the robot is heading for (current waypoint or goal), or None.
        dt:       seconds since the previous call; measured with time.monotonic() if None.
        can_skip: False when target is the final goal: never report it blocked, keep going around.
        ground:   node.v.prox.ground.delta (2 values) for the kidnapping detection, or None (no detection).
        """
        cfg = self.cfg
        p = as_prox_array(prox)
        dt = self._dt(dt)
        moved, turned = self._moved(pose)
        has_nav = pose is not None and target is not None

        if ground is not None:
            kidnapping = self._check_ground(ground, dt)
            if kidnapping is not None:
                return kidnapping

        if self.state == IDLE:
            self._time_since_exit += dt
            if not self.obstacle_in_way(p):
                return LocalCommand(active=False, state=IDLE)
            self._start(p, pose, target)
            reason = "obstacle"
        else:
            reason = ""
            self.avoid_time += dt
            self.avoid_dist += moved
            self.turned += turned

        # Canonical frame: obstacle on the left.
        q = p if self.side == LEFT else mirror(p)
        front_all = max(q[1], q[2], q[3])
        self.clear_time = self.clear_time + dt if max(q[:5]) < cfg.exit_threshold else 0.0

        # --- leaving conditions
        if self.state == AVOIDING and not reason:
            end = None
            blocked = False
            if has_nav:
                dist = math.dist(pose[:2], target[:2])
                self.min_target_dist = min(self.min_target_dist, dist)
                beta = bearing_to(pose, target)
                beta_c = beta if self.side == LEFT else -beta   # > 0: target on the obstacle side
                if (self.avoid_dist >= cfg.min_avoid_dist and beta_c < cfg.leave_bearing
                        and front_all < cfg.exit_threshold):
                    end = "target on free side"
                elif can_skip and (self.min_target_dist < cfg.target_blocked_radius and
                                   dist > self.min_target_dist + cfg.target_passed_margin):
                    end, blocked = "target blocked (passed it without reaching it)", True
                elif can_skip and abs(self.turned) > cfg.max_lap_angle:
                    end, blocked = "target blocked (went around the obstacle)", True
                elif self.avoid_dist > cfg.max_avoid_dist:
                    end = "too long"
            else:
                if self.avoid_time >= cfg.min_avoid_time and self.clear_time >= cfg.clear_time:
                    end = "clear"
            if end is None and self.avoid_time > cfg.max_avoid_time:
                end = "too long"
            if end is not None:
                self._finish(pose)
                return LocalCommand(active=False, state=IDLE, side=self._last_exit_side,
                                    finished=True, target_blocked=blocked, reason=end)

        left, right = self._follow_wall(q, dt)
        if self.side == RIGHT:
            left, right = right, left
        return LocalCommand(active=True, left=left, right=right, state=AVOIDING,
                            side=self.side, reason=reason)

    # ------------------------------------------------------------------ internals
    def _check_ground(self, ground, dt):
        """Kidnapping detection with the ground sensors. A command while kidnapped, else None."""
        cfg = self.cfg
        g = np.asarray(ground, dtype=float).reshape(-1)[:2]
        if np.all(g < cfg.ground_threshold):       # neither sensor sees the floor
            self._no_floor_time += dt
            self._floor_time = 0.0
        else:
            self._floor_time += dt
            self._no_floor_time = 0.0
        eps = 1e-6                                  # 10 x 0.1 s must count as 1 s
        if not self.kidnapped:
            if self._no_floor_time < cfg.lifted_time - eps:
                return None
            self._reset_avoidance()                 # it will be put down somewhere else
            self.kidnapped = True
            self.state = KIDNAPPED
            return LocalCommand(active=False, state=KIDNAPPED, kidnapping_detected=True,
                                reason="kidnapping: no floor under the robot")
        if self._floor_time >= cfg.on_floor_time - eps:
            self.kidnapped = False
            self.state = IDLE
            return LocalCommand(active=False, state=IDLE, kidnapping_finished=True,
                                reason="kidnapping finished: back on the floor")
        return LocalCommand(active=False, state=KIDNAPPED, kidnapping_detected=True)

    def _start(self, p, pose, target):
        self.state = AVOIDING
        self.avoid_dist = 0.0
        self.avoid_time = 0.0
        self.clear_time = 0.0
        self.turned = 0.0
        self.min_target_dist = math.inf
        self._corner_dist = 0.0
        self.side = self._choose_side(p, pose, target)

    def _finish(self, pose):
        self._last_exit_side = self.side
        self._last_exit_pose = None if pose is None else np.array(pose[:2], dtype=float)
        self._time_since_exit = 0.0
        self.state = IDLE
        self.side = None

    def _choose_side(self, p, pose, target) -> str:
        cfg = self.cfg
        # Re-hit just after leaving: keep the same side.
        if self._last_exit_side is not None:
            if pose is not None and self._last_exit_pose is not None:
                near = np.linalg.norm(np.asarray(pose[:2]) - self._last_exit_pose) < cfg.side_memory_mm
            else:
                near = self._time_since_exit < cfg.side_memory_s
            if near:
                return self._last_exit_side
        # > 0: the obstacle is more on the left -> keep it on the left.
        sensor_score = ((2 * p[0] + p[1]) - (2 * p[4] + p[3])) / (3 * 4500.0)
        # > 0: the target is on the left -> go around by the left, i.e. keep the obstacle on the right.
        bearing_score = 0.0
        if pose is not None and target is not None:
            bearing_score = bearing_to(pose, target) / (math.pi / 2)
        score = cfg.w_sensor_side * sensor_score - cfg.w_bearing_side * bearing_score
        return LEFT if score >= 0 else RIGHT

    def _follow_wall(self, q, dt):
        """Wheel speeds (left, right) keeping an obstacle on the LEFT. q: canonical readings."""
        cfg = self.cfg
        front = max(q[1], q[2])           # in the way, or nose turned into the wall
        wall = max(q[0], q[1])            # wall-side reading
        free_front = q[3]                 # something ahead on the free side (narrow passage)
        lost = False

        if max(front, free_front) > cfg.too_close:
            forward, turn = -cfg.backup_speed, -cfg.pivot_turn / 2
        elif front > cfg.front_block:
            forward, turn = 0.0, -cfg.pivot_turn
        else:
            forward = cfg.follow_speed * (1.0 - 0.7 * front / cfg.front_block)
            turn = -cfg.k_front * front / cfg.front_block
            if wall >= cfg.wall_lost:
                err = (cfg.wall_setpoint - wall) / cfg.wall_setpoint   # > 0: too far from the wall
                # Approach the wall gently, move away from it firmly: no sensor sees the side of the
                # body next to the wheels, so steering in too hard makes it graze corners.
                turn += (cfg.k_wall_in if err > 0 else cfg.k_wall) * err
            elif front < cfg.exit_threshold:
                # Wall lost and nothing ahead: we are at a corner. Go straight until the body has
                # passed it, then curve around it.
                if self._corner_dist < cfg.corner_straight_mm:
                    forward, turn = cfg.follow_speed, 0.0
                else:
                    forward, turn = cfg.lost_speed, cfg.lost_turn
                self._corner_dist += forward * cfg.speed_factor * dt
                lost = True
            # Keep away from something on the free side, gently.
            turn += 0.5 * cfg.k_front * free_front / cfg.front_block
        if not lost:
            self._corner_dist = 0.0
        turn = float(np.clip(turn, -cfg.max_turn, cfg.max_turn))
        # turn > 0 = counter-clockwise (right wheel faster).
        return forward - turn, forward + turn

    def _dt(self, dt):
        now = time.monotonic()
        if dt is None:
            dt = self.cfg.default_dt if self._last_t is None else min(now - self._last_t, 0.5)
        self._last_t = now
        return float(dt)

    def _moved(self, pose):
        """Distance travelled and heading change since the previous step (0, 0 without pose)."""
        if pose is None:
            self._last_pose = None
            return 0.0, 0.0
        p = np.array(pose[:3], dtype=float)
        if self._last_pose is None:
            d, dth = 0.0, 0.0
        else:
            d = float(np.linalg.norm(p[:2] - self._last_pose[:2]))
            dth = wrap_angle(p[2] - self._last_pose[2])
        self._last_pose = p
        return d, dth
