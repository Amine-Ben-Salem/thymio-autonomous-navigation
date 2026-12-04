"""Local navigation: go around our object (a cylinder of known size) with turns on the spot and straight lines,
and come back onto the path.

Inspired by the course's solution of session 4: a state variable, a condition to change state, one
behaviour per state.

    IDLE --(a front sensor sees the object)--> TURN <--------------------+
                                                 |  facing the point      | point reached, more points
                                                 v                        |
                                              FORWARD --------------------+
                                                 | last point reached
                                                 v
    IDLE <--(heading along the path: finished)-- ALIGN
    any state --(no floor under the robot)--> KIDNAPPED --(1 s back on the floor)--> IDLE

When the object is seen, plan() computes once the three corners of the path (drawing in config.py):
P1 (after the turn by ALPHA and x mm), P2 (driving along the object until y = config.Y mm past its centre),
Q (back on the line, the first diagonal mirrored). Then the robot does: turn to P1, go to P1, turn to P2, go to P2, turn to Q,
go to Q, turn along the path. Head-on, these are exactly: turn ALPHA, forward X, turn back, forward to Y past
the centre (2Y when Y_FACTOR = 1), turn ALPHA, forward X, turn back.

Not head-on: the same shape, with the sidestep measured from where the object really is (plan()).
No room on either side (map check in the virtual world built by set_map()): the robot only turns until the
object is on its side, and gives up (finished): the FSM plans a new path.

self.xxx is the memory of the navigator between two steps (like the global variables of the course's code).
Units: mm, rad, s; theta counter-clockwise from +x; wheel speeds in Thymio units.
"""
import math
import numpy as np
from dataclasses import dataclass
from typing import Optional

from . import config
from .sensors import SENSOR_POSES, prox_to_distance, reading, build_virtual_world

IDLE, TURN, FORWARD, ALIGN, KIDNAPPED = "idle", "turn", "forward", "align", "kidnapped"
LEFT, RIGHT = "left", "right"   # side of the robot where the object is passed
DETECT_READINGS = [reading(d) for d in config.DETECT_DISTANCES]   # the detection distances as readings


def wrap_angle(a):
    """Angle in (-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def bearing_to(pose, point):
    """Angle of a point seen from the robot, in (-pi, pi], positive = on the left."""
    x, y, theta = pose
    return wrap_angle(math.atan2(point[1] - y, point[0] - x) - theta)


@dataclass
class LocalCommand:
    """What step() returns. The FSM reads:
    active:   True -> drive with (left, right); False -> the FSM's motion control drives.
    finished: True only on the step where the robot is back on its path (or gives up): the FSM replans.
    Not read by the FSM (for the simulator and the logs):
    target_blocked: with finished, the waypoint is against the object (cannot be reached).
    center:   with finished, the estimated centre of the object.
    kidnapping_detected: True while the robot is off the floor (and 1 s after): stop.
    kidnapping_finished: True once, when it has been back on the floor for 1 s: replan.
    """
    active: bool = False
    left: float = 0.0
    right: float = 0.0
    state: str = IDLE
    side: Optional[str] = None
    finished: bool = False
    target_blocked: bool = False
    center: Optional[tuple] = None
    kidnapping_detected: bool = False
    kidnapping_finished: bool = False
    reason: str = ""


class LocalNavigator:
    def __init__(self):
        # Set by set_map() (the virtual world of the map): path_is_free(points) -> bool, True when the robot
        # driving through these points stays clear of the map obstacles and of the arena edges. None: not checked.
        self.path_is_free = None
        self.reset()
    
    def set_map(self, world_map):
        self.map_world = build_virtual_world(world_map)
        self.path_is_free = self.map_world.path_is_free
        self.last_virtual_prox = None


    def navigate(self, proximity, pose, target, goal, dt, ground=None):
        if ground is not None and np.all(
            np.asarray(ground, dtype=float) < config.GROUND_THRESHOLD
        ):
            proximity = [0] * len(proximity)

        self.last_virtual_prox = None
        prox = proximity

        if self.active or self.obstacle_in_way(proximity):
            self.last_virtual_prox = self.map_world.prox(pose[:3])
            prox = list(np.maximum(
                np.asarray(proximity, dtype=float),
                self.last_virtual_prox
            ))

        return self.step(
            prox,
            pose,
            target,
            dt,
            can_skip=math.dist(target, goal) >= 1e-6
                    and abs(self.turned) > math.pi,
            ground=ground,
            real_prox=proximity
        )

    def reset(self):
        """Forget everything (after a kidnapping, a new goal, ...)."""
        self.state = IDLE
        self.side = None
        self.center = None            # estimated centre of the object
        self.samples = []             # centres seen by the sensors (x, y, weight), averaged into center
        self.origin = (0.0, 0.0)      # where the object was seen: the line to come back to starts there
        self.side_sign = -1           # +1: pass on the left, -1: on the right
        self.points = []              # the corners of the path: P1, P2, Q
        self.next = 0                 # which of them the robot is going to
        self.heading = 0.0            # direction of the path, for the last turn
        self.no_room = False          # no side is clear: only turn, then give up
        self.turned = 0.0             # heading change since the object was seen (rad; can_skip in navigate())
        self.last_heading = None
        self.time = 0.0
        self.own_pose = (0.0, 0.0, 0.0)   # dead reckoning, used only when step() gets no pose
        self.last_wheels = (0.0, 0.0)
        self.no_floor_time = 0.0
        self.floor_time = 0.0
        self.kidnapped = False

    @property
    def active(self):
        return self.state in (TURN, FORWARD, ALIGN)

    def obstacle_in_way(self, prox):
        """A front sensor reads more than its detection threshold."""
        return any(prox[i] > DETECT_READINGS[i] for i in range(5))

    # ---------------------------------------------------------------------------------------- main step
    def step(self, prox, pose=None, target=None, dt=None, can_skip=True, ground=None, real_prox=None):
        """One control step (call it at every iteration of the control loop).

        prox:   prox.horizontal (7 values, possibly with the virtual readings of the map added by navigate()).
        real_prox: the real readings alone, when prox has virtual ones: the object is detected and located
                with them; the virtual ones only count in the choice of the side.
        pose:   (x, y, theta) of the filter, or None (robot tested alone: dead reckoning of the commands).
        target: (x, y) waypoint the robot is heading for, or None.
        can_skip: False for the final goal: never report it blocked.
        ground: prox.ground.delta (2 values) for the kidnapping detection, or None.
        """
        dt = dt or config.DEFAULT_DT
        pose = self.update_pose(pose, dt)
        real = prox if real_prox is None else real_prox

        if ground is not None:
            kidnapping = self.check_ground(ground, dt)
            if kidnapping is not None:
                return kidnapping

        reason = ""
        if self.state == IDLE:
            if not self.obstacle_in_way(real):
                return LocalCommand()                    # nothing in front: motion control drives
            self.plan(real, prox, pose, target)
            reason = (f"object seen, passing on the {self.side}" if not self.no_room else
                      "object seen, no room on either side (map obstacle or arena edge)")
        else:
            self.time += dt
            if self.time > config.MAX_TIME:
                return self.finish(target, can_skip, "too long")
            if config.CHECK_OTHER_OBJECTS and self.another_object(real, pose):
                return self.finish(target, can_skip, "another object in front")

        if self.state == TURN:                           # turn on the spot until facing the next point
            if self.next == 0 and not self.no_room and any(real[i] > 0 for i in range(5)):
                self.locate(real, pose)                  # first turn: the sensors sweep across the object,
                self.points = self.corners(self.side_sign)   # a better centre, the path follows
            error = bearing_to(pose, self.points[self.next])
            if abs(error) > config.TURN_TOLERANCE:
                return self.turn(error, reason)
            if self.no_room:                             # turned until the object is on the side: give up
                return self.finish(target, can_skip, "no room to go around it (map obstacle or arena edge)")
            self.state = FORWARD

        if self.state == FORWARD:                        # go straight to it
            point = self.points[self.next]
            error = bearing_to(pose, point)
            if math.dist(pose[:2], point) > config.POINT_TOLERANCE and abs(error) < math.pi / 2:
                turn = max(-config.MAX_TURN, min(config.MAX_TURN, config.K_HEADING * error))
                return self.drive(config.FORWARD_SPEED - turn, config.FORWARD_SPEED + turn, reason)
            self.next += 1                               # reached (or just passed)
            if self.next < len(self.points):
                self.state = TURN
                return self.turn(bearing_to(pose, self.points[self.next]), reason)
            self.state = ALIGN

        error = wrap_angle(self.heading - pose[2])       # ALIGN: turn on the spot along the path
        if abs(error) > config.TURN_TOLERANCE:
            return self.turn(error, reason)
        return self.finish(target, can_skip, "back on the path, past the object")

    # ---------------------------------------------------------------------------------------- the plan
    def plan(self, real, prox, pose, target):
        """The object is seen: where it is (real readings), by which side to pass (all readings + the map),
        and the three points P1, P2, Q."""
        # Centre of the object: each sensor that sees it gives a point of its surface; the centre is one radius
        # further along that sensor's direction. The estimates of these sensors are averaged, weighted by their
        # readings (a closer sensor reads more and is more accurate; one sensor alone can be ~2 cm off when the
        # object is not straight in front of it).
        # While the robot turns the first time, more readings are added (step()).
        x, y, th = pose
        self.samples = []
        self.locate(real, pose)

        # The line to come back to: from here towards the waypoint (the global path), else straight ahead.
        self.origin, self.heading = (x, y), th
        if target is not None and math.dist(pose[:2], target) > 100:
            self.heading = math.atan2(target[1] - y, target[0] - x)
        beside = self.in_line_frame(self.center)[1]      # the object is `beside` mm to the left of the line

        # Side: the one where the sensors read less (the virtual readings of the black obstacles count
        # too); the same: away from the object; head-on: the right.
        left, right = prox[0] + prox[1], prox[3] + prox[4]
        if abs(left - right) > 300:
            side = -1 if left > right else 1             # +1: pass on the left, -1: on the right
        elif abs(beside) > 10:
            side = -1 if beside > 0 else 1
        else:
            side = -1

        self.no_room = False
        if self.path_is_free is not None and not self.path_is_free([pose[:2]] + self.corners(side)):
            if self.path_is_free([pose[:2]] + self.corners(-side)):
                side = -side                             # the map says: the other side
            else:
                self.no_room = True
        self.side_sign, self.side = side, (LEFT if side > 0 else RIGHT)
        if self.no_room:
            # Turn towards the object's side until the object is beside the robot (its front clears it: it was
            # detected far enough; the other way is where the map obstacle is), so that the FSM's new path does
            # not start facing it; then give up.
            towards = -1 if bearing_to(pose, self.center) < 0 else 1           # -1: turn right
            a = math.atan2(self.center[1] - y, self.center[0] - x) + towards * math.pi / 2
            self.points = [(x + 100 * math.cos(a), y + 100 * math.sin(a))]
        else:
            self.points = self.corners(side)
        self.state, self.next, self.time, self.turned = TURN, 0, 0.0, 0.0

    def locate(self, real, pose):
        """Add the centre seen now by each sensor (weighted by its reading: a closer sensor reads more and is more
        accurate) to the samples, and set the centre to their weighted average."""
        for i in range(5):
            if real[i] > 0:
                cx, cy = self.surface_point(i, real[i], pose, config.OBSTACLE_RADIUS)
                self.samples.append((cx, cy, real[i]))
        total = sum(w for _, _, w in self.samples)
        self.center = (sum(cx * w for cx, _, w in self.samples) / total, sum(cy * w for _, cy, w in self.samples) / total)

    def in_line_frame(self, point):
        """(along, beside): a point along the line to come back to, and to its left."""
        c, s = math.cos(self.heading), math.sin(self.heading)
        dx, dy = point[0] - self.origin[0], point[1] - self.origin[1]
        return dx * c + dy * s, -dx * s + dy * c

    def corners(self, side):
        """P1, P2, Q for passing on this side (+1: left). Head-on: the drawing of config.py."""
        ahead, beside = self.in_line_frame(self.center)
        sidestep = beside + side * config.SIDESTEP          # where the robot drives past the object, from its line
        if side * sidestep < 20:                         # the object is already almost out of the way
            sidestep = side * 20
        along = abs(sidestep) / math.tan(config.ALPHA)   # x cos(alpha): progress on the diagonal
        past = max(along, ahead + config.Y)                     # P2: y past the centre of the object
        u = [along, past, past + along]                         # P1, P2, Q along the line (Q: mirror of P1)
        v = [sidestep, sidestep, 0.0]                           # and beside it
        c, s = math.cos(self.heading), math.sin(self.heading)
        return [(self.origin[0] + uk * c - vk * s, self.origin[1] + uk * s + vk * c) for uk, vk in zip(u, v)]

    def surface_point(self, i, value, pose, extra=0.0):
        """The point sensor i sees (value > 0), `extra` mm further along its direction."""
        x, y, th = pose
        sx, sy, sa = SENSOR_POSES[i]
        d = float(prox_to_distance(value)) + extra
        return (x + math.cos(th) * sx - math.sin(th) * sy + d * math.cos(th + sa),
                y + math.sin(th) * sx + math.cos(th) * sy + d * math.sin(th + sa))

    def another_object(self, prox, pose):
        """A sensor sees, closer than the detection distance, something far from the object being avoided."""
        for i in range(5):
            if prox[i] > DETECT_READINGS[i]:
                if math.dist(self.surface_point(i, prox[i], pose), self.center) > config.OBSTACLE_RADIUS + 30:
                    return True
        return False

    # ---------------------------------------------------------------------------------------- commands
    def turn(self, error, reason=""):
        # slower near the target angle (config.K_TURN): no overshoot with main.py's loop at ~4 Hz
        speed = min(config.TURN_SPEED, max(config.TURN_MIN_SPEED, config.K_TURN * abs(error)))
        speed = speed if error > 0 else -speed                            # error > 0: turn left
        return self.drive(-speed, speed, reason)

    def drive(self, left, right, reason=""):
        self.last_wheels = (left, right)
        return LocalCommand(active=True, left=left, right=right, state=self.state, side=self.side, reason=reason)

    def finish(self, target, can_skip, reason):
        """Back to IDLE, the FSM takes over."""
        blocked = (can_skip and target is not None and self.center is not None
                   and math.dist(target, self.center) < config.BLOCKED_TARGET_DIST)
        self.state = IDLE
        return LocalCommand(finished=True, target_blocked=blocked, side=self.side, center=self.center,
                            reason=reason)

    # ---------------------------------------------------------------------------------------- kidnapping
    def check_ground(self, ground, dt):
        """Kidnapping with the ground sensors. A command while kidnapped, else None."""
        if ground[0] < config.GROUND_THRESHOLD and ground[1] < config.GROUND_THRESHOLD:
            self.no_floor_time, self.floor_time = self.no_floor_time + dt, 0.0
        else:
            self.floor_time, self.no_floor_time = self.floor_time + dt, 0.0
        eps = 1e-6                                   # 10 x 0.1 s must count as 1 s
        if not self.kidnapped:
            if self.no_floor_time < config.LIFTED_TIME - eps:
                return None
            self.reset()                             # forget the avoidance: it will be put down elsewhere
            self.kidnapped, self.state = True, KIDNAPPED
            return LocalCommand(state=KIDNAPPED, kidnapping_detected=True,
                                reason="kidnapping: no floor under the robot")
        if self.floor_time < config.ON_FLOOR_TIME - eps:
            return LocalCommand(state=KIDNAPPED, kidnapping_detected=True)
        self.kidnapped, self.state = False, IDLE
        return LocalCommand(kidnapping_finished=True, reason="kidnapping finished: back on the floor")

    # ---------------------------------------------------------------------------------------- pose
    def update_pose(self, pose, dt):
        """The pose to use, and the heading change since the object was seen (self.turned)."""
        if pose is None:                             # no pose: integrate the last wheel commands
            x, y, th = self.own_pose
            left, right = self.last_wheels if self.active else (0.0, 0.0)
            v = (left + right) / 2 * config.SPEED_FACTOR
            w = (right - left) * config.SPEED_FACTOR / config.WHEELBASE
            self.own_pose = pose = (x + v * dt * math.cos(th), y + v * dt * math.sin(th), wrap_angle(th + w * dt))
        pose = tuple(float(v) for v in pose[:3])
        if self.last_heading is not None and self.active:
            self.turned += wrap_angle(pose[2] - self.last_heading)
        self.last_heading = pose[2]
        return pose
