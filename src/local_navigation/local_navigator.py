"""Local navigation: go around OUR obstacle, a cylinder of known radius (config.OBSTACLE_RADIUS).

Same structure as the course's solution of session 4 (local obstacle avoidance): a state variable,
thresholds to change state, and one behaviour per state.

    IDLE --(a front sensor sees the cylinder)--> TURN --(pointing along the tangent)--> AROUND
     ^                                                                                    |
     |                                                (turned back by as much as it turned away, >= 60 deg)
     |                                                                                    v
     +--(heading along its line: finished = True)-- ALIGN <--(on its line, behind it)-- BACK --+
    any state --(ground sensors: lifted)--> KIDNAPPED --(1 s back on the floor)--> IDLE

The path: a straight line onto a circle around the cylinder (tangent: the shortest way onto it), an arc, a
straight line back to the robot's line (at 60 deg or more: back on it soon after the cylinder), then a turn on the
spot to the direction of the line. The line goes from where the cylinder was seen to the waypoint (global path).

1. IDLE: nothing to do, the FSM (motion control) drives. When a front sensor reads more than its threshold,
   the reading gives the distance to the cylinder, and since its radius is known, the position of its centre.
2. TURN on the spot, away from the cylinder, until the robot points along the tangent to the circle of radius
   ORBIT_RADIUS around that centre (head-on, about 40 deg).
   Side: where the sensors read less. The FSM can also check, with the map, that the half circle on that side
   stays clear of the black obstacles and of the arena edges (side_is_free); if neither side is clear, the
   robot only turns, towards the cylinder (its front clears it), and gives up: the FSM plans another way.
3. AROUND: drive straight along the tangent onto the circle, then along the circle. The cylinder is then
   beside the wheels, where no sensor sees: the circle is followed with the pose (camera + filter), not with
   the sensors. If a front sensor sees the cylinder too close anyway, the circle is widened.
   Leave the circle when the robot has turned past its original direction by the angle it turned away in
   step 2 (the tangent back to the line, by symmetry) and at least by RETURN_ANGLE (60 deg), or when it is
   back on the line on the circle.
4. BACK: drive straight to the line (at least at MIN_APPROACH, 20 deg), until on it and behind the cylinder.
5. ALIGN: turn on the spot to the direction of the line. finished = True: the FSM resumes the global path from
   there (or replans).
6. KIDNAPPED (with the ground sensors): both see no floor for 0.2 s -> kidnapping_detected = True at every
   step; back on the floor for 1 s -> kidnapping_finished = True once.

self.xxx is the memory of the navigator between two steps, like the `global` variables of the course code.
Units: mm, rad, s; theta counter-clockwise from +x; wheel speeds in Thymio units.
"""
import math
from dataclasses import dataclass
from typing import Optional

from . import config
from .sensors import SENSOR_POSES, prox_to_distance

IDLE, TURN, AROUND, BACK, ALIGN, KIDNAPPED = "idle", "turn", "around", "back", "align", "kidnapped"
LEFT, RIGHT = "left", "right"   # side of the robot where the cylinder is kept while going around it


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
    finished: True only on the step where the robot leaves the cylinder: resume or replan the path.
    target_blocked: with finished, the waypoint is against the cylinder (cannot be reached).
    center:   with finished, the estimated centre of the cylinder (the FSM can put it on its map: off in main.py).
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
        # Set by the FSM: side_is_free(center, side, radius, heading) -> bool, True when the half circle on
        # that side stays clear of the map obstacles and of the arena edges. None: not checked.
        self.side_is_free = None
        self.reset()

    def reset(self):
        """Forget everything (after a kidnapping, a new goal, ...)."""
        self.state = IDLE
        self.side = None              # LEFT or RIGHT: where the cylinder is kept
        self.center = None            # estimated centre of the cylinder (x, y)
        self.points = []              # points of its surface seen by the sensors while turning
        self.no_room = False          # no side is clear (map obstacle, arena edge): turn, then give up
        self.radius = config.ORBIT_RADIUS
        self.turned = 0.0             # heading change since the cylinder was seen (rad, read by the FSM)
        self.turned_away = 0.0        # angle turned on the spot in TURN
        self.start_pose = None        # pose when the cylinder was seen: the line to come back to, and the heading
        self.max_off = 0.0            # farthest the robot went from its line (mm)
        self.back_heading = 0.0       # heading kept in BACK, straight to the line
        self.time = 0.0               # s since the cylinder was seen
        self.last_heading = None
        self.own_pose = (0.0, 0.0, 0.0)   # dead reckoning, used only when step() gets no pose
        self.last_wheels = (0.0, 0.0)
        self.no_floor_time = 0.0
        self.floor_time = 0.0
        self.kidnapped = False

    @property
    def active(self):
        return self.state in (TURN, AROUND, BACK, ALIGN)

    def obstacle_in_way(self, prox):
        """A front sensor reads more than its detection threshold."""
        return any(prox[i] > config.DETECT_THRESHOLDS[i] for i in range(5))

    # ---------------------------------------------------------------------------------------- main step
    def step(self, prox, pose=None, target=None, dt=None, can_skip=True, ground=None, real_prox=None):
        """One control step (call it at every iteration, ~10 Hz).

        prox:   prox.horizontal (7 values, possibly with the FSM's virtual readings of the map obstacles).
        real_prox: the real readings alone, when prox has virtual ones: the cylinder is detected and located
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
                return LocalCommand()
            self.start(real, prox, pose, target)
            reason = f"cylinder seen, going around it with it on the {self.side}"
        self.time += dt
        s = 1 if self.side == LEFT else -1      # +1: cylinder on the left, the robot circles counter-clockwise

        if self.time > config.MAX_AROUND_TIME:
            return self.finish(target, can_skip, "too long")

        if self.state == TURN:
            # while turning, the sensors sweep across the cylinder: more points of its surface, better centre
            self.points += self.surface_points(real, pose)
            self.center = self.fit_center(self.points, self.center)
            # turn until the robot points along the tangent to the circle ("reached or passed": with a noisy
            # pose, a window around that angle can be jumped over between two steps). No room: turn until the
            # cylinder is on the side (90 deg), so that the FSM's new path does not start facing it.
            wanted = math.pi / 2 if self.no_room else self.wanted_bearing(pose)[0]
            if s * bearing_to(pose, self.center) < wanted - config.PIVOT_TOLERANCE:
                return self.drive(s * config.PIVOT_SPEED, -s * config.PIVOT_SPEED, reason)
            if self.no_room:                 # turned away from it (the sensors saw it, for the map): give up
                return self.finish(target, can_skip, "no room to go around it (map obstacle or arena edge)")
            self.state = AROUND
            self.turned_away = abs(self.turned)

        off = self.off_line(pose)                    # distance to the start line, on the side the robot passes
        self.max_off = max(self.max_off, off)
        x0, y0, h0 = self.start_pose
        behind = ((pose[0] - self.center[0]) * math.cos(h0) + (pose[1] - self.center[1]) * math.sin(h0)) > 0
        back_on_line = behind and self.max_off > 2 * config.BACK_TOLERANCE and off <= config.BACK_TOLERANCE

        if self.state == AROUND:
            # leave the circle once turned past the start direction by turned_away (the tangent back to the line,
            # by symmetry) and at least by RETURN_ANGLE (steeper: back on the line sooner), or once on the line
            front_clear = max(real[1], real[2], real[3]) < config.EXIT_THRESHOLD
            turned_back = s * self.turned >= max(self.turned_away, config.RETURN_ANGLE)
            if front_clear and (turned_back or back_on_line):
                # straight back to the line, at the angle it has now but at least MIN_APPROACH (never parallel)
                h0 = self.start_pose[2]
                approach = max(s * wrap_angle(pose[2] - h0), config.MIN_APPROACH)
                self.state = BACK
                self.back_heading = h0 + s * approach
            else:
                # the sensors still see part of the cylinder (mostly at the start): better centre
                self.points += self.surface_points(real, pose)
                self.center = self.fit_center(self.points, self.center)
                if max(real[:5]) > config.TOO_CLOSE and self.radius < config.ORBIT_RADIUS + config.MAX_WIDEN:
                    self.radius += config.WIDEN_STEP     # the cylinder is closer than estimated: wider circle
                left, right = self.circle(pose, s)
                return self.drive(left, right, reason)

        if self.another_obstacle(real, pose):        # BACK, ALIGN: a second cylinder in front
            return self.finish(target, can_skip, "another obstacle in front")

        if self.state == BACK:
            # drive straight (heading kept) until back on the start line, behind the cylinder
            if off > config.BACK_TOLERANCE or not behind:
                turn = config.K_HEADING * wrap_angle(self.back_heading - pose[2])
                turn = max(-config.MAX_TURN, min(config.MAX_TURN, turn))
                return self.drive(config.ORBIT_SPEED - turn, config.ORBIT_SPEED + turn, reason)
            self.state = ALIGN

        # ALIGN: turn on the spot to the heading the robot had when it saw the cylinder
        error = wrap_angle(self.start_pose[2] - pose[2])     # > 0: turn left
        if abs(error) > config.PIVOT_TOLERANCE:
            turn = config.PIVOT_SPEED if error > 0 else -config.PIVOT_SPEED
            return self.drive(-turn, turn, reason)
        return self.finish(target, can_skip, "back on its line behind the cylinder, heading along it")

    # ---------------------------------------------------------------------------------------- the steps
    def start(self, real, prox, pose, target):
        """The cylinder is seen: first guess of its centre (real readings), choose the side (all readings),
        start turning."""
        self.points = self.surface_points(real, pose)
        self.radius = config.ORBIT_RADIUS
        self.center = self.first_guess(real, pose)
        self.side = self.choose_side(prox, pose, target)
        self.no_room = False
        if self.side_is_free is not None and not self.side_is_free(self.center, self.side, self.radius, pose[2]):
            other = RIGHT if self.side == LEFT else LEFT
            if self.side_is_free(self.center, other, self.radius, pose[2]):
                self.side = other
            else:
                # No room on either side. Turn TOWARDS the cylinder (its front clears it: it was detected far
                # enough for that), not away from it: away is where the obstacle blocking the way is.
                self.no_room = True
                self.side = LEFT if bearing_to(pose, self.center) < 0 else RIGHT
        self.state = TURN
        # The line to come back to: from here to the waypoint (the global path), else along the heading
        heading = pose[2]
        if target is not None and math.dist(pose[:2], target) > 100:
            heading = math.atan2(target[1] - pose[1], target[0] - pose[0])
        self.start_pose = (pose[0], pose[1], heading)
        self.max_off = 0.0
        self.turned = 0.0
        self.time = 0.0

    def surface_points(self, prox, pose):
        """Points of the surface seen by the front sensors: each sensor sees it at a distance d along its beam."""
        points = []
        x, y, th = pose
        for i in range(5):
            if prox[i] > 0:
                d = float(prox_to_distance(prox[i]))
                sx, sy, sa = SENSOR_POSES[i]
                points.append((x + math.cos(th) * sx - math.sin(th) * sy + d * math.cos(th + sa),
                               y + math.sin(th) * sx + math.cos(th) * sy + d * math.sin(th + sa)))
        return points

    def first_guess(self, prox, pose):
        """Centre seen by the strongest front sensor: the surface point, plus the radius along its beam."""
        i = max(range(5), key=lambda k: prox[k])
        px, py = self.surface_points([prox[k] if k == i else 0 for k in range(5)], pose)[0]
        a = pose[2] + SENSOR_POSES[i][2]
        return px + config.OBSTACLE_RADIUS * math.cos(a), py + config.OBSTACLE_RADIUS * math.sin(a)

    def fit_center(self, points, guess):
        """The centre is at OBSTACLE_RADIUS from every surface point. Each point 'votes' for the place at that
        distance from it, towards the current guess; the votes are averaged, a few times. Points far from that
        circle (another obstacle, a virtual wall of the FSM) do not vote."""
        cx, cy = guess
        for _ in range(10):
            votes = []
            for px, py in points:
                d = math.dist((px, py), (cx, cy))
                if 1e-6 < d and abs(d - config.OBSTACLE_RADIUS) < 40:
                    votes.append((px + config.OBSTACLE_RADIUS * (cx - px) / d,
                                  py + config.OBSTACLE_RADIUS * (cy - py) / d))
            if not votes:
                break
            cx, cy = sum(v[0] for v in votes) / len(votes), sum(v[1] for v in votes) / len(votes)
        return cx, cy

    def choose_side(self, prox, pose, target):
        """Go around by the side where the sensors read less (the free side; the FSM's virtual readings of
        the black obstacles and of the arena edges count too). If both sides read the same: by the side of
        the target."""
        left, right = prox[0] + prox[1], prox[3] + prox[4]
        if abs(left - right) > 300:
            return LEFT if left > right else RIGHT       # more on the left: keep it on the left, pass on the right
        if target is not None:
            return RIGHT if bearing_to(pose, target) > 0 else LEFT   # target on the left: pass on the left
        return LEFT if bearing_to(pose, self.center) >= 0 else RIGHT

    def wanted_bearing(self, pose):
        """Angle (from the heading, towards the cylinder's side) at which the centre should be seen, and whether
        the robot is on the circle (it must then curve) or still driving straight onto it.
        Far from the circle: along the tangent to it, the shortest way onto it (asin(radius / distance)).
        Close to it: 90 deg, less when too far out, more when too close (K_RADIUS per mm of error)."""
        d = math.dist(pose[:2], self.center)
        tangent = math.asin(min(1.0, self.radius / d))
        near = math.pi / 2 - config.K_RADIUS * (d - self.radius)
        if tangent > near:
            return tangent, False
        return min(near, 3 * math.pi / 4), True

    def circle(self, pose, s):
        """Wheel speeds to drive straight onto the circle of radius self.radius around the centre, then along it."""
        wanted, on_circle = self.wanted_bearing(pose)
        # on the circle, the wheels turn at different speeds even with no error (curve of radius self.radius)
        curve = config.ORBIT_SPEED * config.WHEELBASE / (2 * self.radius) if on_circle else 0.0
        turn = s * curve + config.K_HEADING * (bearing_to(pose, self.center) - s * wanted)
        turn = max(-config.MAX_TURN, min(config.MAX_TURN, turn))
        return config.ORBIT_SPEED - turn, config.ORBIT_SPEED + turn

    def another_obstacle(self, prox, pose):
        """A front sensor sees, closer than the detection threshold, something that is not the cylinder just
        passed (while turning back, the sensors can sweep across it)."""
        for i in range(5):
            if prox[i] > config.DETECT_THRESHOLDS[i]:
                point = self.surface_points([prox[k] if k == i else 0 for k in range(5)], pose)[0]
                if math.dist(point, self.center) > config.OBSTACLE_RADIUS + 30:
                    return True
        return False

    def off_line(self, pose):
        """Distance from the robot to the line it was following when it saw the cylinder, > 0 on the side where it
        passes the cylinder (mm)."""
        x0, y0, h0 = self.start_pose
        left_of_line = -(pose[0] - x0) * math.sin(h0) + (pose[1] - y0) * math.cos(h0)
        return -left_of_line if self.side == LEFT else left_of_line

    def finish(self, target, can_skip, reason):
        """Leave the cylinder: back to IDLE, the FSM takes over."""
        blocked = (can_skip and target is not None and self.center is not None
                   and math.dist(target, self.center) < config.BLOCKED_TARGET_DIST)
        side, center = self.side, self.center
        self.state = IDLE
        return LocalCommand(finished=True, target_blocked=blocked, side=side, center=center, reason=reason)

    def drive(self, left, right, reason=""):
        self.last_wheels = (left, right)
        return LocalCommand(active=True, left=left, right=right, state=self.state, side=self.side, reason=reason)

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
        """The pose to use, and the heading change since the cylinder was seen (self.turned)."""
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
