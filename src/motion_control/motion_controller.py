"""Waypoint tracking controller for a differential-drive Thymio.

Coordinates: x/y in mm, theta in radians (CCW-positive).
Output: (left, right) motor targets in Thymio speed units.

This is a conservative proportional heading controller, not an obstacle detector.
LocalNavigator remains responsible for obstacle avoidance and bypasses this
controller whenever active. The actual turning clearance must be validated on hardware.

Turns:
- Forward arcs while the target is less than `pivot_heading_deg` (60 deg) off the heading. The
  smallest radius is half the wheelbase / max_turn_fraction: 47 / 0.75 = 63 mm (was 105 mm with
  0.45, which made wide turns: in simulation the robot circled for minutes and drove over the black
  obstacles when it started facing away or after a sharp waypoint).
- In place when the target is more than 60 deg off (start, after an avoidance or a replan): moving
  forward while turning by more than 60 deg leaves the planned path; turning in place keeps the
  robot on it. The front corners of the Thymio sweep a ~97 mm circle around the wheel axle.
"""
from dataclasses import dataclass
from math import atan2, copysign, cos, hypot, isfinite, pi, radians, sin
from typing import Optional

def wrap_angle(angle: float) -> float:
    """Normalize an angle to [-pi, pi)."""
    return (angle + pi) % (2 * pi) - pi


@dataclass(frozen=True)
class MotionConfig:
    cruise_speed: float = 110.0       # Thymio units
    min_speed: float = 45.0          # forward command while approaching target
    slow_radius_mm: float = 180.0    # start reducing speed here
    stop_radius_mm: float = 12.0     # safety stop very close to target
    heading_gain: float = 150.0     # motor units / rad (was 95: the max turn is now reached at ~0.5 rad)
    max_turn: float = 90.0          # half the motor speed difference
    max_turn_fraction: float = 0.75 # turn <= fraction * forward -> both wheels forward (was 0.45)
    max_motor: float = 250.0        # absolute commanded speed limit, <= Thymio's 500
    pivot_heading_deg: float = 60.0 # turn in place above this heading error (>= 180: never)
    pivot_turn: float = 60.0        # wheel speed while turning in place (Thymio units)


class MotionController:
    """Compute a forward arc towards a 2D waypoint (or a turn in place when it is far off the heading).

    Call compute(pose, target), or use controller(pose, target).
    The speed and turning gains should be tuned on the actual robot.
    """

    def __init__(self, config: Optional[MotionConfig] = None):
        self.config = config if config is not None else MotionConfig()
        c = self.config
        if not (0 < c.min_speed <= c.cruise_speed <= c.max_motor <= 500):
            raise ValueError("Expected 0 < min_speed <= cruise_speed <= max_motor <= 500")
        if not (0 <= c.stop_radius_mm < c.slow_radius_mm):
            raise ValueError("Expected 0 <= stop_radius_mm < slow_radius_mm")
        if not (0 < c.max_turn_fraction < 1) or c.max_turn < 0 or c.heading_gain < 0:
            raise ValueError("Invalid heading or arc turning parameters")
        if c.pivot_heading_deg <= 0 or not (0 < c.pivot_turn <= c.max_motor):
            raise ValueError("Invalid in-place turning parameters")

    def compute(self, pose, target) -> tuple[float, float]:
        if pose is None or target is None:
            return 0.0, 0.0

        x, y, theta = map(float, pose[:3])
        tx, ty = map(float, target[:2])
        if not all(isfinite(v) for v in (x, y, theta, tx, ty)):
            return 0.0, 0.0

        dx, dy = tx - x, ty - y
        distance = hypot(dx, dy)
        if distance <= self.config.stop_radius_mm:
            return 0.0, 0.0

        desired_heading = atan2(dy, dx)
        heading_error = wrap_angle(desired_heading - theta)
        c = self.config

        # Target far off the heading: turn in place towards it (left = -right).
        if abs(heading_error) > radians(c.pivot_heading_deg):
            turn = copysign(c.pivot_turn, heading_error)
            return -turn, turn

        # Slow down near waypoints; avoid stopping during sharp turns.
        ratio = min(1.0, distance / c.slow_radius_mm)
        forward = c.min_speed + (c.cruise_speed - c.min_speed) * ratio

        # Heading correction: positive error means turn left (right wheel faster).
        raw_turn = c.heading_gain * heading_error
        turn_limit = min(c.max_turn, c.max_turn_fraction * forward)
        turn = max(-turn_limit, min(turn_limit, raw_turn))

        left = max(0.0, min(c.max_motor, forward - turn))
        right = max(0.0, min(c.max_motor, forward + turn))
        return left, right

    def __call__(self, pose, target) -> tuple[float, float]:
        return self.compute(pose, target)
