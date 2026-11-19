"""Waypoint tracking controller for a differential-drive Thymio.

Coordinates: x/y in mm, theta in radians (CCW-positive).
Output: (left, right) motor targets in Thymio speed units.

This is a conservative proportional heading controller, not an obstacle detector.
LocalNavigator remains responsible for obstacle avoidance and bypasses this
controller whenever active. The default configuration uses forward-only arcs
(no pivot in place). The actual turning clearance must be validated on hardware.
"""
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, pi, sin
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
    heading_gain: float = 95.0      # motor units / rad
    max_turn: float = 90.0          # half the motor speed difference
    max_turn_fraction: float = 0.45 # turn <= fraction * forward -> both wheels forward
    max_motor: float = 250.0        # absolute commanded speed limit, <= Thymio's 500


class MotionController:
    """Compute a forward-only arc towards a 2D waypoint.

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
