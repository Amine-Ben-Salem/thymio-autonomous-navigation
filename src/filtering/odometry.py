"""Odometry of the Thymio: calibration constants and the motion model.

Conventions (docs/conventions.md): map frame with x to the right, y upwards, positions in mm,
theta in rad in [-pi, pi], positive counterclockwise.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

CALIBRATION_DIR = Path(__file__).resolve().parents[2] / "data" / "calibration"


@dataclass(frozen=True)
class Calibration:
    """Constants of one robot, measured with notebooks/robot_calibration.ipynb."""

    speed_factor: float        # mm/s per Thymio speed unit
    wheelbase_mm: float        # distance between the wheels
    # Variance of the measured wheel speed while driving [Thymio units²]. Measured by the calibration notebook
    # (report, section 5) but not used by the filter: Q grows with the distance and the angle, not per sample.
    motor_speed_var: Optional[float] = None
    deadband: float = 10.0     # |measured speed| below this is treated as 0 [Thymio units]
    robot: str = ""
    thymio_name: str = ""

    @classmethod
    def from_json(cls, path):
        with open(path) as fp:
            data = json.load(fp)
        return cls(
            speed_factor=data["speed_factor"],
            wheelbase_mm=data["wheelbase_mm"],
            motor_speed_var=data.get("motor_speed_var"),
            deadband=data.get("odometry_deadband", 10.0),
            robot=data.get("robot", ""),
            thymio_name=data.get("thymio_name", ""),
        )


def load_calibration(robot: Optional[str] = None, thymio_name: Optional[str] = None,
                     calibration_dir=CALIBRATION_DIR) -> Calibration:
    """Load the calibration of a robot, by folder name (`robot="baptiste"`) or by the name the
    Thymio reports (`thymio_name=node.props["name"]`)."""
    calibration_dir = Path(calibration_dir)
    if robot is not None:
        path = calibration_dir / f"robot_{robot}" / "calibration.json"
        if not path.exists():
            raise FileNotFoundError(f"No calibration for robot '{robot}': {path}. "
                                    "Run notebooks/robot_calibration.ipynb on this robot.")
        return Calibration.from_json(path)
    if thymio_name is not None:
        for path in sorted(calibration_dir.glob("robot_*/calibration.json")):
            calib = Calibration.from_json(path)
            if calib.thymio_name == thymio_name:
                return calib
        raise FileNotFoundError(f"No calibration for the Thymio named '{thymio_name}' in {calibration_dir}. "
                                "Run notebooks/robot_calibration.ipynb on this robot.")
    raise ValueError("Give either robot or thymio_name")


def wrap_angle(angle):
    """Wrap an angle (or an array of angles) to [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def wheel_speeds_mm_s(left_raw, right_raw, calib: Calibration):
    """Convert measured wheel speeds (Thymio units) to mm/s.

    Speeds below the dead band are set to 0: at rest the Thymio reports a small non-zero speed
    (bias of a few units) that would otherwise make a still robot drift and turn.
    """
    left = 0.0 if abs(left_raw) < calib.deadband else left_raw * calib.speed_factor
    right = 0.0 if abs(right_raw) < calib.deadband else right_raw * calib.speed_factor
    return left, right


def motion_increment(left_raw, right_raw, dt, calib: Calibration):
    """Distance travelled [mm] and angle turned [rad] during dt seconds, from the measured wheel speeds
    (Thymio units). Differential drive: the robot moves by the mean of the two wheels and turns by their
    difference divided by the wheelbase."""
    left, right = wheel_speeds_mm_s(left_raw, right_raw, calib)
    distance = (left + right) / 2 * dt
    rotation = (right - left) / calib.wheelbase_mm * dt
    return distance, rotation


def move_pose(pose, distance, rotation):
    """Motion model: the pose (x, y, theta) after driving `distance` along its heading, then turning by
    `rotation`."""
    x, y, theta = pose
    return np.array([x + distance * np.cos(theta),
                     y + distance * np.sin(theta),
                     wrap_angle(theta + rotation)])


def odometry_step(pose, left_raw, right_raw, dt, calib: Calibration):
    """Move a pose (x, y, theta) by the measured wheel speeds during dt seconds.

    dt must be the measured time since the previous sample: the sampling of the Thymio is irregular.
    """
    return move_pose(pose, *motion_increment(left_raw, right_raw, dt, calib))
