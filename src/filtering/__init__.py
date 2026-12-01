"""Filtering: odometry and extended Kalman filter for the pose of the Thymio."""
from .ekf import PoseEKF
from .odometry import (Calibration, load_calibration, motion_increment, move_pose, odometry_step,
                       wheel_speeds_mm_s, wrap_angle)
from .tracker import PoseTracker, camera_std_at, new_log_path

__all__ = [
    "PoseTracker", "new_log_path",                      # main loop: wheels + camera -> filtered pose
    "camera_std_at",                                    # accuracy of the camera, measured on the arena
    "PoseEKF",                                          # the filter itself
    "Calibration", "load_calibration",                  # constants of each robot
    "motion_increment", "move_pose", "odometry_step",   # odometry (motion model)
    "wheel_speeds_mm_s", "wrap_angle",
]
