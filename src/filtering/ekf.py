"""Extended Kalman filter fusing the odometry with the camera pose.

State: the pose (x [mm], y [mm], theta [rad]) in the map frame (docs/conventions.md), with its
3x3 covariance P.

- predict(): at every iteration, moves the pose with the measured wheel speeds (odometry) and makes
  P grow by the process noise Q.
- update(): when the camera gives a pose, corrects the estimate and makes P shrink.
  When the camera gives None, nothing happens: the robot is tracked by odometry alone and P keeps
  growing until the camera sees it again.
"""
from typing import Optional, Sequence

import numpy as np

from .odometry import Calibration, wheel_speeds_mm_s, wrap_angle

# Standard deviation of the camera pose. Placeholder until it is measured with the real camera
# (spread of the pose given by vision while the robot is still).
DEFAULT_CAMERA_STD = (5.0, 5.0, np.radians(3.0))      # mm, mm, rad

# Process noise: the uncertainty of the odometry grows with the distance travelled and with the
# angle turned (wheel slip and calibration errors, which the speed sensor cannot see).
# Each constant is a variance per unit of motion. First set from reference errors (std of 2 % over
# 300 mm, 5 deg per 90 deg turn, 1 deg per 300 mm), then tuned on the live runs of 2026-11-18 (AUKEY
# webcam, camera hidden 141 s in total, notebooks/tune_filter.py): with these values 98-100 % of the errors
# stay within 3 sigma; with the first ones only 79-89 %, the filter was over-confident in the turns.
#   distance: x2 -> std of 2.8 % over 300 mm
#   turning:  x3 -> std of 8.7 deg per 90 deg turn in place (includes the ~7 % rotation bias, not corrected)
#   drift:    unchanged, std of 1 deg of heading per 300 mm of straight line
K_DISTANCE = 2 * (0.02 * 300.0) ** 2 / 300.0           # mm² per mm travelled
K_TURN = 3 * np.radians(5.0) ** 2 / (np.pi / 2)        # rad² per rad turned
K_DRIFT = np.radians(1.0) ** 2 / 300.0                 # rad² per mm travelled


class PoseEKF:
    def __init__(self, calib: Calibration, initial_pose: Sequence[float],
                 initial_std: Sequence[float] = (10.0, 10.0, np.radians(5.0)),
                 camera_std: Sequence[float] = DEFAULT_CAMERA_STD,
                 k_distance: float = K_DISTANCE, k_turn: float = K_TURN, k_drift: float = K_DRIFT):
        """Start the filter at `initial_pose`, typically the first pose given by the camera."""
        self.calib = calib
        self.x = np.array(initial_pose, dtype=float)
        self.x[2] = wrap_angle(self.x[2])
        self.P = np.diag(np.square(initial_std)).astype(float)
        self.R = np.diag(np.square(camera_std)).astype(float)
        self.k_distance, self.k_turn, self.k_drift = k_distance, k_turn, k_drift

    @property
    def pose(self):
        """Estimated pose (x, y, theta)."""
        return self.x.copy()

    @property
    def std(self):
        """Standard deviation of x [mm], y [mm] and theta [rad]."""
        return np.sqrt(np.diag(self.P))

    def predict(self, left_raw: float, right_raw: float, dt: float):
        """Prediction step with the measured wheel speeds (Thymio units) over dt seconds."""
        left, right = wheel_speeds_mm_s(left_raw, right_raw, self.calib)
        distance = (left + right) / 2 * dt                      # mm
        rotation = (right - left) / self.calib.wheelbase_mm * dt  # rad
        theta = self.x[2]
        c, s = np.cos(theta), np.sin(theta)

        # Motion model (same as odometry_step)
        self.x = np.array([self.x[0] + distance * c,
                           self.x[1] + distance * s,
                           wrap_angle(theta + rotation)])

        # Jacobian of the motion with respect to the state
        F = np.array([[1.0, 0.0, -distance * s],
                      [0.0, 1.0,  distance * c],
                      [0.0, 0.0,  1.0]])
        # Jacobian of the motion with respect to (distance, rotation)
        G = np.array([[c, 0.0],
                      [s, 0.0],
                      [0.0, 1.0]])
        # Noise on the distance and on the rotation, growing with the motion of this step.
        # It is 0 when the robot is still: the pose does not get more uncertain at rest.
        motion_var = np.diag([self.k_distance * abs(distance),
                              self.k_turn * abs(rotation) + self.k_drift * abs(distance)])
        Q = G @ motion_var @ G.T

        self.P = F @ self.P @ F.T + Q

    def innovation_distance(self, camera_pose: Sequence[float]) -> float:
        """Squared Mahalanobis distance between the camera pose and the prediction:
        the gap measured in "numbers of sigma", using the uncertainty of both (S = P + R).
        About 3 on average for a correct measurement; above ~16 (chi-square, 3 dof, 99.9 %) it is
        very unlikely to be consistent with the filter."""
        innovation = np.asarray(camera_pose, dtype=float) - self.x
        innovation[2] = wrap_angle(innovation[2])
        return float(innovation @ np.linalg.solve(self.P + self.R, innovation))

    def reset(self, pose: Sequence[float], std: Optional[Sequence[float]] = None):
        """Restart the filter at `pose` (e.g. the camera pose after the robot was moved by hand)."""
        self.x = np.array(pose, dtype=float)
        self.x[2] = wrap_angle(self.x[2])
        self.P = np.diag(np.square(std)).astype(float) if std is not None else self.R.copy()

    def update(self, camera_pose: Optional[Sequence[float]]) -> bool:
        """Correction step with the camera pose (x, y, theta), or None when the camera does not see
        the robot. Returns True if the pose was used."""
        if camera_pose is None:
            return False
        z = np.asarray(camera_pose, dtype=float)
        innovation = z - self.x                                  # H = identity: the camera measures the state
        innovation[2] = wrap_angle(innovation[2])                # -179° vs +179° is a 2° difference
        S = self.P + self.R
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        self.x[2] = wrap_angle(self.x[2])
        I_K = np.eye(3) - K
        self.P = I_K @ self.P @ I_K.T + K @ self.R @ K.T        # Joseph form: keeps P symmetric positive
        return True

    def step(self, left_raw: float, right_raw: float, dt: float,
             camera_pose: Optional[Sequence[float]] = None):
        """One iteration of the main loop: predict with the wheels, update with the camera if any.
        Returns the estimated pose."""
        self.predict(left_raw, right_raw, dt)
        self.update(camera_pose)
        return self.pose
