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

from .odometry import Calibration, motion_increment, move_pose, wrap_angle

# Standard deviation of the camera pose (the diagonal of R) when PoseEKF is used alone: first estimate,
# kept when the filter was tuned on the live runs of 2026-11-18 (notebooks/tune_filter.py). The main loop
# (PoseTracker) uses the accuracy measured on the final arena instead, which depends on where the robot is:
# tracker.camera_std_at().
DEFAULT_CAMERA_STD = (5.0, 5.0, np.radians(3.0))      # mm, mm, rad

# Process noise: the uncertainty of the odometry grows with the distance travelled and with the
# angle turned (wheel slip and calibration errors, which the speed sensor cannot see).
# Each constant is a variance per unit of motion. First set from reference errors (std of 2 % over
# 300 mm, 5 deg per 90 deg turn, 1 deg per 300 mm), then tuned on the 6 live runs of 2026-11-18 (AUKEY
# webcam, camera hidden from the filter 288 s in total, notebooks/tune_filter.py; report 5.9): with these
# values 99-100 % of the errors stay within 3 sigma; with the first ones only 82-95 %, the filter was
# over-confident in the turns.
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
        distance, rotation = motion_increment(left_raw, right_raw, dt, self.calib)   # mm, rad
        c, s = np.cos(self.x[2]), np.sin(self.x[2])            # heading before the motion

        # Motion model (the one of the odometry)
        self.x = move_pose(self.x, distance, rotation)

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

    def _camera_R(self, camera_std: Optional[Sequence[float]]):
        """R of this camera pose: from camera_std (x [mm], y [mm], theta [rad]) if given, else the default."""
        return self.R if camera_std is None else np.diag(np.square(camera_std)).astype(float)

    def innovation_distance(self, camera_pose: Sequence[float],
                            camera_std: Optional[Sequence[float]] = None) -> float:
        """Squared Mahalanobis distance between the camera pose and the prediction:
        the gap measured in "numbers of sigma", using the uncertainty of both (S = P + R).
        About 3 on average for a correct measurement; above ~16 (chi-square, 3 dof, 99.9 %) it is
        very unlikely to be consistent with the filter. camera_std: accuracy of this camera pose
        (None: the default R)."""
        innovation = np.asarray(camera_pose, dtype=float) - self.x
        innovation[2] = wrap_angle(innovation[2])
        return float(innovation @ np.linalg.solve(self.P + self._camera_R(camera_std), innovation))

    def reset(self, pose: Sequence[float], std: Optional[Sequence[float]] = None):
        """Restart the filter at `pose` (e.g. the camera pose after the robot was moved by hand)."""
        self.x = np.array(pose, dtype=float)
        self.x[2] = wrap_angle(self.x[2])
        self.P = np.diag(np.square(std)).astype(float) if std is not None else self.R.copy()

    def update(self, camera_pose: Optional[Sequence[float]],
               camera_std: Optional[Sequence[float]] = None) -> bool:
        """Correction step with the camera pose (x, y, theta), or None when the camera does not see
        the robot. camera_std: accuracy of this camera pose (None: the default R).
        Returns True if the pose was used."""
        if camera_pose is None:
            return False
        R = self._camera_R(camera_std)
        z = np.asarray(camera_pose, dtype=float)
        innovation = z - self.x                                  # H = identity: the camera measures the state
        innovation[2] = wrap_angle(innovation[2])                # -179° vs +179° is a 2° difference
        S = self.P + R
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        self.x[2] = wrap_angle(self.x[2])
        I_K = np.eye(3) - K
        self.P = I_K @ self.P @ I_K.T + K @ R @ K.T             # Joseph form: keeps P symmetric positive
        return True
