"""Thymio horizontal proximity sensors: geometry and an approximate reading <-> distance model.

`prox.horizontal` has 7 values:
    0 front-left (looks ~40° left)   1 front-left-centre   2 front   3 front-right-centre
    4 front-right (~40° right)       5 back-left            6 back-right
Higher value = closer obstacle. Updated at 10 Hz (Thymio event `prox`). From the course tutorial
("Control your Thymio in Python"): the value is either 0 (nothing in the field of view) or above a
minimum: the sensor jumps from 0 to that minimum when the obstacle comes into range. On our robot and object
(table below): 0 beyond ~70 mm, then ~1670 (70 mm) to ~5070 (touching).

The sensor geometry is approximate. The table was measured on the robot with the front sensor (2) on 26 Nov
(measure it again on another object: the centre of the object is placed from these distances, so the gaps
kept around it depend on this table). The simulator uses the same table.
"""
import numpy as np

N_SENSORS = 7
FRONT = slice(0, 5)

# Sensor poses in the robot frame: x forward, y left, origin at the wheel-axle midpoint (the pose
# given by vision/filtering), angle of the sensing direction. mm, rad.
SENSOR_POSES = np.array([
    [59.0, 44.0, np.radians(40)],
    [75.0, 24.0, np.radians(18)],
    [80.0, 0.0, 0.0],
    [75.0, -24.0, np.radians(-18)],
    [59.0, -44.0, np.radians(-40)],
    [-28.0, 30.0, np.pi],
    [-28.0, -30.0, np.pi],
])

# Body approximated by a disc (used by the simulator to detect collisions).
BODY_CENTER_X = 22.0   # mm ahead of the wheel axle
BODY_RADIUS = 58.0     # mm

# Reading as a function of the distance from the sensor (measured, see above). The last pair only says that
# the reading drops to 0 just beyond the last measured distance.
# Front sensors of Baptiste's robot (27 Nov). Before: [5070, 5050, 4920, 4245, 2965, 1670].
PROX_TABLE_MM = np.array([0, 10, 20, 30, 50, 70, 71], dtype=float)
PROX_TABLE_VAL = np.array([4440, 4435, 4385, 3820, 2890, 2290, 0], dtype=float)
PROX_MIN_READING = 2290.0   # smallest non-zero reading: below it the sensor gives 0 (see above)
MAX_RANGE_MM = float(PROX_TABLE_MM[-1])

def distance_to_prox(d_mm):
    """Reading of a sensor whose obstacle is d_mm away (inf = nothing): 0, or PROX_MIN_READING..5070."""
    v = np.interp(d_mm, PROX_TABLE_MM, PROX_TABLE_VAL, right=0.0)
    return np.where(v < PROX_MIN_READING, 0.0, v)


def prox_to_distance(value):
    """Inverse of distance_to_prox. inf when the sensor sees nothing."""
    value = np.asarray(value, dtype=float)
    d = np.interp(value, PROX_TABLE_VAL[::-1], PROX_TABLE_MM[::-1])
    return np.where(value <= 0, np.inf, d)


def reading(distance_mm):
    """The reading that goes with a distance (mm): used for the detection thresholds."""
    return float(np.interp(distance_mm, PROX_TABLE_MM[:-1], PROX_TABLE_VAL[:-1]))
