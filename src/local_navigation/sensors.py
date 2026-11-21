"""Thymio horizontal proximity sensors: geometry and an approximate reading <-> distance model.

`prox.horizontal` has 7 values:
    0 front-left (looks ~40° left)   1 front-left-centre   2 front   3 front-right-centre
    4 front-right (~40° right)       5 back-left            6 back-right
Higher value = closer obstacle. Updated at 10 Hz (Thymio event `prox`). From the course tutorial
("Control your Thymio in Python"): the value is either 0 (nothing in the field of view) or between
~1000 (far away, ~10-12 cm) and 4000+ (very close). There is no reading between 0 and ~1000: the sensor
jumps from 0 to ~1000 when the obstacle comes into range. The range depends on the surface colour.

The geometry and the table below are approximations used by the simulator and for documentation.
TODO (real robot): measure the table with notebooks/local_navigation_test.ipynb (section 4: the demo
obstacle at 1, 2, ... 13 cm from the front sensor) and replace PROX_TABLE.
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

# Approximate reading as a function of the distance from the sensor (white obstacle).
PROX_TABLE_MM = np.array([0, 10, 20, 30, 50, 70, 90, 110, 120], dtype=float)
PROX_TABLE_VAL = np.array([4500, 4400, 4050, 3600, 2750, 2000, 1400, 1000, 0], dtype=float)
PROX_MIN_READING = 1000.0   # smallest non-zero reading: below it the sensor gives 0 (see above)
MAX_RANGE_MM = float(PROX_TABLE_MM[-1])


def distance_to_prox(d_mm):
    """Reading of a sensor whose obstacle is d_mm away (inf = nothing): 0, or PROX_MIN_READING..4500."""
    v = np.interp(d_mm, PROX_TABLE_MM, PROX_TABLE_VAL, right=0.0)
    return np.where(v < PROX_MIN_READING, 0.0, v)


def prox_to_distance(value):
    """Inverse of distance_to_prox. inf when the sensor sees nothing."""
    value = np.asarray(value, dtype=float)
    d = np.interp(value, PROX_TABLE_VAL[::-1], PROX_TABLE_MM[::-1])
    return np.where(value <= 0, np.inf, d)


def as_prox_array(prox):
    """Validate a prox.horizontal reading (list/tuple/array of 7 numbers)."""
    p = np.asarray(prox, dtype=float).reshape(-1)
    if p.size != N_SENSORS:
        raise ValueError(f"prox.horizontal must have {N_SENSORS} values, got {p.size}")
    return p


def mirror(prox):
    """Readings of the left/right mirrored robot: the same obstacle seen on the other side."""
    p = as_prox_array(prox)
    return p[[4, 3, 2, 1, 0, 6, 5]]
