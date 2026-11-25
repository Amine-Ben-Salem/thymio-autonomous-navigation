"""Settings of the local navigation, made for OUR obstacle: a 3D-printed cylinder.

All the physical obstacles of the project are the same cylinder (3 printed copies): radius 65 mm,
height 45 mm, light matte plastic (it reflects the infrared of the proximity sensors well). Knowing its
shape, the robot does not need to explore around it: it drives a circle around it (local_navigator.py).

Units: mm, rad, s. Sensor readings are raw prox.horizontal values (0 = nothing, ~1000 = 11 cm, ~4500 =
touching). Speeds are Thymio motor units (x 0.35 = mm/s).
The values were tuned in the simulator (simulation.py, test_local_navigation.py). Check them on the robot
with notebooks/local_navigation_test.ipynb (section 4 measures the readings on the cylinder).
"""
import math

# --- The obstacle and the robot ------------------------------------------------------------------------
OBSTACLE_RADIUS = 65.0      # mm, the printed cylinder
ROBOT_HALF_WIDTH = 56.0     # mm, the Thymio is 112 mm wide, wheel axle in the middle
SPEED_FACTOR = 0.35         # mm/s per Thymio speed unit  } calibration of the robot, only used when no
WHEELBASE = 94.6            # mm between the wheels       } pose is given (robot tested alone)

# --- 1. Detect the cylinder ------------------------------------------------------------------------------
# Start when a front sensor (0 left, 1, 2 front, 3, 4 right) reads more than its threshold. 2400 ~ 60 mm in
# front of the robot: far enough to turn on the spot without touching it (the front of the robot sweeps
# 80 mm around the wheel axle), close enough not to start for a cylinder it would pass beside. The outer
# sensors look 40 deg to the side: they only start the avoidance for a cylinder really close.
DETECT_THRESHOLDS = (3000, 2400, 2400, 2400, 3000)
EXIT_THRESHOLD = 1000       # front sensors all below this: nothing in front (a reading is 0 or >= ~1000)

# --- 2. Turn on the spot, away from it ---------------------------------------------------------------------
# Turn until the robot points along the tangent to the circle of step 3 (head-on: about 40 deg).
PIVOT_SPEED = 120           # wheel speeds +120 / -120 (also for the last turn, step 5)
PIVOT_TOLERANCE = math.radians(5)   # stop turning this much before the tangent (and before the start heading)

# --- 3. Go around it: straight onto a circle, along it -----------------------------------------------------------
# Circle followed by the wheel axle, around the centre of the cylinder. ORBIT_GAP is the planned gap between
# the side of the robot and the cylinder: ORBIT_RADIUS = 65 + 56 + ORBIT_GAP. Smaller = tighter (the robot
# moves away from its path by about ORBIT_RADIUS at most), but every error of the pose or of the position
# estimated for the cylinder eats into the gap. Simulation at these speeds (7 scenarios x 3 seeds, pose noise
# 5 mm / 1.7 deg, sensor noise 60): gap 10 -> smallest gap seen 1 mm, 15 -> 4 mm (median 10), 20 -> 10 mm;
# with strong noise (10 mm / 2.9 deg) 10 touches the cylinder, 15 keeps 2.7 mm.
# To tune on the robot: lower it 5 mm at a time while the robot never touches the cylinder. Never below 0
# (the wheels then touch it by design). The circle cannot be smaller than 65 + 56 = 121 mm anyway.
ORBIT_GAP = 15.0            # mm
ORBIT_RADIUS = OBSTACLE_RADIUS + ROBOT_HALF_WIDTH + ORBIT_GAP   # 136 mm
ORBIT_SPEED = 150           # forward speed onto and on the circle, and back to the line (~53 mm/s)
K_RADIUS = 0.02             # rad of steering per mm of radius error, close to the circle (too far: towards it)
K_HEADING = 150.0           # wheel speed difference per rad of heading error
MAX_TURN = 90               # limit of the steering (half the wheel speed difference)
# Safety: while going around, a front sensor reading more than this means the circle is too tight (the
# cylinder is not exactly where it was estimated): the circle is widened by WIDEN_STEP, MAX_WIDEN in all.
TOO_CLOSE = 4300            # ~13 mm (on a correct circle with a 10 mm gap, the outer sensor reads ~3800)
WIDEN_STEP = 10.0           # mm
MAX_WIDEN = 30.0            # mm

# --- 4. Back to the line, 5. along it ----------------------------------------------------------------------------
# The line to come back to goes from where the cylinder was seen to the waypoint (the global path). The robot
# leaves the circle when it has turned past its original direction by the angle it turned away in step 2 (the
# tangent back to the line, by symmetry) AND at least by RETURN_ANGLE: steeper, so it meets the line sooner
# (head-on: 136 / sin(60 deg) = 157 mm behind the centre instead of ~205; forward travel 349 mm instead of 398 in
# simulation, same time: the last turn is larger). It also leaves the circle if it reaches the line on it. Then it
# drives straight to the line (at least at MIN_APPROACH, never parallel), and only behind the cylinder: closer
# than BACK_TOLERANCE to the line, it turns on the spot to the direction of the line.
RETURN_ANGLE = math.radians(60)
MIN_APPROACH = math.radians(20)
BACK_TOLERANCE = 15.0       # mm
MAX_AROUND_TIME = 60.0      # s, safety: give up and let the FSM replan (whole avoidance)
# A waypoint closer than this to the centre of the cylinder cannot be reached (the wheel axle cannot get there):
# when the avoidance ends, it is reported as target_blocked (the FSM then replans instead of resuming the path).
BLOCKED_TARGET_DIST = OBSTACLE_RADIUS + ROBOT_HALF_WIDTH + 10.0   # 131 mm

# --- 6. Kidnapping: the robot is picked up -------------------------------------------------------------------
# prox.ground.delta (2 values): light reflected by the surface under the robot, 0..1023. High on the floor,
# about 0 in the air. TODO measure on the arena (test notebook, section 5b): the threshold must be below the
# readings on the black obstacles and markers, and above the readings in the air.
GROUND_THRESHOLD = 50       # both ground sensors below this: no floor under the robot
LIFTED_TIME = 0.2           # s without floor before kidnapping_detected (ignores a bump)
ON_FLOOR_TIME = 1.0         # s back on the floor before kidnapping_finished (time for the camera to see it)

DEFAULT_DT = 0.1            # s, when step() gets no dt (prox.horizontal is updated at 10 Hz)
