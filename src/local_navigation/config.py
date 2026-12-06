r"""Settings of the local navigation, made for our obstacle: a cylinder of 65 mm diameter.
Units: mm, rad, s; sensor readings are raw prox.horizontal values; speeds in Thymio units (x 0.35 = mm/s).

The path around the object (head-on case; method and drawing: src/local_navigation/README.md):

        C ------------ a ------------ O ------------ a ------------ Q        (the robot's line)
          \ alpha                                           alpha /
         x  \                                                   /  x
              P1 ---------------------- 2y ------------------- P2

    C: where the robot turns (front of the robot Z from the object), O: centre of the object.
    a = front + Z + radius, the sidestep h = radius + SIDE_GAP + half width,
    x = h / sin(ALPHA), y = a - x cos(ALPHA).
"""
import math

OBSTACLE_RADIUS = 32.5      # our object: 65 mm diameter
ROBOT_HALF_WIDTH = 56.0     # the Thymio is 112 mm wide
ROBOT_FRONT = 80.0          # from the middle of the wheel axle to the front of the robot
SPEED_FACTOR = 0.35         # mm/s per Thymio speed unit  } only used when step() gets no pose (robot tested
WHEELBASE = 94.6            # mm between the wheels       } alone, its own dead reckoning)

# --- The path (change Z, ALPHA, SIDE_GAP: X and Y follow) -------------------------------------------------
Z = 30.0                    # z: gap between the front of the robot and the object when it starts turning
ALPHA = math.radians(70)    # alpha: first turn, away from the object
SIDE_GAP = 10.0             # gap between the robot's side and the object while it drives past it (2y)
SIDESTEP = OBSTACLE_RADIUS + SIDE_GAP + ROBOT_HALF_WIDTH        # h = 98.5 mm
X = SIDESTEP / math.sin(ALPHA)                                    # x = 104.8 mm (head-on)
# y: distance driven along the object PAST its centre (P2 is y beyond the centre, as in the drawing). Head-on
# with Y_FACTOR = 1, the path is symmetric about the object (y before the centre = y after it). Smaller: the
# robot turns back towards the path sooner. Simulation (Z 30, SIDE_GAP 10, object up to 3 cm off the path):
# 0.7 leaves ~9 mm to the object, 0.6 ~4 mm, 0.5 touches it while turning back; the simulator's body has no
# rear corners, so keep a margin on the robot.
Y_FACTOR = 0.7
Y = (ROBOT_FRONT + Z + OBSTACLE_RADIUS - X * math.cos(ALPHA)) * Y_FACTOR    # 74.7 mm (106.6 x 0.7)
# When the object is not straight ahead, the robot computes its own x and y from where the object is
# (local_navigator.py, plan()): same shape, a smaller or larger sidestep.

# --- Detection -------------------------------------------------------------------------------------------
# The robot keeps moving after a reading crosses the threshold (the readings arrive late, main.py's loop runs
# at ~4 Hz, and it brakes): it detects the object at Z + BRAKING, and turns about Z from it. The same for the outer sensors (0 and 4, 40 deg to the
# side): with only Z there, an object ~8 cm beside the path was touched before they reacted (simulation).
BRAKING = 35.0
DETECT_DISTANCES = (Z + BRAKING,) * 5   # mm, sensors 0 (left) .. 4 (right)

# --- Moves -------------------------------------------------------------------------------------------------
TURN_SPEED = 80            # turn on the spot: wheels +80 / -80 at most
# Slower near the target angle: main.py's loop runs at ~4 Hz, and at full speed the robot turns 8.5 deg between two
# steps, more than the +-3 deg window: it overshot and turned back and forth (seen on the robot). The speed is
# K_TURN x the angle left (rad), between TURN_MIN_SPEED and TURN_SPEED: full speed above ~15 deg, then slower.
K_TURN = 300.0             # wheel speed per rad left to turn
TURN_MIN_SPEED = 25        # slowest turn: 2.7 deg per step at 4 Hz, inside the +-3 deg window
TURN_TOLERANCE = math.radians(3)
FORWARD_SPEED = 90         # straight legs
K_HEADING = 150.0           # small steering towards the point while going straight
MAX_TURN = 60
POINT_TOLERANCE = 10.0      # mm: point reached
MAX_TIME = 60.0             # s, give up and let the FSM replan
# While going around, end the avoidance when a sensor sees something far from the object's centre (another
# object in front). Off: our obstacles are all the same cylinder, placed with room around them, and on the
# robot (27 Nov) the first estimate of the centre was ~4 cm off: the same cylinder was taken for another
# object during the first turn, the avoidance stopped and started again from a turned pose.
CHECK_OTHER_OBJECTS = False
# A waypoint closer than this to the centre of the object cannot be reached (the wheel axle cannot get there):
# when the avoidance ends, it is reported as target_blocked. Only the simulator (skips that waypoint) and the
# logs use it: the FSM always replans after an avoidance.
BLOCKED_TARGET_DIST = OBSTACLE_RADIUS + ROBOT_HALF_WIDTH + 10.0  # 98.5 mm

# --- Kidnapping: prox.ground.delta is high on the floor and ~0 in the air (measure on the arena: the
#     threshold must be below the readings on the black paper and above the readings in the air).
GROUND_THRESHOLD = 50
LIFTED_TIME = 0.2           # s without floor: picked up
ON_FLOOR_TIME = 1.0         # s back on the floor: put down (time for the camera to see it again)

DEFAULT_DT = 0.1            # s, when step() gets no dt (prox.horizontal is updated at 10 Hz)
