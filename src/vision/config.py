"""Vision settings, all in one place.

Conventions shared with the rest of the project:
    * lengths in mm, angles in rad, theta wrapped to (-pi, pi]
    * origin = bottom-left corner of the arena = OUTER corner of corner marker 0
    * x to the right (long edge), y up (short edge), z up out of the paper
    * theta = 0 when the robot faces +x, positive counter-clockwise
    * the robot pose is the midpoint between the two wheels
"""

import numpy as np

# --------------------------------------------------------------------------- arena
# 6 A3 sheets (297 x 420 mm), portrait, taped in 3 columns x 2 rows: paper 891 x 840 mm
# (x along the 3 sheets, from marker 0 to marker 1).
# The arena is the rectangle between the OUTER corners of the 4 corner markers. These
# sit PAPER_MARGIN_MM in from the paper corners: ArUco needs a white border all round
# the black square, so a marker must not touch the table.
PAPER_MARGIN_MM = 9.6        # white border of the corner pieces, measured
ARENA_W_MM = 871.8           # x: 3 x 297 - 2 x 9.6
ARENA_H_MM = 820.8           # y: 2 x 420 - 2 x 9.6

# --------------------------------------------------------------------------- markers
ARUCO_DICT = "DICT_4X4_50"


def _corners(w, h):
    """Arena corners. Each one is the OUTER corner of a corner marker's black square;
    the square itself lies inside the arena (geometry.corner_marker_world). The
    markers can be laid in any rotation."""
    return {
        0: (0.0, 0.0),   # bottom-left  = origin
        1: (w, 0.0),     # bottom-right
        2: (w, h),       # top-right
        3: (0.0, h),     # top-left
    }


CORNER_IDS = _corners(ARENA_W_MM, ARENA_H_MM)
ROBOT_ID = 4
GOAL_ID = 5

# Side of the black square, measured with a ruler on our markers (measure again after a reprint).
CORNER_SIZE_MM = 38.4
ROBOT_SIZE_MM = 48.0         # a bit larger: the heading comes from this marker alone
GOAL_SIZE_MM = 38.4

# Height of the marker surface above the paper, measured on the robot.
ROBOT_MARKER_HEIGHT_MM = 60.0
GOAL_MARKER_HEIGHT_MM = 0.0

# Offset from the robot-marker centre to the wheel-axle midpoint, in the robot frame
# (forward, left), mm. Measured from 10 turns on the spot: (-1.3 +- 0.3, +0.7 +- 1.1) mm,
# below the accuracy of the camera, so it is left at 0 on purpose.
MARKER_TO_AXLE_MM = np.array([0.0, 0.0])

# --------------------------------------------------------------------------- camera
CAMERA_INDEX = 1          # AUKEY USB webcam (the laptop's own camera is 0); list them with webcam_check.py --list
FRAME_W, FRAME_H = 1920, 1080
# Back-end used to open the camera: "auto" (DirectShow on Windows, AVFoundation on a Mac), "msmf",
# "dshow", "avfoundation", "v4l2" or "any". MJPG: most USB webcams give 1080p at 30 fps only in MJPG.
# Why, and the measurements: camera.py. `python notebooks/webcam_check.py --camera N` compares them.
CAMERA_BACKEND = "auto"
CAMERA_MJPG = True
# Horizontal field of view, used only to estimate the camera position for the height
# (parallax) correction. Measured on the set-up (webcam_check.py --fov, camera 1120 mm above
# the paper): 66.5 deg. The box of the AUKEY PC-W1 gives >= 75 deg on the diagonal, i.e.
# 67.5 deg horizontal.
HFOV_DEG = 66.5

# --------------------------------------------------------------------------- pose checks
# A detection is rejected (pose = None) if the marker, once mapped to mm,
# does not look like a square of the expected size (blur, partial occlusion).
SIZE_TOLERANCE = 0.15        # +-15 % on each side length
SQUARENESS_TOLERANCE = 0.15  # |diag1 - diag2| / mean diag
ARENA_MARGIN_MM = 30.0       # pose must lie inside the arena (+ this margin)
# If a corner marker is hidden, the last mapping is reused only if the visible
# corner markers still map to within this distance of their known positions.
CAMERA_MOVED_MM = 10.0

# --------------------------------------------------------------------------- map building
MAP_PX_PER_MM = 1.0          # resolution of the top-view image used for the map
ILLUM_BLUR_MM = 201          # window of the background estimate; larger than any obstacle
MORPH_KERNEL_MM = 7          # closing kernel
MAX_OBSTACLE_RATIO = 0.35    # obstacle = darker than 35 % of the local paper brightness
MIN_OBSTACLE_AREA_MM2 = 1500.0
SIMPLIFY_MM = 3.0            # max inward error when merging the hull's tiny edges
BORDER_IGNORE_MM = 10.0      # band along the arena edge ignored
MARKER_MASK_MARGIN_MM = 12.0  # band erased around the corner markers (also hides the cut edge)

# --------------------------------------------------------------------------- global-navigation graph
# Obstacles are grown by ROBOT_RADIUS_MM + SAFETY_MARGIN_MM before building the
# visibility graph (graph.py): 55 + 25 = 80 mm, decided with the team.
# - ROBOT_RADIUS_MM is the HALF-WIDTH of the Thymio (~110 mm wide), not its largest
#   radius: enough while the robot drives along a path segment.
# - It holds while motion control turns in forward arcs (see src/motion_control). It
#   turns in place only when the target is more than 60 deg off its heading (start,
#   after an avoidance or a replan). The pose is the wheel-axle midpoint, 80 mm behind
#   the front: the front corners are ~97 mm from it, so a turn in place needs about
#   110 mm free (97 + margin), more than this growth gives near a waypoint.
#   In simulation with a rectangular body, the corners came within 1 mm of an obstacle
#   in tight turns with 80 mm; with a margin of 35 (90 mm) they stayed > 30 mm away.
# - The margin covers the camera error, the path-following error of motion control and
#   the drift of the filter while the camera does not see the robot (1-2 cm).
ROBOT_RADIUS_MM = 55.0
SAFETY_MARGIN_MM = 25.0
# Arena edges: the path keeps the wheel-axle midpoint ROBOT_RADIUS_MM + EDGE_MARGIN_MM = 55 mm in from
# the edges, so the robot may run along an edge but not drive over it (with only the waypoints inside
# the arena, a path along the edge left half of the robot off the arena). No extra margin: an edge is
# not a collision, and a margin of 10 mm took too much room on the small arena.
EDGE_MARGIN_MM = 0.0
ARC_STEP_DEG = 30.0           # grown corners: one tangent edge per 30 deg of arc


_DEFAULT_SETTINGS = {k: v for k, v in dict(globals()).items() if k.isupper()}


def use_arena(width_mm, height_mm):
    """Arena of another size with the same printed markers (e.g. a test rectangle on a table):
    width/height = distances between the OUTER corners of the corner markers (0 -> 1 and
    0 -> 3), measured. Only the corner positions change; everything else keeps its setting.
    Use the obstacle map only if the whole rectangle is white paper."""
    w, h = float(width_mm), float(height_mm)
    globals().update(ARENA_W_MM=w, ARENA_H_MM=h, CORNER_IDS=_corners(w, h))


def use_default():
    """Back to the settings of this file (the real A3 arena), e.g. after use_arena()."""
    globals().update({k: (v.copy() if hasattr(v, "copy") else v) for k, v in _DEFAULT_SETTINGS.items()})
