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
# 6 A3 sheets (420 x 297 mm), landscape, taped in 2 rows x 3 columns: paper 1260 x 594 mm.
# The arena is the rectangle between the OUTER corners of the 4 corner markers. These
# sit PAPER_MARGIN_MM in from the paper corners: ArUco needs a white border all round
# the black square, so a marker must not touch the table. Once the sheets are taped,
# measure the outer-corner distances with a tape (overlaps change them) and update.
PAPER_MARGIN_MM = 10.0
ARENA_W_MM = 3 * 420.0 - 2 * PAPER_MARGIN_MM   # 1240 mm, long edge  -> x
ARENA_H_MM = 2 * 297.0 - 2 * PAPER_MARGIN_MM   # 574 mm,  short edge -> y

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

# Side of the black square (measure the printed markers with a ruler and update).
# At ~1 m the camera sees ~1.4 px/mm, so a 40 mm marker is ~55 px (~9 px per cell).
CORNER_SIZE_MM = 40.0
ROBOT_SIZE_MM = 50.0   # a bit larger: the heading comes from this marker alone
GOAL_SIZE_MM = 40.0

# Height of the marker surface above the paper (measure on the real robot).
ROBOT_MARKER_HEIGHT_MM = 50.0
GOAL_MARKER_HEIGHT_MM = 0.0

# Offset from the robot-marker centre to the wheel-axle midpoint, in the robot
# frame (forward, left), mm. Measure it (spin on the spot) and update.
MARKER_TO_AXLE_MM = np.array([0.0, 0.0])

# --------------------------------------------------------------------------- camera
CAMERA_INDEX = 0          # iPhone (Continuity Camera) is often 0 or 1 on a Mac
FRAME_W, FRAME_H = 1920, 1080
# Horizontal field of view, used only to estimate the camera position for the
# height (parallax) correction. iPhone 15 main camera ~ 26 mm equiv. -> ~69 deg.
HFOV_DEG = 69.0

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
# visibility graph (graph.py). Radius = largest distance from the wheel-axle
# midpoint (the pose) to the outline of the robot: measure it on the Thymio.
ROBOT_RADIUS_MM = 80.0
SAFETY_MARGIN_MM = 15.0
ARC_STEP_DEG = 30.0           # grown corners: one tangent edge per 30 deg of arc


# =========================================================================== iPad test
# Everything above is for the real A3 arena. use_ipad_test() switches all the
# settings to the small arena shown by notebooks/ipad_test_arena.html, so the
# whole pipeline can be tested without printing anything; use_arena() switches back.
# Lengths on the iPad are "page mm" (1 CSS px = 25.4/132 mm, close to real mm on
# most iPads). The page and the vision use the same unit, so the comparison holds
# even if it is not exactly a real mm.
IPAD_CORNER_SIZE_MM = 24.0
IPAD_ROBOT_SIZE_MM = 20.0
IPAD_GOAL_SIZE_MM = 20.0

_ARENA_SETTINGS = {k: v for k, v in dict(globals()).items() if k.isupper()}


def use_ipad_test(width_mm, height_mm):
    """Settings for the iPad arena: width/height = distance between the OUTER corners of
    the corner markers, as printed on the page. The robot marker is flat on the screen."""
    g = globals()
    g.update(
        ARENA_W_MM=float(width_mm), ARENA_H_MM=float(height_mm), PAPER_MARGIN_MM=5.0,
        CORNER_IDS=_corners(float(width_mm), float(height_mm)),
        CORNER_SIZE_MM=IPAD_CORNER_SIZE_MM, ROBOT_SIZE_MM=IPAD_ROBOT_SIZE_MM, GOAL_SIZE_MM=IPAD_GOAL_SIZE_MM,
        ROBOT_MARKER_HEIGHT_MM=0.0, GOAL_MARKER_HEIGHT_MM=0.0, MARKER_TO_AXLE_MM=np.array([0.0, 0.0]),
        ARENA_MARGIN_MM=5.0, CAMERA_MOVED_MM=2.0,
        # map building, scaled to obstacles of ~3 cm
        MAP_PX_PER_MM=4.0, ILLUM_BLUR_MM=61, MORPH_KERNEL_MM=2, MIN_OBSTACLE_AREA_MM2=60.0,
        # A screen's black, filmed by a camera, is only 35-45 % darker than its white
        # (reflections, exposure), and a screen has no shadows: allow up to 60 %.
        MAX_OBSTACLE_RATIO=0.60,
        SIMPLIFY_MM=0.8, BORDER_IGNORE_MM=2.0, MARKER_MASK_MARGIN_MM=4.0,
        # graph: a robot the size of the robot marker
        ROBOT_RADIUS_MM=15.0, SAFETY_MARGIN_MM=3.0,
    )


def use_arena():
    """Back to the real A3 arena (the default)."""
    globals().update({k: (v.copy() if hasattr(v, "copy") else v) for k, v in _ARENA_SETTINGS.items()})
