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
# 6 A3 sheets (297 x 420 mm), PORTRAIT, taped in 3 columns x 2 rows: paper 891 x 840 mm,
# nearly square (x along the 3 sheets, i.e. from marker 0 to marker 1). Before (until
# 23 Nov): landscape, 3 x 2, paper 1260 x 594 mm.
# The arena is the rectangle between the OUTER corners of the 4 corner markers. These
# sit PAPER_MARGIN_MM in from the paper corners: ArUco needs a white border all round
# the black square, so a marker must not touch the table. Once the sheets are taped,
# measure the outer-corner distances with a tape (overlaps change them) and update.
#
# Printed size. docs/markers_A4.pdf draws the markers at the *_DRAWN_MM sizes below, but
# our sheet came out of the printer at 96 % (its 100 mm scale bar measures 96 mm) and was
# not reprinted, so every printed length is PRINT_SCALE x the drawn one. The vision uses
# the printed sizes (*_MM = PRINT_SCALE x *_DRAWN_MM). After a reprint at 100 %: set 1.0.
PRINT_SCALE = 0.96
PAPER_MARGIN_DRAWN_MM = 10.0
CORNER_SIZE_DRAWN_MM = 40.0
ROBOT_SIZE_DRAWN_MM = 50.0   # a bit larger: the heading comes from this marker alone
GOAL_SIZE_DRAWN_MM = 40.0

PAPER_MARGIN_MM = PRINT_SCALE * PAPER_MARGIN_DRAWN_MM   # 9.6 mm
SHEETS_X, SHEETS_Y = 3, 2                      # sheets along x and along y
SHEET_X_MM, SHEET_Y_MM = 297.0, 420.0          # one A3 sheet, portrait: short edge along x
ARENA_W_MM = SHEETS_X * SHEET_X_MM - 2 * PAPER_MARGIN_MM   # 871.8 mm -> x
ARENA_H_MM = SHEETS_Y * SHEET_Y_MM - 2 * PAPER_MARGIN_MM   # 820.8 mm -> y
# Full A0-sized arena with the same markers (config.use_a0()): outer-corner distances.
A0_W_MM, A0_H_MM = 1189.0, 841.0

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

# Side of the black square AS PRINTED (see PRINT_SCALE; check one with a ruler).
# At ~1 m the camera sees ~1.4 px/mm, so a 38 mm marker is ~54 px (~9 px per cell).
CORNER_SIZE_MM = PRINT_SCALE * CORNER_SIZE_DRAWN_MM   # 38.4 mm
ROBOT_SIZE_MM = PRINT_SCALE * ROBOT_SIZE_DRAWN_MM     # 48.0 mm
GOAL_SIZE_MM = PRINT_SCALE * GOAL_SIZE_DRAWN_MM       # 38.4 mm

# Height of the marker surface above the paper (measure on the real robot).
ROBOT_MARKER_HEIGHT_MM = 60.0
GOAL_MARKER_HEIGHT_MM = 0.0

# Offset from the robot-marker centre to the wheel-axle midpoint, in the robot
# frame (forward, left), mm. Measure it (spin on the spot) and update.
MARKER_TO_AXLE_MM = np.array([0.0, 0.0])

# --------------------------------------------------------------------------- camera
CAMERA_INDEX = 1          # AUKEY USB webcam (the laptop's own camera is 0); list them with webcam_check.py --list
FRAME_W, FRAME_H = 1920, 1080
# Back-end and format used to open the camera (src/vision/camera.py): "auto" (DirectShow on Windows:
# 0.6 s instead of 55 s with Media Foundation for the AUKEY, 24 Nov; AVFoundation on a Mac), "msmf",
# "dshow" or "any". MJPG: most USB webcams give 1080p at 30 fps only
# in MJPG. `python notebooks/webcam_check.py --camera N` measures each combination (opening time, fps).
CAMERA_BACKEND = "auto"
CAMERA_MJPG = True
# Horizontal field of view, used only to estimate the camera position for the
# height (parallax) correction. AUKEY Stream Series PC-W1 (box: 1920x1080 30 fps MJPEG,
# fixed focus 0.5-3 m, field of view >= 75 deg). Webcam FOVs are given on the diagonal:
# tan(h/2) = tan(75/2) * 16 / sqrt(16^2 + 9^2)  ->  h = 67.5 deg horizontal, 41.2 deg
# vertical. Measured on the set-up (23 Nov, webcam_check.py --fov 1120): camera 1120 mm above
# the paper (tape), estimated 1099 mm with 67.5 deg -> 66.5 deg, close to the box value.
# With ~41 deg vertical, the 840 mm paper depth needs the camera >= 1.15 m high: ~1.3 m.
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
# Before (largest radius): 80 + 15 = 95 mm, i.e. 190 mm needed between two obstacles.
ROBOT_RADIUS_MM = 55.0
SAFETY_MARGIN_MM = 25.0
# Arena edges: the path keeps the wheel-axle midpoint ROBOT_RADIUS_MM + EDGE_MARGIN_MM = 55 mm in from
# the edges, so the robot may run along the edge but not drive over it. Before (23 Nov, on the robot), only
# the waypoints had to be inside the arena: next to an obstacle close to the edge, the path ran along
# the edge and half of the robot was off the arena. No extra margin: an edge is not a collision, and a
# margin of 10 mm took too much room on the small arena.
EDGE_MARGIN_MM = 0.0
ARC_STEP_DEG = 30.0           # grown corners: one tangent edge per 30 deg of arc


# =========================================================================== iPad test
# Everything above is for the real A3 arena. use_ipad_test() switches all the
# settings to the small arena shown by notebooks/ipad_test_arena.html, so the
# whole pipeline can be tested without printing anything; use_default() switches back.
# Lengths on the iPad are "page mm" (1 CSS px = 25.4/132 mm, close to real mm on
# most iPads). The page and the vision use the same unit, so the comparison holds
# even if it is not exactly a real mm.
IPAD_CORNER_SIZE_MM = 24.0
IPAD_ROBOT_SIZE_MM = 20.0
IPAD_GOAL_SIZE_MM = 20.0

_DEFAULT_SETTINGS = {k: v for k, v in dict(globals()).items() if k.isupper()}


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


def use_arena(width_mm, height_mm):
    """Arena of another size with the same printed markers (e.g. a test rectangle on a table):
    width/height = distances between the OUTER corners of the corner markers (0 -> 1 and
    0 -> 3), measured. Only the corner positions change; everything else keeps its setting.
    Use the obstacle map only if the whole rectangle is white paper."""
    w, h = float(width_mm), float(height_mm)
    globals().update(ARENA_W_MM=w, ARENA_H_MM=h, CORNER_IDS=_corners(w, h))


def use_a0():
    """A0-sized arena (1189 x 841 mm between the outer corners) with the same markers."""
    use_arena(A0_W_MM, A0_H_MM)


def use_default():
    """Back to the settings of this file (the real A3 arena), e.g. after use_ipad_test() or use_arena()."""
    globals().update({k: (v.copy() if hasattr(v, "copy") else v) for k, v in _DEFAULT_SETTINGS.items()})
