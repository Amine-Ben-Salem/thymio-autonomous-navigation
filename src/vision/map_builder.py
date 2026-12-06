"""Static obstacle map, built ONCE from one frame (robot and goal off the arena).

Pipeline:
  1. warp the image to a top view of the arena, 1 px = 1 / MAP_PX_PER_MM mm;
  2. grayscale: obstacles are black and the paper is white, so they differ in
     brightness, not in hue. Colour is not needed.
  3. lighting normalisation: divide by an estimate of the local paper
     brightness (max-filter larger than any obstacle, then blur). A shadow
     darkens paper and obstacle alike, so the ratio stays ~1 on paper and
     ~0 on obstacles;
  4. Otsu threshold: picks the threshold that best separates the two classes
     of the (now bimodal) histogram, capped at 35 % of the paper brightness so
     that the edge of a shadow is never taken for an obstacle;
  5. closing: fills small holes and cracks. No opening: it would shave sharp
     corners off (a 30 deg tip loses ~9 mm), making obstacles look SMALLER
     than they are; isolated speckles are removed by the area filter instead;
  6. erase the corner markers (known positions, inside the arena, plus a
     band that also hides the edge of the cut-out marker) and a thin band
     along the arena edge;
  7. contours -> drop small blobs -> convex hull of each obstacle (our
     obstacles are convex, so the hull contains the whole shape), then merge
     the hull's tiny edges with approxPolyDP; this can cut inwards by at most
     SIMPLIFY_MM = 3 mm.
Obstacles are returned as raw hulls, not grown by the robot size: graph.py
grows them when it builds the visibility graph for global navigation.
"""

import json
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config
from .geometry import ArenaFrame, corner_marker_world, signed_area


@dataclass
class Map:
    width_mm: float
    height_mm: float
    obstacles: list                    # list of (N, 2) arrays, mm, counter-clockwise
    debug: dict = field(default_factory=dict, repr=False)  # intermediate images


def _odd(n):
    n = int(round(n))
    return n if n % 2 == 1 else n + 1


def world_to_topview():
    """Matrix taking world mm (y up) to top-view pixels (row down)."""
    s = config.MAP_PX_PER_MM
    return np.array([[s, 0.0, 0.0], [0.0, -s, config.ARENA_H_MM * s], [0.0, 0.0, 1.0]])


def topview(frame_bgr, arena: ArenaFrame):
    s = config.MAP_PX_PER_MM
    W = int(round(config.ARENA_W_MM * s))
    Hh = int(round(config.ARENA_H_MM * s))
    M = world_to_topview() @ arena.H_img2world
    return cv2.warpPerspective(frame_bgr, M, (W, Hh), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def build_map(frame_bgr, arena: ArenaFrame, detections=None):
    s = config.MAP_PX_PER_MM
    top = topview(frame_bgr, arena)
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Background = local paper brightness. Max-filter first (a window larger than
    # the obstacles) so the black obstacles do not darken the estimate, then blur.
    k_bg = cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(config.ILLUM_BLUR_MM * s),) * 2)
    background = cv2.GaussianBlur(cv2.dilate(gray, k_bg), (0, 0), sigmaX=config.ILLUM_BLUR_MM * s / 3.0)
    norm = np.clip(gray / np.maximum(background, 1.0) * 255.0, 0, 255).astype(np.uint8)

    otsu_t, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Cap: black cardboard reflects < ~15 % of the paper's light, a shadow rarely
    # removes more than ~50 %, so a pixel is an obstacle only below 35 %.
    thresh = min(otsu_t, config.MAX_OBSTACLE_RATIO * 255)
    _, binary = cv2.threshold(norm, thresh, 255, cv2.THRESH_BINARY_INV)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(config.MORPH_KERNEL_MM * s),) * 2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)

    # --- erase what is not an obstacle
    b = int(round(config.BORDER_IGNORE_MM * s))
    binary[:b, :] = 0
    binary[-b:, :] = 0
    binary[:, :b] = 0
    binary[:, -b:] = 0
    T = world_to_topview()
    for i in config.CORNER_IDS:
        sq = corner_marker_world(i)
        lo = sq.min(axis=0) - config.MARKER_MASK_MARGIN_MM
        hi = sq.max(axis=0) + config.MARKER_MASK_MARGIN_MM
        p0 = T @ [lo[0], lo[1], 1.0]
        p1 = T @ [hi[0], hi[1], 1.0]
        cv2.rectangle(binary, tuple(np.round(p0[:2]).astype(int)), tuple(np.round(p1[:2]).astype(int)), 0, -1)
    # Robot / goal markers, if someone forgot to remove them: erase their outline too.
    for mid in (config.ROBOT_ID, config.GOAL_ID):
        if detections and mid in detections:
            pts = (T @ np.c_[arena.to_floor(detections[mid]), np.ones(4)].T).T[:, :2]
            centre = pts.mean(axis=0)
            grown = centre + (pts - centre) * 1.6
            cv2.fillConvexPoly(binary, np.round(grown).astype(np.int32), 0)

    # --- contours -> convex hulls in mm
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obstacles = []
    min_area_px = config.MIN_OBSTACLE_AREA_MM2 * s * s
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area_px:
            continue
        hull = cv2.convexHull(cnt)
        # The closing rounds the corners into many tiny edges; merge them so the
        # polygon keeps only its real corners (fewer nodes for path planning).
        # This can move an edge inwards by at most SIMPLIFY_MM.
        hull = cv2.approxPolyDP(hull, config.SIMPLIFY_MM * s, True)
        hull = hull.reshape(-1, 2).astype(np.float64)
        mm = np.c_[hull[:, 0] / s, config.ARENA_H_MM - hull[:, 1] / s]
        if signed_area(mm) < 0:  # make counter-clockwise in the y-up frame
            mm = mm[::-1]
        obstacles.append(mm)

    debug = {"topview": top, "gray": gray, "background": background, "normalised": norm, "binary": binary,
             "otsu_threshold": otsu_t, "threshold": thresh}
    return Map(config.ARENA_W_MM, config.ARENA_H_MM, obstacles, debug)


def save_map(path, world_map, goal):
    """Write the map and the goal to a JSON file (main.py: one next to each trial log)."""
    data = {
        "width_mm": float(world_map.width_mm),
        "height_mm": float(world_map.height_mm),
        "obstacles": [
            np.asarray(p, dtype=float).tolist()
            for p in world_map.obstacles
        ],
        "goal": [float(goal[0]), float(goal[1])]
    }

    with open(path, "w") as fp:
        json.dump(data, fp, indent=1)


def load_map(path):
    """Read a file of save_map: returns (Map, goal). The debug images are not saved."""
    with open(path) as fp:
        data = json.load(fp)

    world_map = Map(
        data["width_mm"],
        data["height_mm"],
        [np.array(p, dtype=float) for p in data["obstacles"]]
    )

    return world_map, tuple(data["goal"])
