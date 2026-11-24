"""Synthetic camera images of the arena, with known ground truth.

A pinhole camera K [R | t] looks at the sheet. Everything on the paper is
drawn through the floor homography K [r1 r2 t]; the robot marker is drawn on
the plane z = h through K [r1 r2 (h r3 + t)], so the parallax is real.
Used by the tests and the demo notebook; not needed on the robot.
"""

import cv2
import numpy as np

from . import config
from .geometry import approx_intrinsics, corner_marker_world
from .markers import marker_image

TEX_PX_PER_MM = 2.0      # floor texture resolution (raise it for the small iPad arena)
TABLE_MARGIN_MM = 120.0


def camera_extrinsics(centre, yaw_deg=0.0, tilt_deg=0.0):
    """World->camera rotation and translation for a camera at `centre` looking down."""
    # Looking straight down, image 'right' = world +x, image 'down' = world -y.
    R0 = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    yaw, tilt = np.radians(yaw_deg), np.radians(tilt_deg)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    R = Rx @ R0 @ Rz.T
    t = -R @ np.asarray(centre, dtype=np.float64)
    return R, t


def plane_homography(K, R, t, h):
    """World (x, y) on plane z = h -> image pixels."""
    return K @ np.column_stack([R[:, 0], R[:, 1], h * R[:, 2] + t])


def _tex_to_world():
    s, m = TEX_PX_PER_MM, TABLE_MARGIN_MM
    return np.array([[1 / s, 0, -m], [0, -1 / s, config.ARENA_H_MM + m], [0, 0, 1]])


def _paste_marker(tex, marker_id, centre_mm, size_mm, angle_rad=0.0):
    """Draw a marker (with white quiet zone) into the floor texture."""
    s, m = TEX_PX_PER_MM, TABLE_MARGIN_MM
    quiet_mm = 0.2 * size_mm  # 20 mm for a 100 mm marker
    side = int(round(size_mm * s))
    q = int(round(quiet_mm * s))
    img = np.full((side + 2 * q,) * 2, 255, np.uint8)
    img[q:q + side, q:q + side] = marker_image(marker_id, side)
    c = ((centre_mm[0] + m) * s, (config.ARENA_H_MM + m - centre_mm[1]) * s)
    rot = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), np.degrees(angle_rad), 1.0)
    rot[:, 2] += np.array(c) - np.array([img.shape[1] / 2, img.shape[0] / 2])
    warped = cv2.warpAffine(img, rot, (tex.shape[1], tex.shape[0]), borderValue=0, flags=cv2.INTER_NEAREST)
    mask = cv2.warpAffine(np.ones_like(img), rot, (tex.shape[1], tex.shape[0]), borderValue=0) > 0
    tex[mask] = warped[mask][:, None]


def floor_texture(obstacles, obstacle_level=25, corner_turns=(0, 1, 2, 3)):
    """obstacle_level: grey level of the obstacles (25 = black cardboard; a filmed
    screen looks more like 90-100 against a paper level of 235).
    corner_turns: rotation of each corner marker (IDs 0-3), in quarter turns."""
    s, m = TEX_PX_PER_MM, TABLE_MARGIN_MM
    W = int((config.ARENA_W_MM + 2 * m) * s)
    H = int((config.ARENA_H_MM + 2 * m) * s)
    tex = np.full((H, W, 3), 110, np.uint8)  # grey table
    pm = config.PAPER_MARGIN_MM  # the paper goes a little beyond the arena (outer marker corners)
    p0 = (int((m - pm) * s), int((m - pm) * s))
    p1 = (int((config.ARENA_W_MM + m + pm) * s), int((config.ARENA_H_MM + m + pm) * s))
    cv2.rectangle(tex, p0, p1, (235, 235, 235), -1)  # white paper
    for poly in obstacles:
        px = np.c_[(poly[:, 0] + m) * s, (config.ARENA_H_MM + m - poly[:, 1]) * s]
        cv2.fillPoly(tex, [np.round(px).astype(np.int32)], (obstacle_level,) * 3)
    for mid in config.CORNER_IDS:
        # outer corner on the arena corner; by default each marker is turned differently,
        # as the detection must not depend on how the corner markers are laid
        _paste_marker(tex, mid, corner_marker_world(mid).mean(axis=0), config.CORNER_SIZE_MM,
                      corner_turns[mid] * np.pi / 2)
    return tex


def robot_plate(size_mm=110.0):
    """Top of the robot: white plate with the robot marker, image 'up' = robot forward."""
    s = TEX_PX_PER_MM
    P = int(round(size_mm * s))
    plate = np.full((P, P, 3), 240, np.uint8)
    side = int(round(config.ROBOT_SIZE_MM * s))
    o = (P - side) // 2
    plate[o:o + side, o:o + side] = marker_image(config.ROBOT_ID, side)[:, :, None]
    return plate


def _plate_to_world(x, y, theta, P_px):
    s, c, n = TEX_PX_PER_MM, np.cos(theta), np.sin(theta)
    half = P_px / 2.0 / s
    # forward = (P/2 - row)/s, left = (P/2 - col)/s
    return np.array([[n / s, -c / s, x + (c - n) * half],
                     [-c / s, -n / s, y + (n + c) * half],
                     [0, 0, 1]])


def render(robot=None, goal=None, obstacles=(), camera_centre=None, yaw_deg=3.0,
           tilt_deg=2.0, size=(config.FRAME_W, config.FRAME_H), light_gradient=0.0, shadow=None,
           hide_robot_fraction=0.0, obstacle_level=25, corner_turns=(0, 1, 2, 3)):
    """Return a BGR image. robot = (x, y, theta) of the marker centre; goal = (x, y).
    camera_centre: default above the middle of the arena, high enough to see the whole paper with
    20 % to spare (field of view config.HFOV_DEG), and at least 1.3 m. A fixed 1.3 m was just
    enough for the 6-A3 arena with 67.5 deg (a corner marker 28 px from the image edge with the
    default tilt and yaw) and lost a corner marker with the measured 66.5 deg."""
    if camera_centre is None:
        tan_h = np.tan(np.radians(config.HFOV_DEG) / 2)
        tan_v = tan_h * size[1] / size[0]
        paper_w = config.ARENA_W_MM + 2 * config.PAPER_MARGIN_MM
        paper_h = config.ARENA_H_MM + 2 * config.PAPER_MARGIN_MM
        z = max(1300.0, 1.2 * max(paper_w / (2 * tan_h), paper_h / (2 * tan_v)))
        camera_centre = (config.ARENA_W_MM / 2, config.ARENA_H_MM / 2, z)
    rng = np.random.default_rng(0)
    robot_height = config.ROBOT_MARKER_HEIGHT_MM
    w, h = size
    K = approx_intrinsics(w, h)
    R, t = camera_extrinsics(camera_centre, yaw_deg, tilt_deg)

    tex = floor_texture([np.asarray(p, float) for p in obstacles], obstacle_level, corner_turns)
    if goal is not None:
        _paste_marker(tex, config.GOAL_ID, goal, config.GOAL_SIZE_MM)
    Hf = plane_homography(K, R, t, 0.0) @ _tex_to_world()
    img = cv2.warpPerspective(tex, Hf, (w, h), flags=cv2.INTER_AREA, borderValue=(60, 60, 60))

    if robot is not None:
        plate = robot_plate(size_mm=config.ROBOT_SIZE_MM * 110.0 / 70.0)  # 110 mm on the Thymio
        if hide_robot_fraction > 0:
            cut = int(plate.shape[0] * hide_robot_fraction)
            plate[:, :cut] = (90, 60, 40)  # a hand over part of the marker
        Hr = plane_homography(K, R, t, robot_height) @ _plate_to_world(*robot, plate.shape[0])
        warped = cv2.warpPerspective(plate, Hr, (w, h), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full(plate.shape[:2], 255, np.uint8), Hr, (w, h)) > 127
        img[mask] = warped[mask]

    img = img.astype(np.float32)
    if light_gradient:
        ramp = np.linspace(1.0, 1.0 - light_gradient, w, dtype=np.float32)[None, :, None]
        img *= ramp
    if shadow is not None:  # (cx, cy, radius) in pixels, darkens by 45 %
        yy, xx = np.mgrid[0:h, 0:w]
        d = np.hypot(xx - shadow[0], yy - shadow[1])
        img *= (1.0 - 0.45 * np.clip(1.0 - (d - shadow[2]) / 60.0, 0, 1))[:, :, None]
    img += rng.normal(0, 2.0, img.shape).astype(np.float32)  # sensor noise, sigma 2 grey levels
    return np.clip(img, 0, 255).astype(np.uint8)
