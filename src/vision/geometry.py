"""Pixel -> world (mm) geometry.

1. Floor homography. The OUTER corner of each corner marker's black square is
   a corner of the arena, and the square lies inside the arena, so all 16
   corners of the 4 corner markers have known world positions
   (corner_marker_world). The homography H that maps image points to floor
   points (z = 0) is the least-squares fit to these 16 correspondences (4 are
   enough; 16 average out the corner noise). H is only valid for points ON the
   paper plane. The outer corner of a detected marker is the one farthest from
   the arena centre, so the corner markers can be laid in any rotation.

2. Height (parallax) correction. The robot marker sits h = 60 mm above the
   paper (config.ROBOT_MARKER_HEIGHT_MM). Its image point lies on the ray from the camera centre C through the
   marker, and H returns where that ray hits the floor, P0. The marker itself is
   the point of that ray at height h:
          P_h = P0 + (h / C_z) * (C - P0)
   i.e. the floor point pulled towards the camera nadir by a factor h / C_z.
   Without it, with C_z ~ 1.3 m and a robot 0.45 m from the nadir, the pose
   is off by 450 * 60 / 1300 ~ 21 mm.

3. Camera centre C. From H and an approximate intrinsic matrix K (focal length
   from the field of view), H ~ K [r1 r2 t], so K^-1 H gives r1, r2, t up to a
   scale, and C = -R^T t. An error dC only moves P_h by (h / C_z) dC, e.g.
   60 / 1300 * 100 mm ~ 5 mm, so a rough K is enough.
"""

import cv2
import numpy as np

from . import config


def wrap_angle(a):
    """Wrap to (-pi, pi]."""
    a = (a + np.pi) % (2 * np.pi) - np.pi
    return np.pi if np.isclose(a, -np.pi) else a


def signed_area(poly):
    """Shoelace formula: > 0 if the (N, 2) polygon is counter-clockwise (y up)."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def corner_marker_world(marker_id):
    """(4, 2) world corners (mm) of a corner marker's black square, starting with its
    OUTER corner (= the arena corner) and going round clockwise seen from above, the
    same way as the corners returned by the detector (TL, TR, BR, BL as printed)."""
    cx, cy = config.CORNER_IDS[marker_id]
    s = config.CORNER_SIZE_MM
    sx = 1.0 if cx < config.ARENA_W_MM / 2 else -1.0  # towards the inside of the arena
    sy = 1.0 if cy < config.ARENA_H_MM / 2 else -1.0
    sq = np.array([[cx, cy], [cx + sx * s, cy], [cx + sx * s, cy + sy * s], [cx, cy + sy * s]])
    return sq if signed_area(sq) < 0 else sq[[0, 3, 2, 1]]


def approx_intrinsics(width, height):
    f = (width / 2.0) / np.tan(np.radians(config.HFOV_DEG) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


class ArenaFrame:
    """Image <-> world mapping for one camera position."""

    def __init__(self, H_img2world, image_size):
        self.H_img2world = H_img2world
        self.H_world2img = np.linalg.inv(H_img2world)
        self.camera_centre = self._camera_centre(image_size)

    @classmethod
    def from_detections(cls, detections, image_size):
        """Build from detected markers; None unless all 4 corner markers are seen."""
        ids = list(config.CORNER_IDS)
        if not all(i in detections for i in ids):
            return None
        centre = np.mean([detections[i].mean(axis=0) for i in ids], axis=0)  # arena centre, in the image
        src, dst = [], []
        for i in ids:
            c = detections[i]
            outer = int(np.argmax(np.linalg.norm(c - centre, axis=1)))  # farthest corner = arena corner
            src.append(np.roll(c, -outer, axis=0))                     # outer corner first, same order
            dst.append(corner_marker_world(i))
        # 16 points, all trusted -> plain least squares (method 0), no RANSAC needed
        H, _ = cv2.findHomography(np.vstack(src), np.vstack(dst))
        if H is None:
            return None
        return cls(H, image_size)

    # ---------------------------------------------------------------- mapping
    def to_floor(self, pts_px):
        """(N, 2) pixel points -> (N, 2) floor points in mm (z = 0)."""
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H_img2world).reshape(-1, 2)

    def to_plane(self, pts_px, height_mm):
        """Pixel points that lie on the plane z = height_mm -> their (x, y) in mm."""
        p0 = self.to_floor(pts_px)
        if height_mm == 0.0:
            return p0
        C = self.camera_centre
        return p0 + (height_mm / C[2]) * (C[:2] - p0)

    def to_image(self, pts_mm):
        pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H_world2img).reshape(-1, 2)

    # ---------------------------------------------------------------- camera
    def _camera_centre(self, image_size):
        w, h = image_size
        K = approx_intrinsics(w, h)
        B = np.linalg.inv(K) @ self.H_world2img
        lam = 2.0 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
        if B[2, 2] * lam < 0:  # the sheet must be in front of the camera (t_z > 0)
            lam = -lam
        r1, r2, t = lam * B[:, 0], lam * B[:, 1], lam * B[:, 2]
        R = np.column_stack([r1, r2, np.cross(r1, r2)])
        U, _, Vt = np.linalg.svd(R)  # closest true rotation
        R = U @ Vt
        C = -R.T @ t
        if C[2] < 0:  # camera must be above the paper (z up)
            C[2] = -C[2]
        return C


def marker_pose(frame: ArenaFrame, corners_px, height_mm, size_mm):
    """Pose of a marker from its 4 image corners.

    Returns (x, y, theta, ok, info): centre in mm, heading of the marker's
    printed 'up' direction, and whether it passes the shape checks.
    """
    c = frame.to_plane(corners_px, height_mm)  # TL, TR, BR, BL in mm
    centre = c.mean(axis=0)
    forward = (c[0] + c[1]) / 2.0 - (c[3] + c[2]) / 2.0  # bottom edge -> top edge
    theta = wrap_angle(np.arctan2(forward[1], forward[0]))

    sides = np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)
    diags = np.array([np.linalg.norm(c[0] - c[2]), np.linalg.norm(c[1] - c[3])])
    size_err = np.max(np.abs(sides / size_mm - 1.0))
    square_err = abs(diags[0] - diags[1]) / diags.mean()
    ok = size_err <= config.SIZE_TOLERANCE and square_err <= config.SQUARENESS_TOLERANCE
    info = {"sides_mm": sides, "size_err": size_err, "square_err": square_err}
    return centre[0], centre[1], theta, ok, info


def inside_arena(x, y):
    margin = config.ARENA_MARGIN_MM
    return -margin <= x <= config.ARENA_W_MM + margin and -margin <= y <= config.ARENA_H_MM + margin
