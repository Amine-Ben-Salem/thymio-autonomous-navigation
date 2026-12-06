import math
from dataclasses import dataclass, field

import numpy as np

from ..vision.graph import grow_polygon


N_SENSORS = 7
FRONT = slice(0, 5)

# Robot frame: x forward, y left (mm, rad).
SENSOR_POSES = np.array([
    [59.0, 44.0, np.radians(40)],
    [75.0, 24.0, np.radians(18)],
    [80.0, 0.0, 0.0],
    [75.0, -24.0, np.radians(-18)],
    [59.0, -44.0, np.radians(-40)],
    [-28.0, 30.0, np.pi],
    [-28.0, -30.0, np.pi],
])

BODY_CENTER_X = 22.0
BODY_RADIUS = 58.0

CONE_HALF_ANGLE = math.radians(12)
MAP_SENSOR_MARGIN_MM = 15.0
ARENA_WALL_MM = 100.0

# Measured proximity sensor calibration.
PROX_TABLE_MM = np.array(
    [0, 10, 20, 30, 50, 70, 71], dtype=float
)

PROX_TABLE_VAL = np.array(
    [4440, 4435, 4385, 3820, 2890, 2290, 0], dtype=float
)

PROX_MIN_READING = 2290.0
MAX_RANGE_MM = float(PROX_TABLE_MM[-1])


def distance_to_prox(d_mm):
    v = np.interp(
        d_mm, PROX_TABLE_MM, PROX_TABLE_VAL, right=0.0
    )
    return np.where(v < PROX_MIN_READING, 0.0, v)


def prox_to_distance(value):
    value = np.asarray(value, dtype=float)
    d = np.interp(
        value, PROX_TABLE_VAL[::-1], PROX_TABLE_MM[::-1]
    )
    return np.where(value <= 0, np.inf, d)


def reading(distance_mm):
    return float(np.interp(
        distance_mm, PROX_TABLE_MM[:-1], PROX_TABLE_VAL[:-1]
    ))


def _ray_segment(o, d, a, b):
    e = b - a
    den = d[0] * e[1] - d[1] * e[0]

    if abs(den) < 1e-12:
        return math.inf

    w = a - o
    t = (w[0] * e[1] - w[1] * e[0]) / den
    u = (w[0] * d[1] - w[1] * d[0]) / den

    return t if t >= 0 and 0 <= u <= 1 else math.inf


def _point_polygon_distance(pt, poly):
    inside = True
    best = math.inf
    n = len(poly)

    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        e = b - a

        if e[0] * (pt[1] - a[1]) - e[1] * (pt[0] - a[0]) < 0:
            inside = False

        t = np.clip(
            np.dot(pt - a, e) / np.dot(e, e), 0, 1
        )

        best = min(
            best,
            float(np.linalg.norm(pt - (a + t * e)))
        )

    return -best if inside else best


@dataclass
class World:
    # Convex, counter-clockwise polygons in mm.
    obstacles: list[np.ndarray] = field(default_factory=list)

    def raycast(self, origin, angle, max_range=MAX_RANGE_MM):
        o = np.asarray(origin, dtype=float)
        d = np.array([math.cos(angle), math.sin(angle)])
        best = math.inf

        for poly in self.obstacles:
            for i in range(len(poly)):
                best = min(
                    best,
                    _ray_segment(
                        o, d, poly[i], poly[(i + 1) % len(poly)]
                    )
                )

        return best if best <= max_range else math.inf

    def prox(self, pose, noise_std=0.0, rng=None):
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        out = np.zeros(N_SENSORS)

        for i, (sx, sy, sa) in enumerate(SENSOR_POSES):
            origin = (
                x + c * sx - s * sy,
                y + s * sx + c * sy
            )

            d = min(
                self.raycast(origin, th + sa + k * CONE_HALF_ANGLE)
                for k in (-1, 0, 1)
            )

            out[i] = distance_to_prox(d)

        if noise_std > 0:
            rng = rng or np.random.default_rng()

            out = np.where(
                out > 0,
                out + rng.normal(0, noise_std, N_SENSORS),
                out
            )

            out = np.where(out < PROX_MIN_READING, 0.0, out)

        return np.clip(np.round(out), 0, 4500)

    def clearance(self, pose):
        x, y, th = pose

        centre = np.array([
            x + BODY_CENTER_X * math.cos(th),
            y + BODY_CENTER_X * math.sin(th)
        ])

        if not self.obstacles:
            return math.inf

        return min(
            _point_polygon_distance(centre, poly)
            for poly in self.obstacles
        ) - BODY_RADIUS

    def path_is_free(self, points):
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            heading = np.arctan2(y1 - y0, x1 - x0)
            n = max(1, int(np.hypot(x1 - x0, y1 - y0) / 15.0))

            for k in range(1, n + 1):
                pose = (
                    x0 + (x1 - x0) * k / n,
                    y0 + (y1 - y0) * k / n,
                    heading
                )

                if self.clearance(pose) < 0:
                    return False

        return True


def _rect(x0, y0, x1, y1):
    return np.array([
        [x0, y0],
        [x1, y0],
        [x1, y1],
        [x0, y1]
    ], dtype=float)


def arena_walls(width, height, inset=0.0, thickness=ARENA_WALL_MM):
    w, h, t, i = (
        float(width),
        float(height),
        float(thickness),
        float(inset)
    )

    return [
        _rect(-t, -t, w + t, i),
        _rect(-t, h - i, w + t, h + t),
        _rect(-t, -t, i, h + t),
        _rect(w - i, -t, w + t, h + t)
    ]


def build_virtual_world(world_map):
    obstacles = [
        grow_polygon(p, MAP_SENSOR_MARGIN_MM)
        for p in world_map.obstacles
    ]

    obstacles += arena_walls(
        world_map.width_mm,
        world_map.height_mm,
        inset=MAP_SENSOR_MARGIN_MM
    )

    return World(obstacles)