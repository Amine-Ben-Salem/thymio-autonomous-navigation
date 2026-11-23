"""Visibility graph for global navigation, built from the vision map.

The global planner (src/global_navigation/pathfinding.py) is called as
    path, explored, n_ops = global_path_find(segments, S, G, "Dijkstra")
with `segments` the edges of the graph as a list of point pairs (A, B), and S, G
the start and goal points. This file turns the vision Map (obstacle hulls in mm,
not inflated) into exactly that:

    segments, S, G = visibility_graph(world_map, start=pose[:2], goal=vision.get_goal())

1. Grow each obstacle by the clearance r = robot radius + safety margin. The
   robot can then be treated as a point (its wheel-axle midpoint): the point
   stays out of the grown obstacle  <=>  the robot body stays out of the real one.
   For a convex polygon the grown shape is the polygon + a disc of radius r
   (Minkowski sum): every edge pushed out by r, joined by circular arcs at the
   corners. Each arc is replaced by straight edges TANGENT to it, so the grown
   polygon contains the exact grown shape (clearance >= r everywhere). With a
   step of a degrees per tangent, the corner points sit at r / cos(a/2) from the
   original corner, i.e. at most 3.5 % further than needed for a = 30 deg.
2. Nodes: start, goal, and every corner of the grown obstacles that lies on the
   arena and not inside another grown obstacle.
3. Edges: every pair of nodes whose straight segment does not enter the
   interior of any grown obstacle (sliding along an edge or touching a corner is
   allowed). Among polygonal obstacles a shortest path only bends at obstacle
   corners, so the shortest path is made of such edges: Dijkstra on this graph
   finds it.
"""

import warnings

import numpy as np

from . import config
from .geometry import signed_area

EPS = 1e-6  # mm; tolerance of the geometric tests


# --------------------------------------------------------------------------- polygons
def convex_hull(points):
    """Convex hull, counter-clockwise, without collinear points (Andrew's monotone chain)."""
    pts = sorted(set(map(tuple, np.asarray(points, dtype=np.float64))))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def grow_polygon(poly, r):
    """Convex polygon grown by r (Minkowski sum with a disc, arcs replaced by tangents)."""
    poly = np.asarray(poly, dtype=np.float64)
    if signed_area(poly) < 0:
        poly = poly[::-1]
    if r <= 0:
        return poly.copy()
    n = len(poly)
    # Outward normal of edge i (from vertex i to i+1): the edge direction turned by -90 deg.
    d = np.roll(poly, -1, axis=0) - poly
    edge_angle = np.arctan2(-d[:, 0], d[:, 1])
    pts = []
    for i in range(n):
        a0, a1 = edge_angle[i - 1], edge_angle[i]   # normals of the two edges meeting at vertex i
        turn = (a1 - a0) % (2 * np.pi)
        if turn > np.pi:                            # numerically flat corner
            turn = 0.0
        k = max(1, int(np.ceil(np.degrees(turn) / config.ARC_STEP_DEG - 1e-9)))
        step = turn / k
        c = poly[i]
        pts.append(c + r * np.array([np.cos(a0), np.sin(a0)]))           # end of the pushed-out edge
        rr = r / np.cos(step / 2)                                       # where two tangents meet
        for j in range(k):
            a = a0 + (j + 0.5) * step
            pts.append(c + rr * np.array([np.cos(a), np.sin(a)]))
        pts.append(c + r * np.array([np.cos(a1), np.sin(a1)]))           # start of the next edge
    return convex_hull(pts)


def edge_clearance():
    """Distance the path keeps from the arena edges (wheel-axle midpoint): half-width + EDGE_MARGIN_MM."""
    return config.ROBOT_RADIUS_MM + config.EDGE_MARGIN_MM


def grow_obstacles(world_map):
    """All obstacles of the map grown by the clearance: robot radius + safety margin."""
    r = config.ROBOT_RADIUS_MM + config.SAFETY_MARGIN_MM
    return [grow_polygon(p, r) for p in world_map.obstacles]


# --------------------------------------------------------------------------- tests on polygons
def _halfplanes(poly):
    """Outward unit normals n_i and offsets c_i: a point p is strictly inside iff n_i.p - c_i < 0 for all i."""
    d = np.roll(poly, -1, axis=0) - poly
    n = np.c_[d[:, 1], -d[:, 0]]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n, np.sum(n * poly, axis=1)


def strictly_inside(p, poly):
    n, c = _halfplanes(poly)
    return bool(np.all(n @ np.asarray(p, dtype=np.float64) - c < -EPS))


def leaves_outwards(p, q, planes, tol=1.0):
    """For p inside a grown (convex) obstacle: True if the segment p -> q only gets closer to its edge,
    i.e. never goes deeper towards the obstacle itself. The depth (distance to the nearest edge,
    min_i c_i - n_i.p) is concave along a line, so it never increases iff it does not increase at p:
    the direction must not point inwards through the nearest edge (edges within tol mm of it)."""
    n, c = planes
    p = np.asarray(p, dtype=np.float64)
    u = np.asarray(q, dtype=np.float64) - p
    depth = c - n @ p
    nearest = depth <= depth.min() + tol
    return bool(np.any(n[nearest] @ u >= 0))


def segment_enters(a, b, poly, planes=None):
    """True if the segment [a, b] goes through the interior of the convex polygon.

    Cyrus-Beck clipping: along p(t) = a + t (b - a), each edge gives
    f_i(t) = n_i.p(t) - c_i, and the segment is strictly inside where all
    f_i(t) < 0. Each f_i is linear in t, so the inside part is one interval
    [t_lo, t_hi]; the segment enters the polygon iff that interval has a
    positive length within [0, 1]. A segment lying along an edge has f_i = 0
    there, so it does not count as entering.
    """
    n, c = _halfplanes(poly) if planes is None else planes
    a = np.asarray(a, dtype=np.float64)
    d = np.asarray(b, dtype=np.float64) - a
    f0 = n @ a - c + EPS          # inside  <=>  f0 + t * fd < 0
    fd = n @ d
    t_lo, t_hi = 0.0, 1.0
    flat = np.abs(fd) < 1e-12
    if np.any(f0[flat] >= 0):
        return False
    pos, neg = fd > 1e-12, fd < -1e-12
    if np.any(pos):
        t_hi = min(t_hi, np.min(-f0[pos] / fd[pos]))
    if np.any(neg):
        t_lo = max(t_lo, np.max(-f0[neg] / fd[neg]))
    length = np.linalg.norm(d)
    return (t_hi - t_lo) * max(length, 1.0) > 1e-6


# --------------------------------------------------------------------------- graph
def visibility_graph(world_map, start, goal, grown=None):
    """Edges of the visibility graph, in the format of global_path_find.

    start, goal: (x, y) in mm (e.g. the filter's pose[:2] and vision.get_goal()).
    grown: the grown obstacles, if already computed (grow_obstacles), to avoid
    growing them again on every call.
    Returns (segments, S, G): segments is a list of ((x, y), (x, y)) float tuples,
    and S, G are the start and goal as tuples, equal to the graph nodes.

    If the start lies inside a grown obstacle (the robot is closer to it than
    the clearance), the edges leaving the start may cross that grown obstacle,
    so the robot can still drive away from it; same for the goal. They must
    leave it outwards (leaves_outwards): an edge going deeper would lead into
    the obstacle itself (e.g. right after the local navigation went around an
    obstacle, the robot is always closer to it than the clearance). A warning
    is raised in both cases.
    """
    grown = grow_obstacles(world_map) if grown is None else grown
    planes = [_halfplanes(g) for g in grown]
    S = (float(start[0]), float(start[1]))
    G = (float(goal[0]), float(goal[1]))

    ignore = {}
    for name, p in (("start", S), ("goal", G)):
        ignore[p] = {i for i, g in enumerate(grown) if strictly_inside(p, g)}
        if ignore[p]:
            warnings.warn(f"{name} {p} is closer than the clearance to obstacle(s) {sorted(ignore[p])}")

    # Waypoints at least edge_clearance() in from the arena edges. The allowed area is a rectangle, so a
    # segment between two waypoints stays in it too: the robot never drives over the edge between them.
    e = edge_clearance()
    nodes = [S, G]
    for i, g in enumerate(grown):
        for v in g:
            v = (float(v[0]), float(v[1]))
            if not (e <= v[0] <= world_map.width_mm - e and e <= v[1] <= world_map.height_mm - e):
                continue  # off the arena, or too close to its edge
            if any(strictly_inside(v, h) for j, h in enumerate(grown) if j != i):
                continue  # inside another grown obstacle
            nodes.append(v)

    lo = [g.min(axis=0) for g in grown]
    hi = [g.max(axis=0) for g in grown]
    segments = []
    for k, a in enumerate(nodes):
        for b in nodes[k + 1:]:
            if a == b:
                continue
            skip = ignore.get(a, set()) | ignore.get(b, set())
            box_lo, box_hi = np.minimum(a, b), np.maximum(a, b)
            blocked = False
            for i in range(len(grown)):
                if i in skip:
                    if ((i in ignore.get(a, ()) and not leaves_outwards(a, b, planes[i])) or
                            (i in ignore.get(b, ()) and not leaves_outwards(b, a, planes[i]))):
                        blocked = True
                        break
                    continue  # leaves the grown obstacle it starts in
                if np.any(box_hi < lo[i]) or np.any(box_lo > hi[i]):
                    continue  # bounding boxes do not overlap: cannot enter
                if segment_enters(a, b, grown[i], planes[i]):
                    blocked = True
                    break
            if not blocked:
                segments.append((a, b))
    return segments, S, G
