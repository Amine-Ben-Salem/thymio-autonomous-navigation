"""Tests of the visibility graph (src/vision/graph.py), no camera needed.

Run from the repository root:   python -m pytest notebooks/test_graph.py -q

A small Dijkstra is written here so that the tests do not depend on the
global-navigation module; it takes the same (segments, S, G) input.
"""

import heapq
import math
import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vision import MockVision, config  # noqa: E402
from src.vision.graph import grow_obstacles, grow_polygon, visibility_graph  # noqa: E402
from src.vision.map_builder import Map  # noqa: E402


@pytest.fixture(autouse=True)
def a0_sheet():
    """The scenes of this file are on an A0-sized arena (1189 x 841 mm)."""
    config.use_arena(1189.0, 841.0)
    yield
    config.use_default()

R = config.ROBOT_RADIUS_MM + config.SAFETY_MARGIN_MM


def shortest_path(segments, S, G):
    graph = {}
    for a, b in segments:
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    dist, prev, heap = {S: 0.0}, {}, [(0.0, S)]
    while heap:
        d, u = heapq.heappop(heap)
        if u == G:
            break
        if d > dist[u]:
            continue
        for v in graph.get(u, []):
            nd = d + math.dist(u, v)
            if nd < dist.get(v, float("inf")):
                dist[v], prev[v] = nd, u
                heapq.heappush(heap, (nd, v))
    if G not in dist:
        return None, float("inf")
    path = [G]
    while path[-1] != S:
        path.append(prev[path[-1]])
    return path[::-1], dist[G]


def dist_to_polygon(p, poly):
    """Distance from p to a convex polygon (0 inside)."""
    p = np.asarray(p, float)
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    t = np.clip(np.sum((p - a) * ab, axis=1) / np.sum(ab * ab, axis=1), 0, 1)
    d = np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1))
    cross = ab[:, 0] * (p[1] - a[:, 1]) - ab[:, 1] * (p[0] - a[:, 0])
    return 0.0 if np.all(cross > 0) else d


def path_clearance(path, obstacles):
    """Smallest distance between the path (sampled every 1 mm) and the real obstacles."""
    worst = float("inf")
    for a, b in zip(path[:-1], path[1:]):
        n = max(2, int(math.dist(a, b)))
        for t in np.linspace(0, 1, n + 1):
            p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            worst = min(worst, min(dist_to_polygon(p, o) for o in obstacles))
    return worst


BOX = np.array([[500.0, 300.0], [700.0, 300.0], [700.0, 550.0], [500.0, 550.0]])
TRI = np.array([[850.0, 200.0], [1000.0, 260.0], [880.0, 420.0]])


@pytest.mark.parametrize("poly", [BOX, TRI, np.array([[0, 0], [100, 0], [50, 8.0]])])  # incl. a sharp tip
def test_grow_keeps_clearance(poly):
    """Every point of the grown outline is between r and r / cos(15 deg) from the obstacle."""
    g = grow_polygon(poly, R)
    for a, b in zip(g, np.roll(g, -1, axis=0)):
        for t in np.linspace(0, 1, 50):
            d = dist_to_polygon(a + t * (b - a), poly)
            assert R - 1e-6 <= d <= R / math.cos(math.radians(config.ARC_STEP_DEG / 2)) + 1e-6, d


def test_straight_line_when_nothing_in_the_way():
    segments, S, G = visibility_graph(Map(1189, 841, [BOX]), (100, 100), (300, 700))
    assert (S, G) in segments
    path, length = shortest_path(segments, S, G)
    assert path == [S, G] and math.isclose(length, math.dist(S, G))


def test_path_goes_around_with_clearance():
    m = Map(1189, 841, [BOX, TRI])
    segments, S, G = visibility_graph(m, (300, 420), (1100, 400))
    path, length = shortest_path(segments, S, G)
    assert path is not None and len(path) > 2
    assert length > math.dist(S, G)
    assert path_clearance(path, m.obstacles) >= R - 1e-6


def test_gap_too_narrow_is_not_used():
    """Two boxes 60 mm apart: the robot needs 2 x 80 mm, so the path goes around both. (The boxes leave room
    to go around them inside the arena: the path keeps half the robot width from its edges.)"""
    left = np.array([[500.0, 200.0], [600.0, 200.0], [600.0, 600.0], [500.0, 600.0]])
    right = left + [160.0, 0.0]
    m = Map(1189, 841, [left, right])
    segments, S, G = visibility_graph(m, (300, 400), (950, 400))
    path, _ = shortest_path(segments, S, G)
    assert path is not None
    assert path_clearance(path, m.obstacles) >= R - 1e-6
    assert all(not (600 < x < 660) for x, _ in path[1:-1])  # no waypoint in the gap


def test_no_path_when_goal_walled_off():
    wall = np.array([[600.0, -50.0], [650.0, -50.0], [650.0, 900.0], [600.0, 900.0]])
    segments, S, G = visibility_graph(Map(1189, 841, [wall]), (300, 400), (950, 400))
    assert shortest_path(segments, S, G)[0] is None


def test_start_too_close_to_an_obstacle_still_leaves():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        segments, S, G = visibility_graph(Map(1189, 841, [BOX]), (450, 420), (1100, 420))
    assert any("start" in str(x.message) for x in w)
    assert shortest_path(segments, S, G)[0] is not None


def test_output_format_matches_global_path_find():
    segments, S, G = visibility_graph(MockVision().build_map(), (200, 200), MockVision().get_goal())
    assert isinstance(S, tuple) and isinstance(G, tuple)
    for a, b in segments:
        assert isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) == 2
        assert all(isinstance(v, float) for v in a + b)
    assert shortest_path(segments, S, G)[0] is not None


def test_grow_obstacles_uses_config_clearance():
    g = grow_obstacles(Map(1189, 841, [BOX]))[0]
    assert math.isclose(g[:, 0].min(), BOX[:, 0].min() - R, abs_tol=1e-6)
