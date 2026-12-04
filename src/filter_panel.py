"""Drawing of the Kalman filter: the pose with its ellipse, and the "map and filter" panel of the live window.

The panel is drawn on the right of the camera image (LiveView). It shows what the filter believes, on the map
seen from above, and never the camera pose (that one is on the camera image):
- the map: arena, obstacles (red), obstacles grown by the robot clearance (thin), path (green);
- the filter: its pose (orange arrow), the 2-sigma ellipse of its position and its trail;
- the odometry alone (blue, dotted): the wheels integrated from the first camera pose and never corrected by
  the camera, except after a kidnapping (filter restarted on the camera), where it starts again from the
  camera pose like at the start of a trial. Its gap with the filter is the drift of the odometry (wheel
  slip, rotation bias);
- the standard deviations of x and y over the last 30 s, above a strip of the filter events: camera pose used
  (green), no camera (grey), camera pose rejected (red), filter restarted on the camera (violet);
- one line of numbers: standard deviation of the heading, distance of the last camera pose to the prediction
  (d², in "numbers of sigma" squared) against the gate above which it is rejected, gap between the odometry
  alone and the filter.

    panel = FilterPanel()
    panel.clear()                         # a trial starts
    panel.record(tracker)                 # at every iteration (LiveView.set_state)
    img = panel.draw(440, 648, world_map, grown, path)
"""

import time
from collections import deque

import cv2
import numpy as np

# Colours (BGR, as OpenCV)
GREEN, ORANGE, WHITE = (0, 200, 0), (0, 140, 255), (255, 255, 255)
LIGHT_ORANGE, BLUE, RED = (120, 200, 255), (235, 160, 60), (60, 60, 220)
PANEL_BG, FRAME, TEXT, TEXT_DIM, GROWN = (30, 30, 30), (110, 110, 110), (235, 235, 235), (160, 160, 160), (60, 90, 130)
EVENT_COLOURS = {"init": (90, 200, 90), "camera": (90, 200, 90), "no camera": (90, 90, 90),
                 "rejected": (80, 80, 230), "reset": (220, 120, 180)}
FONT = cv2.FONT_HERSHEY_SIMPLEX

HISTORY_S = 30.0       # s of standard deviations shown
MAX_TRAIL = 20000      # points kept per trail (about 30 min at 10 Hz)
MAX_PARTS = 50         # parts of each trail kept (one more after each reset)
PLOT_H, STRIP_H = 90, 8
NUMBERS_H = 42         # two lines of numbers at the bottom


def _pt(p):
    return tuple(int(round(v)) for v in p)


def ellipse_points(mean_xy, cov_xy, n_sigma=2.0, n=48):
    """Points (mm) of the n-sigma ellipse of a 2x2 covariance."""
    vals, vecs = np.linalg.eigh(cov_xy)
    a = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(a), np.sin(a)])
    return (vecs @ (n_sigma * np.sqrt(np.clip(vals, 0, None))[:, None] * circle)).T + np.asarray(mean_xy)


def draw_pose(img, arena, pose, colour, length=60.0):
    """A pose (x, y, theta) in mm on an image: a dot and an arrow along the heading. `arena.to_image` turns
    points in mm into pixels (the camera image, or the map of the panel)."""
    x, y, th = pose[:3]
    a, b = arena.to_image([(x, y), (x + length * np.cos(th), y + length * np.sin(th))])
    cv2.circle(img, _pt(a), 6, colour, -1)
    cv2.arrowedLine(img, _pt(a), _pt(b), colour, 3, tipLength=0.3)


def draw_estimate(img, arena, pose, cov, colour=ORANGE):
    """The filter pose with the 2-sigma ellipse of its position."""
    pts = ellipse_points(pose[:2], cov[:2, :2])
    cv2.polylines(img, [np.round(arena.to_image(pts)).astype(np.int32)], True, colour, 2)
    draw_pose(img, arena, pose, colour)


def _canvas(height, width):
    """Image of the panel background (np.full with a colour is about 10 times slower)."""
    img = np.empty((height, width, 3), np.uint8)
    img[:] = PANEL_BG
    return img


def _text(img, text, org, colour=TEXT, scale=0.45, thick=1):
    cv2.putText(img, text, org, FONT, scale, colour, thick, cv2.LINE_AA)


class MapView:
    """Map frame (mm, y up) -> pixels of a rectangle of the panel, the whole arena fitted in it."""

    def __init__(self, width_mm, height_mm, x0, y0, w, h):
        self.height_mm = height_mm
        self.scale = min(w / width_mm, h / height_mm)
        self.x0 = x0 + (w - width_mm * self.scale) / 2
        self.y0 = y0 + (h - height_mm * self.scale) / 2

    def to_image(self, pts):
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        return np.c_[self.x0 + pts[:, 0] * self.scale, self.y0 + (self.height_mm - pts[:, 1]) * self.scale]


class FilterPanel:
    def __init__(self, history_s=HISTORY_S):
        self.history_s = history_s
        self._layer = None                   # (key, image) of the map without the filter (drawn once)
        self.clear()

    def clear(self):
        """Forget the trails and the history: a new trial starts."""
        # trails: one list of points per part, a new part after a reset (no line across the jump)
        self.filter_trail, self.odometry_trail = [[]], [[]]
        self.history = deque()               # (t, std x [mm], std y [mm], event)
        self.pose = self.cov = self.std = self.odometry = None
        self.event, self.distance, self.gate = None, None, None

    def record(self, tracker, t=None):
        """State of the filter at one iteration of the main loop (nothing before its first camera pose)."""
        if tracker is None or not tracker.initialized:
            return
        t = time.monotonic() if t is None else t
        self.pose, self.cov, self.std = tracker.pose, tracker.P, tracker.std
        self.odometry = tracker.odometry_pose
        self.event, self.distance, self.gate = tracker.last_event, tracker.last_distance, tracker.gate
        for parts, pose in ((self.filter_trail, self.pose), (self.odometry_trail, self.odometry)):
            if self.event == "reset" and parts[-1]:
                parts.append([])             # both start again at the camera pose (PoseTracker.odometry_pose)
            parts[-1].append(pose[:2].copy())
            del parts[-1][:-MAX_TRAIL]
            del parts[:-MAX_PARTS]
        self.history.append((t, self.std[0], self.std[1], self.event))
        while self.history[0][0] < t - self.history_s:
            self.history.popleft()

    # ------------------------------------------------------------------ drawing
    def draw(self, width, height, world_map=None, grown=None, path=None):
        """The panel, `width` x `height` pixels (BGR)."""
        img = _canvas(height, width)
        _text(img, "Map and filter", (12, 24), TEXT, 0.55)
        legend = [("filter", ORANGE), ("odometry alone", BLUE), ("path", GREEN)]
        x = width - 12
        for name, colour in reversed(legend):
            (tw, _), _ = cv2.getTextSize(name, FONT, 0.42, 1)
            x -= tw
            _text(img, name, (x, 24), colour, 0.42)
            x -= 14
        bottom = height - NUMBERS_H - STRIP_H - PLOT_H - 20     # numbers, strip, plot, margins
        if world_map is not None:
            # Drawn on its own image, then copied: what goes out of the map (odometry far off) is cut
            shape = (bottom - 38, width - 24)
            view = MapView(world_map.width_mm, world_map.height_mm, 0, 0, shape[1], shape[0])
            area = self._map_layer(shape, view, world_map, grown, path).copy()
            self._draw_filter(area, view)
            img[38:bottom, 12:width - 12] = area
        else:
            _text(img, "no map yet", (12, 60), TEXT_DIM)
        self._draw_history(img, 12, bottom + 10, width - 24)
        self._draw_numbers(img, height - NUMBERS_H + 16)
        return img

    def _map_layer(self, shape, view, world_map, grown, path):
        """Arena, obstacles and path: drawn again only when one of them (or the size) changes."""
        key = (shape, world_map, grown, path)
        if self._layer is None or any(a is not b for a, b in zip(self._layer[0], key)):
            img = _canvas(*shape)
            self._draw_map(img, view, world_map, grown, path)
            self._layer = (key, img)
        return self._layer[1]

    def _draw_map(self, img, view, world_map, grown, path):
        corners = [(0, 0), (world_map.width_mm, 0), (world_map.width_mm, world_map.height_mm),
                   (0, world_map.height_mm)]
        cv2.polylines(img, [np.round(view.to_image(corners)).astype(np.int32)], True, FRAME, 1)
        for poly in grown or []:
            cv2.polylines(img, [np.round(view.to_image(poly)).astype(np.int32)], True, GROWN, 1, cv2.LINE_AA)
        for poly in world_map.obstacles:
            cv2.polylines(img, [np.round(view.to_image(poly)).astype(np.int32)], True, RED, 2, cv2.LINE_AA)
        if path is not None and len(path) >= 2:
            cv2.polylines(img, [np.round(view.to_image(path)).astype(np.int32)], False, GREEN, 2, cv2.LINE_AA)

    def _draw_filter(self, img, view):
        """Trails of the filter and of the odometry alone, their poses and the ellipse."""
        for part in self.odometry_trail:                         # dotted: one short segment out of two
            if len(part) >= 2:
                pts = np.round(view.to_image(part)).astype(np.int32)
                segments = [pts[i:i + 2] for i in range(0, len(pts) - 1, 2)]
                cv2.polylines(img, segments, False, BLUE, 2, cv2.LINE_AA)
        parts = [np.round(view.to_image(p)).astype(np.int32) for p in self.filter_trail if len(p) >= 2]
        if parts:
            cv2.polylines(img, parts, False, ORANGE, 2, cv2.LINE_AA)
        if self.odometry is not None:
            draw_pose(img, view, self.odometry, BLUE, length=45.0)
        if self.pose is not None:
            draw_estimate(img, view, self.pose, self.cov)

    def _draw_history(self, img, x0, y0, w):
        """Standard deviations of x and y over the last history_s seconds, and the strip of the events."""
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + PLOT_H), FRAME, 1)
        if not self.history:
            _text(img, "sigma x, y (mm): waiting for the filter", (x0 + 6, y0 + 16), TEXT_DIM)
            return
        t, sx, sy = np.array([h[:3] for h in self.history], dtype=float).T
        events = [h[3] for h in self.history]
        t_end = t[-1]
        top = max(20.0, sx.max(), sy.max())
        _text(img, f"sigma x, y (mm), last {self.history_s:.0f} s", (x0 + 6, y0 + 16), TEXT_DIM)
        _text(img, f"{top:.0f}", (x0 + w - 30, y0 + 16), TEXT_DIM)
        px = x0 + w * (1.0 - (t_end - t) / self.history_s)
        for s, colour in ((sx, ORANGE), (sy, LIGHT_ORANGE)):
            pts = np.c_[px, y0 + PLOT_H - 4 - s / top * (PLOT_H - 26)]
            cv2.polylines(img, [np.round(pts).astype(np.int32)], False, colour, 2, cv2.LINE_AA)
        # strip: one rectangle per run of the same event, from its first sample to the next run
        ys = y0 + PLOT_H + 4
        ends = np.round(np.append(px, x0 + w)).astype(int)
        start = 0
        for i in range(1, len(events) + 1):
            if i == len(events) or events[i] != events[start]:
                a, b = ends[start], ends[i]
                cv2.rectangle(img, (a, ys), (max(a, b), ys + STRIP_H), EVENT_COLOURS.get(events[start], FRAME), -1)
                start = i

    def _draw_numbers(self, img, y):
        """Line 1: uncertainty of the heading, distance of the last camera pose (rejected above the gate).
        Line 2: gap between the odometry alone and the filter."""
        if self.pose is None:
            return
        used = self.event in ("camera", "rejected", "reset") and self.distance is not None
        camera = f"camera d2 {self.distance:.1f} (gate {self.gate:.1f})" if used else "camera d2 -"
        _text(img, f"sigma heading {np.degrees(self.std[2]):.1f} deg     {camera}", (12, y))
        gap = self.odometry - self.pose
        turn = (gap[2] + np.pi) % (2 * np.pi) - np.pi
        _text(img, f"odometry alone - filter: {np.hypot(gap[0], gap[1]):.0f} mm, {np.degrees(turn):+.0f} deg",
              (12, y + 20))
