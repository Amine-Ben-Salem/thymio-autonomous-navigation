"""Demonstrators of the Kalman filter for the report (section 5.13), run from Group_T17_report.ipynb on runs of main.py
saved in data/tracker_logs/ (no robot needed).

Two questions, asked of a run of the robot (a log):
- hidden_camera(log, start, duration): the camera is hidden from the filter for a while. The filter goes on with
  the odometry alone and its ellipse grows; the camera, still recorded, shows where the robot really was. When
  the camera is back, the filter jumps back on it.
- kidnapping(log, at, shift): the robot is moved by hand (here: its camera poses are shifted from time `at` on,
  while the odometry has seen nothing). The filter rejects the camera poses that are too far from its
  prediction (gate), then restarts on the camera after 3 rejections in a row.

hidden_camera_widget() and kidnapping_widget() are the same with sliders, redrawn while a slider moves. To follow
the slider, a new figure takes about 20 ms instead of half a second with matplotlib: the filter is only run again
from the iteration that changes (Replayer), and the figure is drawn with OpenCV, as the live window.

Every replay uses PoseTracker as main.py does (accuracy of the camera by place, camera delay, gate, restart).
"""
import copy
import csv
import html
import os
from dataclasses import dataclass

import cv2
import numpy as np

from .odometry import load_calibration, wrap_angle
from .tracker import CAMERA_EXTRA_DELAY, GATE, LOG_DIR, PoseTracker

# Runs of main.py on the final arena (report section 5.13)
DEFAULT_LOG = os.path.normpath(os.path.join(LOG_DIR, "fsm_20261201_160333.csv"))         # 67 s, camera 100 %
REAL_KIDNAPPING_LOG = os.path.normpath(os.path.join(LOG_DIR, "fsm_20261201_160516.csv"))  # lifted, put back

# Colours (BGR, OpenCV) on a white figure; the events have the colours of the panel of the live window
WHITE, INK, DIM, GRID = (255, 255, 255), (40, 40, 40), (110, 110, 110), (232, 232, 232)
CAMERA_C, FILTER_C, HIDDEN_C = (40, 160, 40), (0, 140, 255), (40, 40, 215)
BAND_C, HIDDEN_BG = (200, 228, 255), (232, 232, 232)
EVENT_COLOURS = {"init": (90, 200, 90), "camera": (90, 200, 90), "no camera": (160, 160, 160),
                 "rejected": (80, 80, 230), "reset": (220, 120, 180), "waiting": WHITE}
FONT = cv2.FONT_HERSHEY_SIMPLEX
FIG_W, FIG_H = 1120, 470          # pixels of a figure
MAP_BOX = (60, 44, 540, 430)      # left, top, right, bottom: the map
RIGHT_L, RIGHT_R = 620, 1100      # the plots on the right
STRIP_TOP, STRIP_H = 398, 12      # the strip of the filter events
SHIFT, SUB = 4, 16                # curves drawn with 1/16 pixel precision
JPEG_QUALITY = 95                 # JPEG: 2-8 ms to encode a figure, against 15-45 ms in PNG


# ====================================================================== logs and replay
def load_log(path):
    """A log of main.py or tracker_live.py as arrays (nan where empty)."""
    with open(path) as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        raise ValueError(f"empty log: {path}")
    log = {k: np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in rows])
           for k in rows[0] if k != "event"}
    log["event"] = [r["event"] for r in rows]
    log["name"] = os.path.basename(path)
    log["path"] = path
    log["time"] = log["t"] - log["t"][0]
    return log


@dataclass
class Replay:
    """The filter run again on a log. Arrays have one row per iteration of the log (nan before the start)."""
    time: np.ndarray        # s since the start of the log
    pose: np.ndarray        # (n, 3) filter pose
    cov: np.ndarray         # (n, 3, 3) its covariance
    odometry: np.ndarray    # (n, 3) odometry alone (never corrected by the camera)
    camera: np.ndarray      # (n, 3) camera pose of the log (nan: none), shifted if `shift` was given
    given: np.ndarray       # (n,) bool: the camera pose was given to the filter
    hidden: np.ndarray      # (n,) bool: the camera was hidden from the filter
    event: list             # what the filter did (camera, no camera, rejected, reset, ...)
    d2: np.ndarray          # (n,) innovation distance of the camera pose given (nan: none given)
    t_capture: np.ndarray   # (n,) capture time of the camera image, on the clock of the log

    @property
    def std(self):
        return np.sqrt(np.diagonal(self.cov, axis1=1, axis2=2))


def _camera_poses(log, shift=None, at=None):
    """Camera poses of the log, shifted by (dx [mm], dy [mm], dtheta [deg]) from time `at` [s] on."""
    camera = np.c_[log["cam_x"], log["cam_y"], log["cam_theta"]]
    if shift is not None and at is not None:
        moved = log["time"] >= at
        camera[moved] += [shift[0], shift[1], np.radians(shift[2])]
        camera[moved, 2] = wrap_angle(camera[moved, 2])
    return camera


def _empty_replay(log, camera, hidden):
    n = len(log["t"])
    return Replay(log["time"], np.full((n, 3), np.nan), np.full((n, 3, 3), np.nan), np.full((n, 3), np.nan),
                  camera, np.zeros(n, bool), hidden, [""] * n, np.full(n, np.nan),
                  log["cam_t_capture"] - log["t"][0])


def _step(tracker, log, i, r: Replay):
    """Iteration i of the log through the tracker, written into the row i of r."""
    cam = None if r.hidden[i] or np.isnan(r.camera[i, 0]) else tuple(r.camera[i])
    t_cam = None if np.isnan(log["cam_t_capture"][i]) else log["cam_t_capture"][i]
    p = tracker.update(log["speed_left"][i], log["speed_right"][i], cam, t=log["t"][i], t_camera=t_cam)
    r.event[i] = tracker.last_event
    r.given[i] = cam is not None
    used = cam is not None and tracker.last_event in ("camera", "rejected", "reset")
    r.d2[i] = tracker.last_distance if used else np.nan
    if p is None:
        r.pose[i], r.cov[i], r.odometry[i] = np.nan, np.nan, np.nan
    else:
        r.pose[i], r.cov[i], r.odometry[i] = p, tracker.P, tracker.odometry_pose


def _hidden_rows(log, hide):
    hidden = log.get("camera_hidden", np.zeros(len(log["t"]))) == 1
    for start, duration in hide:
        hidden |= (log["time"] >= start) & (log["time"] < start + duration)
    return hidden


def replay(log, hide=(), shift=None, at=None, robot="baptiste"):
    """Run PoseTracker on `log` (dict of load_log, or a path).
    hide: windows (start [s], duration [s]) where the camera is hidden from the filter, on top of the ones of
    the log itself. shift (dx [mm], dy [mm], dtheta [deg]) is added to every camera pose from time `at` [s] on:
    the robot was moved by hand and the odometry did not see it."""
    log = load_log(log) if isinstance(log, str) else log
    r = _empty_replay(log, _camera_poses(log, shift, at), _hidden_rows(log, hide))
    tracker = PoseTracker(load_calibration(robot=robot))        # camera accuracy by place, as main.py
    for i in range(len(log["t"])):
        _step(tracker, log, i, r)
    return r


class Replayer:
    """Replays of one log, fast enough to follow a slider.

    The filter is run once on the log as recorded, with a copy of the tracker kept before every iteration. A replay
    with the camera hidden from `start`, or the robot moved at `at`, is the same up to that iteration: it starts
    from the copy kept there and runs only the iterations after it, up to `until` [s]. On these iterations the
    result is the one of replay() (tested); the iterations after `until` are left empty."""

    def __init__(self, log, robot="baptiste"):
        self.log = load_log(log) if isinstance(log, str) else log
        self.base = _empty_replay(self.log, _camera_poses(self.log), _hidden_rows(self.log, ()))
        self._copies = []
        tracker = PoseTracker(load_calibration(robot=robot))
        for i in range(len(self.log["t"])):
            self._copies.append(copy.deepcopy(tracker))
            _step(tracker, self.log, i, self.base)

    @property
    def end_time(self):
        return float(self.log["time"][-1])

    def run(self, hide=None, shift=None, at=None, until=None):
        """Replay with the camera hidden in hide = (start [s], duration [s]), or with the camera poses shifted by
        `shift` (dx [mm], dy [mm], dtheta [deg]) from `at` [s] on."""
        time, n = self.log["time"], len(self.log["t"])
        hidden = _hidden_rows(self.log, [hide] if hide is not None else [])
        camera = _camera_poses(self.log, shift, at)
        changed = np.flatnonzero(hidden != self.base.hidden) if hide is not None else np.array([], int)
        if shift is not None and at is not None and any(abs(v) > 0 for v in shift):
            changed = np.r_[changed, np.flatnonzero(time >= at)]
        b = self.base
        r = Replay(time, b.pose.copy(), b.cov.copy(), b.odometry.copy(), camera, b.given.copy(), hidden,
                   list(b.event), b.d2.copy(), b.t_capture)
        if not len(changed):
            return r
        first = int(changed.min())
        last = n if until is None else max(first, int(np.searchsorted(time, until, side="right")))
        tracker = copy.deepcopy(self._copies[first])
        for i in range(first, last):
            _step(tracker, self.log, i, r)
        r.pose[last:], r.cov[last:], r.odometry[last:], r.d2[last:] = np.nan, np.nan, np.nan, np.nan
        r.given[last:] = False
        r.event[last:] = [""] * (n - last)
        return r


def _ellipse(mean, cov, n_sigma=2.0, n=48):
    vals, vecs = np.linalg.eigh(cov)
    a = np.linspace(0, 2 * np.pi, n)
    return (vecs @ (n_sigma * np.sqrt(np.clip(vals, 0, None))[:, None] * np.stack([np.cos(a), np.sin(a)]))).T + mean


def _errors(r: Replay, rows):
    """Filter - camera at the time each image was taken (as notebooks/tune_filter.py), for these rows.
    When the image was given to the filter, the estimate before it is used (row i already contains its update):
    the filter is interpolated between its iterations up to that one, and held at its value after it.
    Returns (time, error (k, 3), std (k, 3))."""
    rows = np.asarray(rows, int)
    started = ~np.isnan(r.pose[:, 0])
    if not len(rows) or not started.any():
        return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3))
    rows = rows[~np.isnan(r.camera[rows, 0]) & ~np.isnan(r.t_capture[rows]) & started[rows]]
    last = np.where(r.given[rows], rows - 1, rows)
    tc = r.t_capture[rows] - CAMERA_EXTRA_DELAY
    keep = (last >= 0) & started[np.maximum(last, 0)] & (tc >= r.time[np.argmax(started)])
    rows, last, tc = rows[keep], last[keep], tc[keep]
    t_ok = r.time[started]
    pose = np.c_[r.pose[started, :2], np.unwrap(r.pose[started, 2])]
    std = r.std[started]
    tq = np.minimum(tc, r.time[last])                       # never after the last iteration allowed
    p = np.stack([np.interp(tq, t_ok, pose[:, j]) for j in range(3)], axis=1)
    s = np.stack([np.interp(tq, t_ok, std[:, j]) for j in range(3)], axis=1)
    e = p - r.camera[rows]
    e[:, 2] = wrap_angle(e[:, 2])
    return tc, e, s


# ====================================================================== drawing (OpenCV)
def _canvas():
    return np.full((FIG_H, FIG_W, 3), 255, np.uint8)            # white (a scalar fill is much faster)


def _text(img, text, org, colour=INK, scale=0.45, thick=1, right=False):
    if right:
        (w, _), _ = cv2.getTextSize(text, FONT, scale, thick)
        org = (org[0] - w, org[1])
    cv2.putText(img, text, (int(org[0]), int(org[1])), FONT, scale, colour, thick, cv2.LINE_AA)


def _nice_step(span, n=5):
    """A round step (1, 2 or 5 times a power of ten) giving about n ticks over `span`."""
    raw = max(span, 1e-9) / n
    k = 10.0 ** np.floor(np.log10(raw))
    return next(m * k for m in (1, 2, 5, 10) if raw <= m * k)


def _ticks(lo, hi, n=5):
    step = _nice_step(hi - lo, n)
    return np.arange(np.ceil(lo / step) * step, hi + step * 1e-6, step)


def _label(v):
    v = 0.0 if abs(v) < 1e-9 else v                              # no "-0"
    return f"{v:g}" if abs(v) >= 1 or v == 0 else f"{v:.2g}"


class _Axes:
    """A rectangle of the image (pixels: left, top, right, bottom) showing data in xlim x ylim, y upwards.
    Drawing is clipped to the rectangle."""

    def __init__(self, img, box, xlim, ylim, ylog=False):
        self.full, self.box, self.xlim, self.ylim, self.ylog = img, box, xlim, ylim, ylog
        left, top, right, bottom = box
        self.img = img[top:bottom + 1, left:right + 1]         # a view: what is drawn outside is cut

    def px(self, x, y):
        """Data -> pixels of the view (float arrays of shape (k, 2))."""
        left, top, right, bottom = self.box
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        if self.ylog:
            y = np.log10(np.maximum(y, 1e-12))
        (x0, x1), (y0, y1) = self.xlim, self.ylim
        return np.stack([(x - x0) / (x1 - x0) * (right - left), (y1 - y) / (y1 - y0) * (bottom - top)], axis=1)

    def _pts(self, x, y):
        return np.round(self.px(x, y)).astype(np.int32)

    def line(self, x, y, colour, thick=1, closed=False):
        """A polyline, broken where a point is missing (nan)."""
        pts = self.px(x, y)
        segments, start = [], 0
        for k in list(np.flatnonzero(~np.isfinite(pts).all(axis=1))) + [len(pts)]:
            if k - start >= 2:
                segments.append(np.round(pts[start:k] * SUB).astype(np.int32))
            start = k + 1
        if segments:                                             # sub-pixel points: smooth curves
            cv2.polylines(self.img, segments, closed, colour, thick, cv2.LINE_AA, SHIFT)

    def dashed(self, x, y, colour, thick=1, on=6):
        pts = self.px(x, y)
        length = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        for d0 in np.arange(0, length[-1], 2 * on):
            seg = np.c_[np.interp(np.linspace(d0, min(d0 + on, length[-1]), 4), length, pts[:, 0]),
                        np.interp(np.linspace(d0, min(d0 + on, length[-1]), 4), length, pts[:, 1])]
            cv2.polylines(self.img, [np.round(seg * SUB).astype(np.int32)], False, colour, thick, cv2.LINE_AA, SHIFT)

    def dots(self, x, y, colours, radius=2):
        pts = self._pts(x, y)
        colours = [colours] * len(pts) if isinstance(colours, tuple) else colours
        for p, c in zip(pts, colours):
            cv2.circle(self.img, (int(p[0]), int(p[1])), radius, c, -1, cv2.LINE_AA)

    def marker(self, x, y, colour, kind=cv2.MARKER_TILTED_CROSS, size=14, thick=2):
        for p in self._pts(x, y):
            cv2.drawMarker(self.img, (int(p[0]), int(p[1])), colour, kind, size, thick, cv2.LINE_AA)

    def band(self, x, low, high, colour):
        """The area between two curves."""
        if len(x) < 2:
            return
        pts = np.r_[self.px(x, low), self.px(x[::-1], high[::-1])]
        cv2.fillPoly(self.img, [np.round(pts * SUB).astype(np.int32)], colour, cv2.LINE_AA, SHIFT)

    def vspan(self, x0, x1, colour):
        a, b = self.px([x0, x1], [self.ylim[0]] * 2)[:, 0]
        cv2.rectangle(self.img, (int(round(a)), 0), (int(round(b)), self.img.shape[0]), colour, -1)

    def hline(self, y, colour, thick=1):
        self.line(self.xlim, [y, y], colour, thick)

    def frame(self, xticks=True, yticks=True, xgrid=False, ygrid=False, xlabels=True):
        """The frame, ticks and their labels (drawn on the whole image, outside the rectangle)."""
        left, top, right, bottom = self.box
        if xticks:
            for v in _ticks(*self.xlim, n=6):
                u = int(round(left + self.px([v], [self.ylim[0]])[0, 0]))
                if xgrid:
                    cv2.line(self.full, (u, top), (u, bottom), GRID, 1)
                cv2.line(self.full, (u, bottom), (u, bottom + 4), DIM, 1)
                if xlabels:
                    (w, _), _ = cv2.getTextSize(_label(v), FONT, 0.38, 1)
                    _text(self.full, _label(v), (u - w // 2, bottom + 17), DIM, 0.38)
        if yticks:
            values = (10.0 ** np.arange(np.ceil(self.ylim[0]), np.floor(self.ylim[1]) + 1) if self.ylog
                      else _ticks(*self.ylim, n=4))
            for v in values:
                vv = np.log10(v) if self.ylog else v
                y = int(round(top + (self.ylim[1] - vv) / (self.ylim[1] - self.ylim[0]) * (bottom - top)))
                if ygrid:
                    cv2.line(self.full, (left, y), (right, y), GRID, 1)
                cv2.line(self.full, (left - 4, y), (left, y), DIM, 1)
                _text(self.full, _label(v), (left - 7, y + 4), DIM, 0.38, right=True)
        cv2.rectangle(self.full, (left, top), (right, bottom), DIM, 1)


def _map_axes(img, points, box=MAP_BOX, pad=40.0):
    """Axes with the same scale on x and y around these points (mm), with a grid."""
    pts = np.asarray(points, float).reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(axis=1)]
    lo, hi = (pts.min(axis=0), pts.max(axis=0)) if len(pts) else (np.zeros(2), np.ones(2) * 100)
    lo, hi = lo - pad, hi + pad
    left, top, right, bottom = box
    scale = min((right - left) / (hi[0] - lo[0]), (bottom - top) / (hi[1] - lo[1]))
    centre, half = (lo + hi) / 2, np.array([right - left, bottom - top]) / scale / 2
    ax = _Axes(img, box, (centre[0] - half[0], centre[0] + half[0]), (centre[1] - half[1], centre[1] + half[1]))
    ax.frame(xgrid=True, ygrid=True)
    _text(img, "x [mm]", (right, bottom + 32), DIM, 0.4, right=True)
    _text(img, "y [mm]", (left - 50, top - 8), DIM, 0.4)
    return ax


def _event_strip(img, r: Replay, t0, t1, top=STRIP_TOP):
    """What the filter did at each iteration (camera pose used green, no camera grey, rejected red, restart
    violet), with the time axis under it."""
    ax = _Axes(img, (RIGHT_L, top, RIGHT_R, top + STRIP_H), (t0, t1), (0, 1))
    rows = np.flatnonzero((r.time >= t0) & (r.time <= t1))
    first = 0
    for k in range(1, len(rows) + 1):                           # one rectangle per run of the same event
        if k == len(rows) or r.event[rows[k]] != r.event[rows[first]]:
            if r.event[rows[first]]:
                end = r.time[rows[k]] if k < len(rows) else r.time[rows[-1]]
                ax.vspan(r.time[rows[first]], end, EVENT_COLOURS.get(r.event[rows[first]], WHITE))
            first = k
    ax.frame(yticks=False)
    _text(img, "t [s]", (RIGHT_R, top + STRIP_H + 32), DIM, 0.4, right=True)
    _text(img, "filter: camera used / no camera / rejected / restart", (RIGHT_L, top - 4), DIM, 0.36)


def _legend(img, items, org):
    """Legend lines: (text, colour, kind) with kind 'line', 'thick', 'dot', 'cross' or 'band'."""
    x, y = org
    for text, colour, kind in items:
        if kind == "dot":
            cv2.circle(img, (x + 9, y - 4), 3, colour, -1, cv2.LINE_AA)
        elif kind == "cross":
            cv2.drawMarker(img, (x + 9, y - 4), colour, cv2.MARKER_TILTED_CROSS, 10, 2)
        elif kind == "star":
            cv2.drawMarker(img, (x + 9, y - 4), colour, cv2.MARKER_STAR, 12, 2)
        elif kind == "band":
            cv2.rectangle(img, (x, y - 9), (x + 18, y), colour, -1)
        else:
            cv2.line(img, (x, y - 4), (x + 18, y - 4), colour, 3 if kind == "thick" else 1, cv2.LINE_AA)
        _text(img, text, (x + 24, y), INK, 0.38)
        y += 16


def _jpeg(img):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()


# ====================================================================== demonstrator A: camera hidden
def _hidden_camera_image(rp: Replayer, start, duration, margin=4.0):
    """(JPEG, summary text, Replay): the camera hidden from the filter between `start` and `start + duration`."""
    start = float(np.clip(start, 0.0, rp.end_time))
    stop = start + float(np.clip(duration, 0.0, rp.end_time - start))
    t0, t1 = max(0.0, start - margin), min(rp.end_time, stop + margin)
    r = rp.run(hide=(start, stop - start), until=t1)
    win = (r.time >= t0) & (r.time <= t1)
    inside = (r.time >= start) & (r.time < stop)
    img = _canvas()
    _text(img, f"{rp.log['name']}: camera hidden from the filter from {start:.0f} to {stop:.0f} s",
          (12, 22), INK, 0.5)

    cam = win & ~np.isnan(r.camera[:, 0])
    ax = _map_axes(img, np.r_[r.camera[cam, :2], r.pose[win & ~np.isnan(r.pose[:, 0]), :2]])
    ax.dots(r.camera[cam, 0], r.camera[cam, 1], CAMERA_C)
    ax.line(r.pose[win, 0], r.pose[win, 1], FILTER_C, 2)
    hidden_rows = np.flatnonzero(inside & ~np.isnan(r.pose[:, 0]))
    if len(hidden_rows):
        ax.line(r.pose[hidden_rows, 0], r.pose[hidden_rows, 1], HIDDEN_C, 3)
        step = max(1, len(hidden_rows) // 8)
        for j in list(hidden_rows[::step]) + [hidden_rows[-1]]:
            e = _ellipse(r.pose[j, :2], r.cov[j, :2, :2])
            ax.line(e[:, 0], e[:, 1], FILTER_C, 1, closed=True)
        back = [i for i in range(hidden_rows[-1] + 1, len(r.time)) if r.given[i]]
        if back:
            ax.marker([r.camera[back[0], 0]], [r.camera[back[0], 1]], INK)
    _legend(img, [("camera (the reference)", CAMERA_C, "dot"), ("filter", FILTER_C, "line"),
                  ("filter, camera hidden: odometry alone", HIDDEN_C, "thick"),
                  ("2-sigma ellipses while hidden", FILTER_C, "line"), ("first camera pose after", INK, "cross")],
            (MAP_BOX[0] + 8, MAP_BOX[1] + 16))

    t, err, std = _errors(r, np.flatnonzero(win))
    _text(img, "error of the filter (filter - camera) inside the +-3 sigma it announces; grey: camera hidden",
          (RIGHT_L, 34), INK, 0.4)
    heights = [(46, 150), (162, 266), (278, 382)]
    names = [("x [mm]", 1.0), ("y [mm]", 1.0), ("theta [deg]", np.degrees(1.0))]
    for k, ((top, bottom), (name, scale)) in enumerate(zip(heights, names)):
        big = 5.0 if not len(t) else max(5.0, np.max(np.abs(err[:, k])) * scale, np.max(3 * std[:, k]) * scale)
        bx = _Axes(img, (RIGHT_L, top, RIGHT_R, bottom), (t0, t1), (-1.15 * big, 1.15 * big))
        bx.vspan(start, stop, HIDDEN_BG)
        if len(t):
            bx.band(t, -3 * std[:, k] * scale, 3 * std[:, k] * scale, BAND_C)
        bx.hline(0.0, GRID)
        if len(t):
            bx.line(t, err[:, k] * scale, INK, 1)
        bx.frame(xlabels=False)
        _text(img, name, (RIGHT_L + 6, top + 15), DIM, 0.4)
    _event_strip(img, r, t0, t1)
    return _jpeg(img), _summary_hidden(r, start, stop), r


def _summary_hidden(r: Replay, start, stop):
    """What happened while the camera was hidden, in words."""
    rows = np.flatnonzero((r.time >= start) & (r.time < stop))
    if len(rows) < 2 or np.isnan(r.pose[rows[0], 0]):
        return "The filter had not started yet at the start of this window (it waits for the first camera pose)."
    lines = []
    o = r.odometry[rows]
    moved = np.sum(np.hypot(np.diff(o[:, 0]), np.diff(o[:, 1])))
    turned = np.degrees(np.sum(np.abs(wrap_angle(np.diff(o[:, 2])))))
    lines.append(f"Camera hidden {stop - start:.1f} s: the robot drove {moved:.0f} mm and turned {turned:.0f}° "
                 "(odometry).")
    back = [i for i in range(rows[-1] + 1, len(r.time)) if r.given[i]]
    if not back:
        lines.append("The camera does not come back before the end of the log.")
        return "\n".join(lines)
    i = back[0]
    t, err, std = _errors(r, [i])
    if len(t):
        e, s = err[0], std[0]
        lines.append(f"When the camera came back (t = {r.time[i]:.1f} s): error {np.hypot(e[0], e[1]):.0f} mm and "
                     f"{np.degrees(e[2]):+.1f}°; the filter announced σ = {s[0]:.0f} mm (x), {s[1]:.0f} mm (y), "
                     f"{np.degrees(s[2]):.1f}° (θ), i.e. an error of {abs(e[0]) / s[0]:.1f}σ, "
                     f"{abs(e[1]) / s[1]:.1f}σ, {abs(e[2]) / s[2]:.1f}σ.")
    if r.event[i] == "camera":
        lines.append(f"That camera pose was used (d² = {r.d2[i]:.1f}, below the gate {GATE}): the filter is back "
                     f"on the camera, σ drops from {r.std[i - 1, 0]:.0f} to {r.std[i, 0]:.0f} mm in x.")
    else:
        lines.append(f"That camera pose was {r.event[i]} (d² = {r.d2[i]:.1f}, gate {GATE}).")
    return "\n".join(lines)


def hidden_camera(log=DEFAULT_LOG, start=20.0, duration=10.0, margin=4.0, robot="baptiste"):
    """Hide the camera from the filter between `start` and `start + duration` [s] and show what happens.
    Returns the Replay."""
    jpeg, text, r = _hidden_camera_image(Replayer(log, robot), start, duration, margin)
    _show(jpeg, text)
    return r


# ====================================================================== demonstrator B: kidnapping
def _kidnapping_image(rp: Replayer, at=None, shift=(0.0, 0.0, 0.0), margin=(4.0, 6.0)):
    """(JPEG, text of what the filter did, Replay): the robot moved by `shift` at `at` [s]; with no shift, the
    log as recorded, around its first restart when `at` is None."""
    from ..vision import config                                  # the whole arena: the jump is seen at its scale

    injected = at is not None and any(abs(v) > 0 for v in shift)
    if at is None:
        resets = [i for i, e in enumerate(rp.base.event) if e == "reset"]
        at = rp.base.time[resets[0]] - 1.0 if resets else rp.end_time / 2
    t0, t1 = max(0.0, at - margin[0]), min(rp.end_time, at + margin[1])
    r = rp.run(shift=shift, at=at, until=t1) if injected else rp.run()
    win = (r.time >= t0) & (r.time <= t1)
    img = _canvas()
    what = (f"robot moved by ({shift[0]:+.0f} mm, {shift[1]:+.0f} mm, {shift[2]:+.0f} deg) at {at:.1f} s"
            if injected else "as recorded")
    _text(img, f"{rp.log['name']}: {what}", (12, 22), INK, 0.5)

    w_mm, h_mm = config.ARENA_W_MM, config.ARENA_H_MM
    ax = _map_axes(img, [(0, 0), (w_mm, h_mm)], pad=30.0)
    ax.line([0, w_mm, w_mm, 0], [0, 0, h_mm, h_mm], DIM, 1, closed=True)
    cam = win & ~np.isnan(r.camera[:, 0])
    ax.dots(r.camera[cam, 0], r.camera[cam, 1], CAMERA_C)
    rows = np.flatnonzero(win & ~np.isnan(r.pose[:, 0]))
    for part in np.split(rows, [k for k, i in enumerate(rows) if r.event[i] == "reset"]):
        if len(part) >= 2:                                        # broken at each restart: no line across the jump
            ax.line(r.pose[part, 0], r.pose[part, 1], FILTER_C, 2)
    rej = [i for i in rows if r.event[i] == "rejected"]
    res = [i for i in rows if r.event[i] == "reset"]
    if res:
        e = _ellipse(r.pose[res[0] - 1, :2], r.cov[res[0] - 1, :2, :2], n_sigma=3.0)
        ax.dashed(np.r_[e[:, 0], e[:1, 0]], np.r_[e[:, 1], e[:1, 1]], FILTER_C, 1)
        ax.marker(r.camera[res, 0], r.camera[res, 1], EVENT_COLOURS["reset"], cv2.MARKER_STAR, 18)
    if rej:
        ax.marker(r.camera[rej, 0], r.camera[rej, 1], EVENT_COLOURS["rejected"])
    _legend(img, [("camera", CAMERA_C, "dot"), ("filter", FILTER_C, "line"),
                  ("camera pose rejected (gate)", EVENT_COLOURS["rejected"], "cross"),
                  ("filter restarted on the camera", EVENT_COLOURS["reset"], "star"),
                  ("3 sigma before the restart (dashed)", FILTER_C, "line")], (MAP_BOX[0] + 8, MAP_BOX[1] + 16))

    ok = win & ~np.isnan(r.d2)
    top = max(4.0, np.ceil(np.log10(max(np.nanmax(r.d2[ok]) if ok.any() else 1.0, 1.0))) + 0.3)
    bx = _Axes(img, (RIGHT_L, 46, RIGHT_R, 382), (t0, t1), (-2.0, top), ylog=True)
    bx.frame(ygrid=True, xlabels=False)
    bx.line([t0, t1], [GATE, GATE], INK, 1)
    _text(img, f"gate {GATE} (chi2, 3 dof, 99.9 %)", (RIGHT_R - 6, int(46 + bx.px([t0], [GATE])[0, 1]) - 6), INK,
          0.38, right=True)
    bx.dots(r.time[ok], np.maximum(r.d2[ok], 1e-2), [EVENT_COLOURS.get(r.event[i], INK) for i in np.flatnonzero(ok)],
            radius=4)
    _text(img, "distance d2 of each camera pose to the prediction (log scale, in sigma squared)", (RIGHT_L, 34),
          INK, 0.4)
    _event_strip(img, r, t0, t1)

    lines = ["What the filter did:"]
    for i in np.flatnonzero(win):
        if r.event[i] in ("rejected", "reset"):
            lines.append(f"  t = {r.time[i]:5.1f} s  camera pose {r.event[i]:8s}  d² = {r.d2[i]:8.1f}")
    if not res:
        lines.append("  no restart in this window")
    elif rej:
        lines.append(f"  -> restarted {r.time[res[0]] - r.time[rej[0]]:.2f} s after the first rejected pose")
    return _jpeg(img), "\n".join(lines), r


def kidnapping(log=DEFAULT_LOG, at=None, shift=(0.0, 0.0, 0.0), margin=(4.0, 6.0), robot="baptiste"):
    """The robot is moved by hand at time `at` [s] by `shift` (dx [mm], dy [mm], dtheta [deg]): its camera
    poses are shifted from then on, the odometry saw nothing. With shift (0, 0, 0), the log is shown as it is
    (a real kidnapping, e.g. REAL_KIDNAPPING_LOG); `at` = None: around its first restart.
    Returns the Replay."""
    jpeg, text, r = _kidnapping_image(Replayer(log, robot), at, shift, margin)
    _show(jpeg, text)
    return r


# ====================================================================== in the notebook
def _show(jpeg, text):
    """The figure and its text in the notebook (the text alone outside it)."""
    try:
        from IPython import get_ipython
        from IPython.display import Image, display
        if get_ipython() is not None:
            display(Image(data=jpeg, format="jpeg"))
    except ImportError:
        pass
    print(text)


def _call_later(callback, delay=0.01):
    """Run callback after `delay` s in the event loop of the Jupyter kernel; at once outside a kernel."""
    try:
        from IPython import get_ipython
        loop = get_ipython().kernel.io_loop
    except AttributeError:                                   # no IPython kernel (tests, plain Python)
        callback()
        return
    loop.call_later(delay, callback)


def _live(controls, render, rows):
    """Show the `controls` (ipywidgets by name, laid out in `rows`) above the figure (JPEG) and the text returned
    by render(**values), drawn again when a control moves.

    As in the simulation of the global navigation (section 3.5), the figure is an Image widget whose picture is
    replaced: its value can be changed at any time, which an output area cannot (Jupyter only puts output there
    while it handles the message of the slider), and a saved notebook keeps the last figure. A new figure takes
    about 20 ms; the positions asked while one is drawn are not queued, only the last one is drawn next, so the
    figure follows the slider without lagging behind it."""
    import ipywidgets as w
    from IPython.display import display

    image = w.Image(format="jpeg", layout=w.Layout(width="100%", max_width=f"{FIG_W}px"))
    text = w.HTML()
    pending = []

    def redraw():
        pending.clear()
        try:
            jpeg, summary = render(**{name: c.value for name, c in controls.items()})
            image.value = jpeg
            text.value = f"<pre>{html.escape(summary)}</pre>"
        except Exception as e:                              # shown under the figure, not lost in the kernel log
            text.value = f"<pre>Error: {html.escape(repr(e))}</pre>"

    def changed(_):
        if not pending:                                      # one drawing scheduled at a time, with the last values
            pending.append(True)
            _call_later(redraw)

    for c in controls.values():
        c.observe(changed, "value")
    display(w.VBox([w.HBox([controls[name] for name in row]) for row in rows] + [image, text]))
    redraw()


def _slider(description, low, high, step, value):
    import ipywidgets as w
    return w.FloatSlider(min=low, max=high, step=step, value=value, description=description,
                         continuous_update=True, style={"description_width": "initial"})


def hidden_camera_widget(log=DEFAULT_LOG, robot="baptiste"):
    """hidden_camera() with sliders (Jupyter only), redrawn while they move."""
    rp = Replayer(log, robot)
    controls = {"start": _slider("camera hidden from [s]", 0.0, rp.end_time - 2.0, 0.5, min(20.0, rp.end_time / 3)),
                "duration": _slider("for [s]", 1.0, min(40.0, rp.end_time), 0.5, 10.0)}
    _live(controls, lambda start, duration: _hidden_camera_image(rp, start, duration)[:2],
          rows=[("start", "duration")])


REAL_KIDNAPPING = "real kidnapping (1 Dec)"
SIMULATED_KIDNAPPING = "robot moved by the sliders"


def kidnapping_widget(log=DEFAULT_LOG, real_log=REAL_KIDNAPPING_LOG, robot="baptiste"):
    """kidnapping() with sliders (Jupyter only), redrawn while they move. The menu switches between the robot
    moved by the sliders in `log` and the real kidnapping recorded in `real_log` (the sliders are then unused)."""
    import ipywidgets as w

    rp, real = Replayer(log, robot), Replayer(real_log, robot)
    real_figure = _kidnapping_image(real)[:2]                    # it does not depend on the sliders
    controls = {"run": w.Dropdown(options=[SIMULATED_KIDNAPPING, REAL_KIDNAPPING], description="run",
                                  style={"description_width": "initial"}),
                "at": _slider("moved at [s]", 2.0, rp.end_time - 2.0, 0.5, min(30.0, rp.end_time / 2)),
                "dx": _slider("dx [mm]", -400, 400, 10, 200),
                "dy": _slider("dy [mm]", -400, 400, 10, 0),
                "dtheta": _slider("dθ [deg]", -180, 180, 5, 0)}

    def sliders_used(_=None):
        for name in ("at", "dx", "dy", "dtheta"):
            controls[name].disabled = controls["run"].value == REAL_KIDNAPPING

    controls["run"].observe(sliders_used, "value")

    def render(run, at, dx, dy, dtheta):
        if run == REAL_KIDNAPPING:
            return real_figure
        return _kidnapping_image(rp, at, (dx, dy, dtheta))[:2]

    _live(controls, render, rows=[("run", "at"), ("dx", "dy", "dtheta")])
