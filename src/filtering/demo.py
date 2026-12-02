"""Demonstrators of the Kalman filter for the report (section 5.15), run from report.ipynb.

Two questions, asked of a run of the robot (a log):
- hidden_camera(log, start, duration): the camera is hidden from the filter for a while. The filter goes on with
  the odometry alone and its ellipse grows; the camera, still recorded, shows where the robot really was. When
  the camera is back, the filter jumps back on it.
- kidnapping(log, at, shift): the robot is moved by hand (here: its camera poses are shifted from time `at` on,
  while the odometry has seen nothing). The filter rejects the camera poses that are too far from its
  prediction (gate), then restarts on the camera after 3 rejections in a row.

The log can be a run saved earlier (data/tracker_logs/, no robot needed), or a run recorded from the notebook
with the robot and the webcam:

    rig = await connect_rig()                                   # webcam + Thymio, as main.py
    log = await drive_and_record(rig, duration=40, hide=[(15, 8)])
    hidden_camera(log, 15, 8)
    await close_rig(rig)

drive_and_record() drives the robot around a rectangle in the middle of the arena, in closed loop on the filter
pose (motion control of section 6), shows the camera image and the panel of the filter of the live window
(section 8), and logs every iteration in the format of notebooks/tracker_live.py, the camera included while it
is hidden from the filter, so that it stays the reference.

Every replay uses PoseTracker as main.py does (accuracy of the camera by place, camera delay, gate, restart).
"""
import asyncio
import csv
import datetime
import os
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .odometry import load_calibration, wrap_angle
from .tracker import CAMERA_EXTRA_DELAY, LOG_DIR, LOG_FIELDS, PoseTracker

# Runs of the final arena used when no robot is connected (see report section 5.15)
DEFAULT_LOG = os.path.normpath(os.path.join(LOG_DIR, "fsm_20261201_160333.csv"))         # 67 s, camera 100 %
REAL_KIDNAPPING_LOG = os.path.normpath(os.path.join(LOG_DIR, "fsm_20261201_160516.csv"))  # lifted, put back

# Colours of the panel of the live window (src/filter_panel.py), for matplotlib
EVENT_COLOURS = {"init": "#5ac85a", "camera": "#5ac85a", "no camera": "#5a5a5a", "rejected": "#e65050",
                 "reset": "#b478dc", "waiting": "#ffffff"}
CAMERA_C, FILTER_C, HIDDEN_C = "tab:green", "tab:orange", "tab:red"

CONTROL_PERIOD = 0.1        # s, as main.py
WAYPOINT_RADIUS = 40.0      # mm: next corner of the rectangle when the filter pose is this close
LINK_TIMEOUT_S = 1.5        # s without new values from the Thymio: link lost (as main.py)
SEND_TIMEOUT_S = 1.0        # s for a motor command (as main.py)
DEMO_FIELDS = LOG_FIELDS + ["ground_0", "ground_1"]


# ====================================================================== logs and replay
def load_log(path):
    """A log of tracker_live.py, main.py or drive_and_record() as arrays (nan where empty)."""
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


def replay(log, hide=(), shift=None, at=None, robot="baptiste"):
    """Run PoseTracker on `log` (dict of load_log, or a path).
    hide: windows (start [s], duration [s]) where the camera is hidden from the filter, on top of the ones of
    the log itself. shift (dx [mm], dy [mm], dtheta [deg]) is added to every camera pose from time `at` [s] on:
    the robot was moved by hand and the odometry did not see it."""
    log = load_log(log) if isinstance(log, str) else log
    calib = load_calibration(robot=robot)
    tracker = PoseTracker(calib)                     # camera accuracy by place, as main.py
    n = len(log["t"])
    hidden = log.get("camera_hidden", np.zeros(n)) == 1
    for start, duration in hide:
        hidden |= (log["time"] >= start) & (log["time"] < start + duration)
    camera = np.c_[log["cam_x"], log["cam_y"], log["cam_theta"]]
    if shift is not None and at is not None:
        moved = log["time"] >= at
        camera[moved] += [shift[0], shift[1], np.radians(shift[2])]
        camera[moved, 2] = wrap_angle(camera[moved, 2])
    pose, cov, odo = np.full((n, 3), np.nan), np.full((n, 3, 3), np.nan), np.full((n, 3), np.nan)
    given, d2, events = np.zeros(n, bool), np.full(n, np.nan), []
    for i in range(n):
        cam = None
        if not hidden[i] and not np.isnan(camera[i, 0]):
            cam = tuple(camera[i])
        t_cam = None if np.isnan(log["cam_t_capture"][i]) else log["cam_t_capture"][i]
        p = tracker.update(log["speed_left"][i], log["speed_right"][i], cam, t=log["t"][i], t_camera=t_cam)
        events.append(tracker.last_event)
        given[i] = cam is not None
        if cam is not None and tracker.last_event in ("camera", "rejected", "reset"):
            d2[i] = tracker.last_distance
        if p is not None:
            pose[i], cov[i], odo[i] = p, tracker.P, tracker.odometry_pose
    return Replay(log["time"], pose, cov, odo, camera, given, hidden, events, d2,
                  log["cam_t_capture"] - log["t"][0])


def _ellipse(mean, cov, n_sigma=2.0, n=48):
    vals, vecs = np.linalg.eigh(cov)
    a = np.linspace(0, 2 * np.pi, n)
    return (vecs @ (n_sigma * np.sqrt(np.clip(vals, 0, None))[:, None] * np.stack([np.cos(a), np.sin(a)]))).T + mean


def _filter_at(r: Replay, t, last_row):
    """Filter pose and standard deviations at time t, interpolated between the iterations up to `last_row`."""
    ok = ~np.isnan(r.pose[:, 0])
    ok[last_row + 1:] = False
    th = np.unwrap(r.pose[ok, 2])
    pose = [np.interp(t, r.time[ok], v) for v in (r.pose[ok, 0], r.pose[ok, 1], th)]
    std = [np.interp(t, r.time[ok], r.std[ok, j]) for j in range(3)]
    return np.array(pose), np.array(std)


def _errors(r: Replay, rows):
    """Filter - camera at the time each image was taken (as notebooks/tune_filter.py), for these rows.
    When the image was given to the filter, the estimate before it is used (row i already contains its update).
    Returns (time, error (k, 3), std (k, 3))."""
    out_t, out_e, out_s = [], [], []
    started = ~np.isnan(r.pose[:, 0])
    for i in rows:
        if np.isnan(r.camera[i, 0]) or np.isnan(r.t_capture[i]):
            continue
        last = i - 1 if r.given[i] else i
        tc = r.t_capture[i] - CAMERA_EXTRA_DELAY
        if last < 0 or not started[:last + 1].any() or tc < r.time[np.argmax(started)]:
            continue
        p, s = _filter_at(r, tc, last)
        e = p - r.camera[i]
        e[2] = wrap_angle(e[2])
        out_t.append(tc)
        out_e.append(e)
        out_s.append(s)
    return np.array(out_t), np.array(out_e).reshape(-1, 3), np.array(out_s).reshape(-1, 3)


def _event_strip(ax, r: Replay, t0, t1):
    """What the filter did at each iteration: camera pose used green, no camera grey, rejected red, restart violet."""
    for i in np.flatnonzero((r.time >= t0) & (r.time <= t1))[:-1]:
        ax.axvspan(r.time[i], r.time[i + 1], color=EVENT_COLOURS.get(r.event[i], "white"), lw=0)
    ax.set_yticks([])
    ax.set_xlim(t0, t1)


# ====================================================================== demonstrator A: camera hidden
def hidden_camera(log=DEFAULT_LOG, start=20.0, duration=10.0, margin=4.0, robot="baptiste"):
    """Hide the camera from the filter between `start` and `start + duration` [s] and show what happens.
    Returns the Replay."""
    import matplotlib.pyplot as plt

    log = load_log(log) if isinstance(log, str) else log
    end_time = log["time"][-1]
    start = float(np.clip(start, 0.0, end_time))
    duration = float(np.clip(duration, 0.0, end_time - start))
    r = replay(log, hide=[(start, duration)], robot=robot)
    stop = start + duration
    win = (r.time >= start - margin) & (r.time <= stop + margin)
    inside = (r.time >= start) & (r.time < stop)

    fig = plt.figure(figsize=(14, 6.2))
    grid = fig.add_gridspec(4, 2, width_ratios=[1.05, 1], height_ratios=[1, 1, 1, 0.22], hspace=0.35)
    ax = fig.add_subplot(grid[:, 0])
    cam = win & ~np.isnan(r.camera[:, 0])
    ax.plot(r.camera[cam, 0], r.camera[cam, 1], ".", color=CAMERA_C, ms=4, label="camera (the reference)")
    ax.plot(r.pose[win, 0], r.pose[win, 1], "-", color=FILTER_C, lw=1.5, label="filter")
    ax.plot(r.pose[inside, 0], r.pose[inside, 1], "-", color=HIDDEN_C, lw=2.5,
            label="filter, camera hidden (odometry only)")
    if inside.any():
        rows = np.flatnonzero(inside)          # camera hidden: the filter is the odometry alone (prediction only)
        step = max(1, len(rows) // 8)
        for j in list(rows[::step]) + [rows[-1]]:
            e = _ellipse(r.pose[j, :2], r.cov[j, :2, :2])
            ax.plot(e[:, 0], e[:, 1], "-", color=FILTER_C, lw=0.8, alpha=0.7)
        back = [i for i in range(rows[-1] + 1, len(r.time)) if r.given[i]]
        if back:
            ax.plot(*r.camera[back[0], :2], "kx", ms=11, mew=2.5, label="first camera pose after")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.legend(fontsize=8, loc="best")
    ax.set_title(f"{log['name']}: camera hidden from {start:.0f} to {stop:.0f} s (2σ ellipses)", fontsize=10)

    t, err, std = _errors(r, np.flatnonzero(win))
    names = (("x [mm]", 1.0), ("y [mm]", 1.0), ("θ [deg]", np.degrees(1.0)))
    axes = []
    for k, (name, scale) in enumerate(names):
        bx = fig.add_subplot(grid[k, 1], sharex=axes[0] if axes else None)
        axes.append(bx)
        bx.axvspan(start, stop, color="0.9")
        if len(t):
            bx.fill_between(t, -3 * std[:, k] * scale, 3 * std[:, k] * scale, color=FILTER_C, alpha=0.2,
                            label="±3σ announced by the filter")
            bx.plot(t, err[:, k] * scale, color="k", lw=1, label="error: filter − camera")
        bx.set_ylabel(name)
        bx.grid(alpha=0.3)
        bx.tick_params(labelbottom=False)
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].set_title("error of the filter and its announced uncertainty (grey: camera hidden)", fontsize=10)
    sx = fig.add_subplot(grid[3, 1], sharex=axes[0])
    _event_strip(sx, r, max(0.0, start - margin), min(end_time, stop + margin))
    sx.set_xlabel("t [s]")
    plt.show()
    _summary_hidden(r, start, stop)
    return r


def _summary_hidden(r: Replay, start, stop):
    rows = np.flatnonzero((r.time >= start) & (r.time < stop))
    if len(rows) < 2 or np.isnan(r.pose[rows[0], 0]):
        print("The filter had not started yet at the start of this window (it waits for the first camera pose).")
        return
    o = r.odometry[rows]
    moved = np.sum(np.hypot(np.diff(o[:, 0]), np.diff(o[:, 1])))
    turned = np.degrees(np.sum(np.abs(wrap_angle(np.diff(o[:, 2])))))
    print(f"Camera hidden {stop - start:.1f} s: the robot drove {moved:.0f} mm and turned {turned:.0f}° "
          "(odometry).")
    back = [i for i in range(rows[-1] + 1, len(r.time)) if r.given[i]]
    if not back:
        print("The camera does not come back before the end of the log.")
        return
    i = back[0]
    t, err, std = _errors(r, [i])
    if len(t):
        e, s = err[0], std[0]
        print(f"When the camera came back (t = {r.time[i]:.1f} s): error {np.hypot(e[0], e[1]):.0f} mm and "
              f"{np.degrees(e[2]):+.1f}°; the filter announced σ = {s[0]:.0f} mm (x), {s[1]:.0f} mm (y), "
              f"{np.degrees(s[2]):.1f}° (θ), i.e. an error of {abs(e[0]) / s[0]:.1f}σ, {abs(e[1]) / s[1]:.1f}σ, "
              f"{abs(e[2]) / s[2]:.1f}σ.")
    if r.event[i] == "camera":
        print(f"That camera pose was used (d² = {r.d2[i]:.1f}, below the gate 16.3): the filter is back on the "
              f"camera, σ drops from {r.std[i - 1, 0]:.0f} to {r.std[i, 0]:.0f} mm in x.")
    else:
        print(f"That camera pose was {r.event[i]} (d² = {r.d2[i]:.1f}, gate 16.3).")


def hidden_camera_widget(log=DEFAULT_LOG, robot="baptiste"):
    """hidden_camera() with sliders (Jupyter only)."""
    import ipywidgets as w

    log = load_log(log) if isinstance(log, str) else log
    end = float(log["time"][-1])
    w.interact(lambda start, duration: hidden_camera(log, start, duration, robot=robot),
               start=w.FloatSlider(min=0.0, max=end - 2.0, step=1.0, value=min(20.0, end / 3),
                                   continuous_update=False, description="start [s]"),
               duration=w.FloatSlider(min=1.0, max=min(40.0, end), step=1.0, value=10.0,
                                      continuous_update=False, description="hidden [s]"))


# ====================================================================== demonstrator B: kidnapping
def kidnapping(log=DEFAULT_LOG, at=None, shift=(0.0, 0.0, 0.0), margin=(4.0, 6.0), robot="baptiste"):
    """The robot is moved by hand at time `at` [s] by `shift` (dx [mm], dy [mm], dtheta [deg]): its camera
    poses are shifted from then on, the odometry saw nothing. With shift (0, 0, 0), the log is shown as it is
    (a real kidnapping, e.g. REAL_KIDNAPPING_LOG); `at` = None: around its first restart.
    Returns the Replay."""
    import matplotlib.pyplot as plt

    log = load_log(log) if isinstance(log, str) else log
    injected = any(abs(v) > 0 for v in shift) and at is not None
    r = replay(log, shift=shift if injected else None, at=at, robot=robot)
    if at is None:
        resets = [i for i, e in enumerate(r.event) if e == "reset"]
        at = r.time[resets[0]] - 1.0 if resets else r.time[-1] / 2
    t0, t1 = max(0.0, at - margin[0]), min(r.time[-1], at + margin[1])
    win = (r.time >= t0) & (r.time <= t1)

    fig = plt.figure(figsize=(14, 5.6))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], height_ratios=[1, 0.12], hspace=0.3)
    ax = fig.add_subplot(grid[:, 0])
    cam = win & ~np.isnan(r.camera[:, 0])
    ax.plot(r.camera[cam, 0], r.camera[cam, 1], ".", color=CAMERA_C, ms=4, label="camera")
    # filter trail, broken at each restart (no line across the jump)
    rows = np.flatnonzero(win & ~np.isnan(r.pose[:, 0]))
    parts = np.split(rows, [k for k, i in enumerate(rows) if r.event[i] == "reset"])
    for k, part in enumerate(parts):
        ax.plot(r.pose[part, 0], r.pose[part, 1], "-", color=FILTER_C, lw=2, label="filter" if k == 0 else None)
    rej = [i for i in rows if r.event[i] == "rejected"]
    res = [i for i in rows if r.event[i] == "reset"]
    if rej:
        ax.plot(r.camera[rej, 0], r.camera[rej, 1], "x", color=EVENT_COLOURS["rejected"], ms=10, mew=2.5,
                label="camera pose rejected (gate)")
    if res:
        ax.plot(r.camera[res, 0], r.camera[res, 1], "*", color=EVENT_COLOURS["reset"], ms=16,
                label="filter restarted on the camera")
        j = res[0] - 1
        e = _ellipse(r.pose[j, :2], r.cov[j, :2, :2], n_sigma=3.0)
        ax.plot(e[:, 0], e[:, 1], ":", color=FILTER_C, lw=1.2, label="3σ before the restart")
    from ..vision import config                                  # whole arena: the jump is seen at its scale
    ax.add_patch(plt.Rectangle((0, 0), config.ARENA_W_MM, config.ARENA_H_MM, fill=False, color="0.5"))
    ax.set_xlim(-30, config.ARENA_W_MM + 30)
    ax.set_ylim(-30, config.ARENA_H_MM + 30)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.legend(fontsize=8, loc="best")
    what = (f"robot moved by ({shift[0]:+.0f} mm, {shift[1]:+.0f} mm, {shift[2]:+.0f}°) at {at:.1f} s"
            if injected else "as recorded")
    ax.set_title(f"{log['name']}: {what}", fontsize=10)

    bx = fig.add_subplot(grid[0, 1])
    ok = win & ~np.isnan(r.d2)
    colours = [EVENT_COLOURS.get(r.event[i], "k") for i in np.flatnonzero(ok)]
    bx.scatter(r.time[ok], np.maximum(r.d2[ok], 1e-2), c=colours, s=18, zorder=3)
    bx.axhline(16.3, color="k", ls="--", lw=1, label="gate 16.3 (χ², 3 dof, 99.9 %)")
    bx.set_yscale("log")
    bx.set_ylabel("d² of each camera pose")
    bx.grid(alpha=0.3, which="both")
    bx.legend(fontsize=8, loc="upper left")
    bx.set_title("distance of each camera pose to the prediction, in σ²", fontsize=10)
    bx.tick_params(labelbottom=False)
    sx = fig.add_subplot(grid[1, 1], sharex=bx)
    _event_strip(sx, r, t0, t1)
    bx.set_xlim(t0, t1)
    sx.set_xlabel("t [s]")
    plt.show()

    print("What the filter did:")
    for i in np.flatnonzero(win):
        if r.event[i] in ("rejected", "reset"):
            print(f"  t = {r.time[i]:5.1f} s  camera pose {r.event[i]:8s}  d² = {r.d2[i]:8.1f}")
    if not res:
        print("  no restart in this window")
    elif rej:
        print(f"  -> restarted {r.time[res[0]] - r.time[rej[0]]:.2f} s after the first rejected pose")
    return r


def kidnapping_widget(log=DEFAULT_LOG, robot="baptiste"):
    """kidnapping() with sliders (Jupyter only)."""
    import ipywidgets as w

    log = load_log(log) if isinstance(log, str) else log
    end = float(log["time"][-1])
    w.interact(lambda at, dx, dy, dtheta: kidnapping(log, at, (dx, dy, dtheta), robot=robot),
               at=w.FloatSlider(min=2.0, max=end - 2.0, step=0.5, value=min(30.0, end / 2),
                                continuous_update=False, description="moved at [s]"),
               dx=w.FloatSlider(min=-400, max=400, step=10, value=200, continuous_update=False, description="dx [mm]"),
               dy=w.FloatSlider(min=-400, max=400, step=10, value=0, continuous_update=False, description="dy [mm]"),
               dtheta=w.FloatSlider(min=-180, max=180, step=5, value=0, continuous_update=False,
                                    description="dθ [deg]"))


# ====================================================================== with the robot and the webcam
@dataclass
class Rig:
    vision: object
    client: object
    node: object
    calib: object


async def connect_rig(robot=None, vision=None, client=None):
    """Open the webcam, find the 4 corner markers, connect the Thymio and load its calibration (as main.py).
    robot: name of the calibration folder (data/calibration/robot_<name>), if the Thymio's own name is not in
    any calibration file. vision / client: replacements for tests (simulated camera and robot)."""
    from ..robot import connect
    from ..vision import Vision

    if vision is None:
        vision = Vision()
        print("Webcam opened; looking for the 4 corner markers...")
        vision.setup(timeout=20.0)
        print("Arena found.")
    client, node = await connect(client)
    calib = (load_calibration(robot=robot) if robot is not None
             else load_calibration(thymio_name=node.props["name"]))
    print(f"Calibration of robot '{calib.robot}' loaded.")
    return Rig(vision, client, node, calib)


async def close_rig(rig: Rig):
    """Stop the motors, release the Thymio and the webcam."""
    from ..robot import disconnect

    try:
        await asyncio.wait_for(disconnect(rig.node), 2 * SEND_TIMEOUT_S)
    except asyncio.TimeoutError:
        print("The Thymio does not answer: not unlocked (restart it).")
    if hasattr(rig.client, "disconnect"):
        rig.client.disconnect()
    rig.vision.close()
    print("Thymio and webcam released.")


async def stop(rig: Rig):
    """Emergency stop."""
    from ..robot import set_motors

    await set_motors(rig.node, 0, 0)


def rectangle(width_mm, height_mm, fraction=(0.5, 0.4)):
    """Corners of a rectangle in the middle of the arena (counterclockwise), for the robot to drive around."""
    cx, cy = width_mm / 2, height_mm / 2
    hw, hh = fraction[0] * width_mm / 2, fraction[1] * height_mm / 2
    return np.array([(cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)])


async def drive_and_record(rig: Rig, duration=40.0, hide: Sequence = (), show=True, name="demo",
                           corners: Optional[np.ndarray] = None, clock=time.monotonic):
    """Drive around a rectangle in the middle of the arena for `duration` s, in closed loop on the filter pose,
    and log every iteration to data/tracker_logs/<name>_<date>_<time>.csv. Returns the path of the log.

    hide: windows (start [s], duration [s]) where the camera is hidden from the filter: the robot then drives on
    the odometry alone, and the camera is still logged as the reference. Key h in the window does the same by
    hand, key q stops. Lifting the robot stops the motors (ground sensors); put it down elsewhere to see a
    kidnapping. The robot stops by itself 1 s after the last command (watchdog of the driver)."""
    from ..filter_panel import FilterPanel
    from ..local_navigation.config import GROUND_THRESHOLD
    from ..motion_control.motion_controller import MotionController
    from ..robot import set_motors, variable_updates
    from ..vision import Map, config

    world = Map(config.ARENA_W_MM, config.ARENA_H_MM, [])
    corners = rectangle(config.ARENA_W_MM, config.ARENA_H_MM) if corners is None else np.asarray(corners)
    tracker, controller, panel = PoseTracker(rig.calib), MotionController(), FilterPanel()
    path = os.path.normpath(os.path.join(LOG_DIR, f"{name}_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows, target, k_hand, k = [], (0, 0), False, None
    count, t_count = variable_updates(rig.node), clock()
    window = "Kalman filter demo (h: hide the camera, q: stop)"
    t_start, reason = clock(), f"{duration:.0f} s done"
    try:
        while clock() - t_start < duration:
            now = clock() - t_start
            left, right = rig.node.v.motor.left.speed, rig.node.v.motor.right.speed
            ground = list(rig.node.v.prox.ground.delta)[:2]
            cam = rig.vision.get_robot_pose()
            t_cam = rig.vision.t_capture if cam is not None else None
            hidden = k_hand or any(s <= now < s + d for s, d in hide)
            pose = tracker.update(left, right, None if hidden else cam, t=clock(), t_camera=t_cam)

            # the link: new values from the Thymio (not counted on a simulated robot)
            c = variable_updates(rig.node)
            if c is not None and c != count:
                count, t_count = c, clock()
            if c is not None and clock() - t_count > LINK_TIMEOUT_S:
                reason = f"link with the Thymio lost (no values for {clock() - t_count:.1f} s)"
                break

            lifted = all(g < GROUND_THRESHOLD for g in ground)
            if pose is None or lifted:
                target = (0, 0)
            else:
                if k is None:                                   # nearest corner first
                    k = int(np.argmin(np.hypot(*(corners - pose[:2]).T)))
                if np.hypot(*(corners[k] - pose[:2])) < WAYPOINT_RADIUS:
                    k = (k + 1) % len(corners)
                target = controller(pose, corners[k])
            try:
                await asyncio.wait_for(set_motors(rig.node, *target), SEND_TIMEOUT_S)
            except asyncio.TimeoutError:
                reason = "motor command not acknowledged (link lost)"
                break

            std = tracker.std if tracker.initialized else (None, None, None)
            rows.append([clock(), left, right, target[0], target[1], int(hidden),
                         *(cam if cam is not None else (None, None, None)), t_cam,
                         *(pose if pose is not None else (None, None, None)), *std,
                         tracker.last_event, tracker.last_camera_age, *ground])

            if show and getattr(rig.vision, "frame", None) is not None:
                key = _show(window, rig.vision, tracker, panel, world, corners, cam, hidden, lifted, now, duration)
                if key == ord("q"):
                    reason = "stopped with q"
                    break
                if key == ord("h"):
                    k_hand = not k_hand
            await rig.client.sleep(CONTROL_PERIOD)
    finally:
        try:
            await asyncio.wait_for(set_motors(rig.node, 0, 0), SEND_TIMEOUT_S)
        except asyncio.TimeoutError:
            pass                                                # its watchdog stops it within 1 s
        if show:
            import cv2
            try:
                cv2.destroyWindow(window)
                cv2.waitKey(1)
            except cv2.error:                                   # the window was never opened
                pass
        with open(path, "w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(DEMO_FIELDS)
            writer.writerows(rows)
    print(f"{reason}; {len(rows)} iterations saved to {path}")
    return path


def _show(window, vision, tracker, panel, world, corners, cam, hidden, lifted, now, duration):
    """Camera image with both poses, and the panel of the filter of the live window beside it."""
    import cv2
    from ..filter_panel import GREEN, draw_estimate, draw_pose
    from ..vision.draw import draw

    img = draw(vision.frame, vision, path=list(map(tuple, np.vstack([corners, corners[:1]]))))
    if vision.arena is not None:
        if cam is not None:
            draw_pose(img, vision.arena, cam, GREEN)
        if tracker.initialized:
            draw_estimate(img, vision.arena, tracker.pose, tracker.P)
    scale = 648 / img.shape[0]
    img = cv2.resize(img, None, fx=scale, fy=scale)
    text = (f"{now:4.0f}/{duration:.0f} s   filter: {tracker.last_event}"
            + ("   CAMERA HIDDEN FROM THE FILTER" if hidden else "") + ("   LIFTED: motors off" if lifted else ""))
    cv2.putText(img, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if hidden else (255, 255, 255), 2,
                cv2.LINE_AA)
    panel.record(tracker)
    side = panel.draw(440, img.shape[0], world, None, np.vstack([corners, corners[:1]]))
    cv2.imshow(window, np.hstack([img, side]))
    return cv2.waitKey(1) & 0xFF
