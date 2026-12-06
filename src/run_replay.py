"""A whole run of main.py, replayed from its log (report section 8.6; no robot, no camera needed).

Every trial of main.py saves data/tracker_logs/fsm_<date>_<time>.csv (wheel speeds, camera poses with their capture
time, ...) and ..._map.json (arena, obstacles, goal). From them this module shows what the brief asks of the section
that runs the whole project:
- the path chosen: the same visibility graph and A* as main.py, from the first filtered pose to the goal;
- where the robot is before filtering: the camera poses, and the odometry alone (the wheels, never corrected by the
  camera);
- where the system believes it is after filtering: the filter replayed with PoseTracker exactly as in main.py,
  with its 2-sigma ellipses and its uncertainty over time.

    from src.run_replay import whole_run
    whole_run()                      # the run of 1 December used in the report
"""
import json
import warnings

import numpy as np

from .filtering.demo import DEFAULT_LOG, load_log, replay
from .global_navigation import global_path_find
from .vision import Map, grow_obstacles, visibility_graph

# Matplotlib colours, the same meaning as in the live window
CAMERA_C, FILTER_C, ODOMETRY_C, PATH_C = "tab:green", "tab:orange", "tab:blue", "tab:green"
EVENT_COLOURS = {"init": "#5ac85a", "camera": "#5ac85a", "no camera": "#a0a0a0", "rejected": "#e65050",
                 "reset": "#b478dc", "waiting": "#ffffff", "": "#ffffff"}
ELLIPSE_EVERY_S = 6.0      # one 2-sigma ellipse every ... s along the filter trajectory
OBJECT_SEEN = 1000         # a front proximity reading above this: a physical object is in front of the robot


def load_map(log_path):
    """Map and goal saved next to the log by main.py (..._map.json)."""
    with open(log_path.replace(".csv", "_map.json")) as fp:
        m = json.load(fp)
    world = Map(m["width_mm"], m["height_mm"], [np.asarray(o, dtype=float) for o in m["obstacles"]])
    return world, tuple(m["goal"])


def planned_path(world, start, goal):
    """The path main.py plans at the start of the trial: visibility graph of the grown obstacles, then A*."""
    grown = grow_obstacles(world)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # start or goal closer than the clearance: still planned
        segments, S, G = visibility_graph(world, start, goal, grown=grown)
    path, _, _ = global_path_find(segments, S, G, algo="A*")
    return grown, segments, (None if path is None else np.asarray(path, dtype=float))


def _ellipse(mean, cov, n_sigma=2.0, n=48):
    vals, vecs = np.linalg.eigh(cov)
    a = np.linspace(0, 2 * np.pi, n)
    return (vecs @ (n_sigma * np.sqrt(np.clip(vals, 0, None))[:, None] * np.stack([np.cos(a), np.sin(a)]))).T + mean


def whole_run(log_path=DEFAULT_LOG, robot="baptiste"):
    """Replay a trial of main.py and draw it: map, planned path, camera, odometry alone, filter. Returns the Replay."""
    import matplotlib.pyplot as plt

    log = load_log(log_path)
    world, goal = load_map(log_path)
    r = replay(log, robot=robot)                     # nothing hidden: the filter as it ran in main.py
    ok = ~np.isnan(r.pose[:, 0])
    first, last = np.argmax(ok), len(ok) - 1 - np.argmax(ok[::-1])
    grown, segments, path = planned_path(world, r.pose[first, :2], goal)

    fig = plt.figure(figsize=(15, 7.6))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.05], height_ratios=[1, 1, 0.16], hspace=0.35, wspace=0.18)

    # ---- map: what was planned, and where the robot was before and after filtering
    ax = fig.add_subplot(grid[:, 0])
    ax.add_patch(plt.Rectangle((0, 0), world.width_mm, world.height_mm, fill=False, color="0.4"))
    for g in grown:
        ax.fill(*np.vstack([g, g[:1]]).T, color="orange", alpha=0.12, lw=0)
        ax.plot(*np.vstack([g, g[:1]]).T, color="orange", lw=0.8, alpha=0.7)
    for o in world.obstacles:
        ax.fill(*np.vstack([o, o[:1]]).T, color="0.15")
    for a, b in segments:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="0.86", lw=0.4, zorder=1)
    if path is not None:
        ax.plot(path[:, 0], path[:, 1], "--", color=PATH_C, lw=2, label="path planned at the start (A*)", zorder=3)
    cam = ~np.isnan(r.camera[:, 0])
    ax.plot(r.camera[cam, 0], r.camera[cam, 1], ".", color=CAMERA_C, ms=3, label="camera poses (before filtering)",
            zorder=4)
    # both trails start again from the camera after a restart (kidnapping): no line across the jump
    rows = np.flatnonzero(ok)
    parts = np.split(rows, [k for k, i in enumerate(rows) if r.event[i] == "reset"])
    for k, part in enumerate(parts):
        ax.plot(r.odometry[part, 0], r.odometry[part, 1], ":", color=ODOMETRY_C, lw=2,
                label="odometry alone (wheels, no camera)" if k == 0 else None, zorder=4)
        ax.plot(r.pose[part, 0], r.pose[part, 1], "-", color=FILTER_C, lw=2,
                label="filter (after filtering)" if k == 0 else None, zorder=5)
    t_next = r.time[first]
    for i in np.flatnonzero(ok):
        if r.time[i] >= t_next:
            e = _ellipse(r.pose[i, :2], r.cov[i, :2, :2])
            ax.plot(e[:, 0], e[:, 1], color=FILTER_C, lw=0.8, zorder=5)
            t_next = r.time[i] + ELLIPSE_EVERY_S
    front = np.nanmax(np.c_[[log[f"prox_{k}"] for k in range(5)]].T, axis=1) if "prox_0" in log else None
    seen = ok & (front > OBJECT_SEEN) if front is not None else np.zeros_like(ok)
    if seen.any():
        ax.plot(r.pose[seen, 0], r.pose[seen, 1], "^", color="tab:purple", ms=5, zorder=6,
                label="front sensors see a physical object (local navigation)")
    ax.plot(*r.pose[first, :2], "s", color="tab:blue", ms=9, label="start", zorder=6)
    ax.plot(*goal, "*", color="m", ms=16, label="goal", zorder=6)
    ax.set_xlim(-20, world.width_mm + 20)
    ax.set_ylim(-20, world.height_mm + 20)
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)
    ax.set_title(f"{log['name']}: map (obstacles grown in orange), path, poses; 2σ every "
                 f"{ELLIPSE_EVERY_S:.0f} s", fontsize=9)

    # ---- uncertainty of the filter over time
    t = r.time[ok]
    std = r.std[ok]
    bx = fig.add_subplot(grid[0, 1])
    bx.plot(t, std[:, 0], color=FILTER_C, label="σx")
    bx.plot(t, std[:, 1], color="tab:brown", label="σy")
    bx.set_ylabel("mm")
    bx.set_ylim(bottom=0)
    bx.grid(alpha=0.3)
    tx = bx.twinx()
    tx.plot(t, np.degrees(std[:, 2]), "--", color="0.3", lw=1, label="σθ")
    tx.set_ylabel("deg")
    lines = bx.get_legend_handles_labels()[0] + tx.get_legend_handles_labels()[0]
    bx.legend(lines, ["σx", "σy", "σθ"], fontsize=8, loc="upper right")
    bx.set_title("uncertainty announced by the filter", fontsize=10)
    bx.tick_params(labelbottom=False)

    # ---- distance between the sources: what the filter corrects
    cx = fig.add_subplot(grid[1, 1], sharex=bx)
    gap_odo = np.hypot(*(r.odometry[ok, :2] - r.pose[ok, :2]).T)
    rows = ok & cam
    gap_cam = np.hypot(*(r.camera[rows, :2] - r.pose[rows, :2]).T)
    cx.plot(t, gap_odo, color=ODOMETRY_C, label="odometry alone − filter (drift corrected by the camera)")
    cx.plot(r.time[rows], gap_cam, ".", color=CAMERA_C, ms=3, label="camera − filter (raw pose ~0.1 s older)")
    cx.set_ylabel("mm")
    cx.grid(alpha=0.3)
    cx.legend(fontsize=8, loc="upper left")
    cx.set_title("distance to the filtered position", fontsize=10)
    cx.tick_params(labelbottom=False)

    # ---- what the filter did at each iteration (colours of the live window)
    sx = fig.add_subplot(grid[2, 1], sharex=bx)
    for i in range(first, last):
        sx.axvspan(r.time[i], r.time[i + 1], color=EVENT_COLOURS.get(r.event[i], "white"), lw=0)
    sx.set_yticks([])
    sx.set_xlim(r.time[first], r.time[last])
    sx.set_xlabel("t [s]   (strip: camera pose used green, no camera grey, rejected red, restart violet)")
    plt.show()

    # ---- numbers
    n = int(ok.sum())
    events = {k: r.event[first:last + 1].count(k) for k in ("camera", "no camera", "rejected", "reset")}
    end = r.pose[last]
    print(f"{log['name']}: {r.time[last] - r.time[first]:.0f} s, {n} iterations "
          f"({n / (r.time[last] - r.time[first]):.1f} Hz), {len(world.obstacles)} obstacles on the map.")
    if path is not None:
        print(f"Planned path: {len(path) - 2} waypoints, {np.sum(np.hypot(*np.diff(path, axis=0).T)):.0f} mm.")
    turning = np.sign(log["target_left"]) * np.sign(log["target_right"]) < 0
    print(f"Turning in place: {100 * turning[ok].mean():.0f} % of the iterations; object seen by the front sensors: "
          f"{100 * seen[ok].mean():.0f} %.")
    print(f"Camera pose used at {events['camera']} iterations, none at {events['no camera']}, "
          f"rejected {events['rejected']}, restarts {events['reset']}.")
    print(f"End: filter {np.hypot(end[0] - goal[0], end[1] - goal[1]):.0f} mm from the goal (main.py stops within "
          f"30 mm); odometry alone {gap_odo[-1]:.0f} mm away from the filter, the drift the camera corrected.")
    return r
