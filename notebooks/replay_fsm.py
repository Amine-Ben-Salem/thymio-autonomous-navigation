"""Replay a run of main.py through the FSM, offline: which obstacles it detects while avoiding, with which
settings. Uses the log data/tracker_logs/fsm_<date>_<time>.csv (filtered pose, its uncertainty, proximity and
ground sensors, dt of the FSM) and the map and goal saved next to it (fsm_<date>_<time>_map.json).

    python notebooks/replay_fsm.py                                  # last run with a map, figure on screen
    python notebooks/replay_fsm.py data/tracker_logs/fsm_X.csv --save fig.png
    python notebooks/replay_fsm.py --min-reading 2000 --max-std 8   # other settings for the detected points

The FSM gets the same inputs as on the robot, so it takes the same decisions until a setting changes them
(the robot itself is not simulated: the replayed run follows the real trajectory).
"""

import argparse
import csv
import glob
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.fsm import RobotFSM
from src.vision import load_map
from main import SENSOR_FIELDS
from src.fsm import fsm as fsm_module  # noqa: E402
from src.vision import config  # noqa: E402

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "tracker_logs")


def _num(v):
    return None if v in ("", "None", None) else float(v)


def load_run(log_path, map_path=None):
    """(rows, world_map, goal). rows: list of dicts with pose, pose_std, proximity, ground, dt, event."""
    map_path = map_path or log_path.replace(".csv", "_map.json")
    if not os.path.exists(map_path):
        raise SystemExit(f"No map for {os.path.basename(log_path)} ({os.path.basename(map_path)}): only the runs "
                         "of main.py logged since the sensors were added (23 Nov) can be replayed")
    world_map, goal = load_map(map_path)
    with open(log_path) as fp:
        reader = csv.DictReader(fp)
        missing = [f for f in SENSOR_FIELDS if f not in reader.fieldnames]
        if missing:
            raise ValueError(f"{os.path.basename(log_path)} has no {missing[0]} column: it was logged before the "
                             "sensors were added to the log (main.py, 23 Nov)")
        rows = []
        for r in reader:
            pose = tuple(_num(r[k]) for k in ("est_x", "est_y", "est_theta"))
            std = tuple(_num(r[k]) for k in ("std_x", "std_y", "std_theta"))
            ground = [_num(r["ground_0"]), _num(r["ground_1"])]
            rows.append(dict(pose=None if pose[0] is None else pose, pose_std=None if std[0] is None else std,
                             proximity=[_num(r[f"prox_{i}"]) for i in range(7)],
                             ground=None if ground[0] is None else ground,
                             dt=_num(r["fsm_dt"]), event=r["event"]))
    return rows, world_map, goal


def replay(rows, world_map, goal, **fsm_kwargs):
    """Run the FSM on the logged inputs. Returns (fsm, commands)."""
    config.use_arena(world_map.width_mm, world_map.height_mm)
    fsm = RobotFSM(world_map, goal, **fsm_kwargs)
    cmds = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for r in rows:
            cmds.append(fsm.step(r["pose"], r["proximity"], r["dt"], r["event"], r["ground"],
                                 pose_std=r["pose_std"]))
    return fsm, cmds


def plot(fsm, rows, path=None, title=""):
    import matplotlib
    if path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = fsm.base_map
    fig, ax = plt.subplots(figsize=(7, 7 * m.height_mm / m.width_mm + 0.5))
    ax.add_patch(plt.Rectangle((0, 0), m.width_mm, m.height_mm, fill=False, ec="0.3", lw=1.5))
    for p in m.obstacles:
        ax.fill(*np.asarray(p).T, fc="k")
    poses = np.array([r["pose"][:2] for r in rows if r["pose"] is not None])
    if len(poses):
        ax.plot(*poses.T, c="tab:orange", lw=1, label="filtered pose")
    if len(fsm.detected_points):
        ax.plot(*fsm.detected_points.T, ".", c="purple", ms=2, label="points kept")
    for p in fsm.detected_obstacles:
        ax.fill(*np.asarray(p).T, fc="none", ec="purple", lw=2)
    ax.plot(*fsm.goal, "*", c="tab:green", ms=14)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", help="fsm_*.csv (default: the last one with a _map.json)")
    ap.add_argument("--min-reading", type=float, default=fsm_module.POINT_MIN_READING)
    ap.add_argument("--max-std", type=float, default=fsm_module.POINT_MAX_STD_MM, help="mm")
    ap.add_argument("--max-turn-rate", type=float, default=fsm_module.POINT_MAX_TURN_RATE, help="rad/s")
    ap.add_argument("--save", help="save the figure here instead of showing it")
    args = ap.parse_args()
    log = args.log
    if log is None:
        runs = [p for p in sorted(glob.glob(os.path.join(LOG_DIR, "fsm_*.csv")))
                if os.path.exists(p.replace(".csv", "_map.json"))]
        if not runs:
            sys.exit("No run of main.py with a saved map yet (logged since 23 Nov) in data/tracker_logs/")
        log = runs[-1]
    rows, world_map, goal = load_run(log)
    fsm, cmds = replay(rows, world_map, goal, point_min_reading=args.min_reading,
                       point_max_std=args.max_std, point_max_turn_rate=args.max_turn_rate)
    n_avoid = sum("Local navigation finished" in c.reason for c in cmds)
    print(f"{os.path.basename(log)}: {len(rows)} steps, {n_avoid} avoidances, "
          f"{len(fsm.detected_points)} points kept, {len(fsm.detected_obstacles)} obstacle(s) detected, "
          f"final state {cmds[-1].state.name if cmds else '-'}")
    for i, p in enumerate(fsm.detected_obstacles):
        p = np.asarray(p)
        print(f"  obstacle {i}: centre ({p[:, 0].mean():.0f}, {p[:, 1].mean():.0f}) mm, "
              f"size {np.ptp(p[:, 0]):.0f} x {np.ptp(p[:, 1]):.0f} mm")
    title = (f"{os.path.basename(log)}  |  min reading {args.min_reading:.0f}, max std {args.max_std:.0f} mm, "
             f"max turn {args.max_turn_rate:.1f} rad/s")
    plot(fsm, rows, args.save, title)


if __name__ == "__main__":
    main()
