"""Tune the filter by replaying the logs of notebooks/tracker_live.py (no robot needed).

    python notebooks/tune_filter.py                               # grid search on all the logs
    python notebooks/tune_filter.py --hide-every 15 --hide-for 6  # (default) extra hidden windows
    python notebooks/tune_filter.py --plot fig.png --k-turn 3 --min-std 2 1   # one setting, error plot

A log contains everything the filter used during the run: the measured wheel speeds and their times, and
the camera poses with their capture times. They are fed again to PoseTracker with other constants.

The camera is hidden from the filter where it was hidden during the run (key h) and, to get more test
data, in extra windows of --hide-for seconds every --hide-every seconds. In these windows the camera still
gives the true pose: the filter error is compared with the standard deviation the filter announces.
Errors and poses are compared at the time each image was taken (t_capture - camera delay).

A good setting is "honest": 95-99 % of the errors within 3 sigma on x, y and theta (for a Gaussian error:
99.7 %), with sigmas as small as possible. Too small constants: errors far outside the announced
uncertainty (over-confident filter, which then refuses the camera or resets); too large: huge ellipses.
"""

import argparse
import csv
import glob
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.filtering import PoseTracker, load_calibration  # noqa: E402
from src.filtering import ekf as ekf_module  # noqa: E402
from src.filtering import tracker as tracker_module  # noqa: E402
from src.filtering.odometry import wrap_angle  # noqa: E402

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "tracker_logs")


def load_log(path):
    with open(path) as fp:
        rows = list(csv.DictReader(fp))
    d = {k: np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in rows])
         for k in rows[0] if k != "event"} if rows else {}
    d["name"] = os.path.basename(path)
    return d


def hidden_mask(d, hide_every, hide_for, start=5.0):
    """Rows where the camera is hidden from the filter: hidden during the run, plus extra windows."""
    t = d["t"] - d["t"][0]
    mask = d["camera_hidden"] == 1
    if hide_every > 0:
        mask |= (t > start) & (((t - start) % hide_every) < hide_for)
    return mask


def replay(d, mask, calib, camera_std, extra_delay, min_std, k):
    """Run PoseTracker on the log. Returns the estimated poses and standard deviations per row (nan before
    the start) and the events."""
    tracker = PoseTracker(calib, camera_std=camera_std, camera_extra_delay=extra_delay, min_std=min_std, **k)
    n = len(d["t"])
    est, std, events = np.full((n, 3), np.nan), np.full((n, 3), np.nan), []
    for i in range(n):
        cam = None
        if not mask[i] and not np.isnan(d["cam_x"][i]):
            cam = (d["cam_x"][i], d["cam_y"][i], d["cam_theta"][i])
        t_cam = None if np.isnan(d["cam_t_capture"][i]) else d["cam_t_capture"][i]
        pose = tracker.update(d["speed_left"][i], d["speed_right"][i], cam, t=d["t"][i], t_camera=t_cam)
        events.append(tracker.last_event)
        if pose is not None:
            est[i], std[i] = pose, tracker.std
    return est, std, events


def errors_while_hidden(d, mask, est, std, extra_delay):
    """Filter error and sigma at the capture time of every camera image the filter did not get.
    Returns rows (time since the start of the window, ex, ey, etheta, sx, sy, stheta)."""
    T = d["t"]
    ok = ~np.isnan(est[:, 0])
    if ok.sum() < 2:
        return np.empty((0, 7))
    th = np.unwrap(est[ok, 2])
    starts = np.flatnonzero(np.diff(np.r_[0, mask.astype(int)]) == 1)
    out = []
    for i in np.flatnonzero(mask & ~np.isnan(d["cam_x"])):
        tc = d["cam_t_capture"][i] - extra_delay
        w = starts[starts <= i]
        if len(w) == 0 or tc < T[w[-1]] or tc < T[ok][0]:
            continue
        f = [np.interp(tc, T[ok], v) for v in (est[ok, 0], est[ok, 1], th)]
        s = [np.interp(tc, T[ok], std[ok, j]) for j in range(3)]
        e = (f[0] - d["cam_x"][i], f[1] - d["cam_y"][i], wrap_angle(f[2] - d["cam_theta"][i]))
        out.append((tc - T[w[-1]], *e, *s))
    return np.array(out).reshape(-1, 7)


def score(all_errors):
    e = np.vstack(all_errors)
    if len(e) == 0:
        return None
    z = np.abs(e[:, 1:4]) / e[:, 4:7]
    return {"n": len(e), "in3": 100 * (z < 3).mean(axis=0), "in2": 100 * (z < 2).mean(axis=0),
            "nees": (z ** 2).mean(axis=0), "sigma": e[:, 4:7].mean(axis=0),
            "err": np.sqrt((e[:, 1:4] ** 2).mean(axis=0))}


def frozen_speeds_s(d):
    """Longest time [s] during which the measured wheel speeds stay exactly the same and not zero. While the
    robot drives they change at every sample (noise of a few units); a long frozen stretch means that the
    Thymio stopped sending its variables (seen once, 643 s on 2026-11-24): the log does not test the filter."""
    same = (np.diff(d["speed_left"]) == 0) & (np.diff(d["speed_right"]) == 0) & \
           ((d["speed_left"][1:] != 0) | (d["speed_right"][1:] != 0))
    longest, start = 0.0, None
    for i, s in enumerate(same):
        if s and start is None:
            start = i
        if not s:
            start = None
        if start is not None:
            longest = max(longest, d["t"][i + 1] - d["t"][start])
    return longest


def evaluate(logs, masks, calib, args, k_mult, min_std, wheelbase):
    c = calib if wheelbase is None else calib.__class__(**{**calib.__dict__, "wheelbase_mm": wheelbase})
    k = {"k_distance": ekf_module.K_DISTANCE * k_mult[0], "k_turn": ekf_module.K_TURN * k_mult[1],
         "k_drift": ekf_module.K_DRIFT * k_mult[2]}
    camera_std = (None if args.camera_by_place       # as main.py: tracker.camera_std_at(y)
                  else (args.camera_std[0], args.camera_std[0], np.radians(args.camera_std[1])))
    errs, n_events = [], {"rejected": 0, "reset": 0}
    for d, m in zip(logs, masks):
        est, std, events = replay(d, m, c, camera_std, args.camera_delay, min_std, k)
        errs.append(errors_while_hidden(d, m, est, std, args.camera_delay))
        for ev in n_events:
            n_events[ev] += events.count(ev)
    return score(errs), n_events, errs


def fmt_min_std(m):
    return "none" if m is None else f"{m[0]:.0f} mm {np.degrees(m[2]):.1f} deg"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", help="tracker logs or patterns (default: all of data/tracker_logs)")
    ap.add_argument("--robot", default="baptiste")
    ap.add_argument("--hide-every", type=float, default=15.0, help="s between extra hidden windows (0: none)")
    ap.add_argument("--hide-for", type=float, default=6.0, help="s, length of the extra hidden windows")
    ap.add_argument("--camera-std", nargs=2, type=float, default=(5.0, 3.0), metavar=("MM", "DEG"))
    ap.add_argument("--camera-by-place", action="store_true",
                    help="accuracy of the camera measured on the final arena, depending on y (as main.py) "
                         "instead of --camera-std")
    ap.add_argument("--max-frozen", type=float, default=10.0,
                    help="s; logs whose wheel speeds stay frozen longer than this are skipped")
    ap.add_argument("--camera-delay", type=float, default=tracker_module.CAMERA_EXTRA_DELAY)
    ap.add_argument("--wheelbase", type=float, nargs="*", default=[None],
                    help="effective wheelbases to try, mm (default: the calibration)")
    ap.add_argument("--k-turn", type=float, help="one setting only: multiplier of K_TURN")
    ap.add_argument("--k-distance", type=float, default=1.0, help="one setting only: multiplier of K_DISTANCE")
    ap.add_argument("--min-std", nargs=2, type=float, metavar=("MM", "DEG"), help="one setting only: floor")
    ap.add_argument("--plot", help="one setting only: save the error plot to this file")
    args = ap.parse_args()

    # patterns are expanded here too: PowerShell and cmd pass "fsm_*.csv" as it is
    paths = (sorted(p for a in args.logs for p in (glob.glob(a) or [a])) if args.logs
             else sorted(glob.glob(os.path.join(LOG_DIR, "*.csv"))))
    logs = [d for d in map(load_log, paths) if len(d.get("t", [])) > 100]
    frozen = [frozen_speeds_s(d) for d in logs]
    for d, s in zip(logs, frozen):
        if s > args.max_frozen:
            print(f"skipped {d['name']}: wheel speeds frozen for {s:.0f} s (Thymio not answering)")
    logs = [d for d, s in zip(logs, frozen) if s <= args.max_frozen]
    masks = [hidden_mask(d, args.hide_every, args.hide_for) for d in logs]
    calib = load_calibration(robot=args.robot)
    hidden_s = sum(float(np.sum(np.diff(d["t"])[m[1:]])) for d, m in zip(logs, masks))
    print(f"{len(logs)} logs, camera hidden from the filter {hidden_s:.0f} s in total "
          f"(run + extra windows of {args.hide_for:.0f} s every {args.hide_every:.0f} s)")
    print("K_DIST xN, K_TURN xN = multipliers of the constants now in src/filtering/ekf.py; the floor now in "
          f"tracker.py is {tracker_module.MIN_STD[0]:.0f} mm, {np.degrees(tracker_module.MIN_STD[2]):.1f} deg\n")

    if args.k_turn is not None:      # one setting
        m = None if args.min_std is None else (args.min_std[0], args.min_std[0], np.radians(args.min_std[1]))
        s, ev, errs = evaluate(logs, masks, calib, args, (args.k_distance, args.k_turn, 1.0), m, args.wheelbase[0])
        print_header()
        print_row(f"K_DIST x{args.k_distance:g}, K_TURN x{args.k_turn:g}, floor {fmt_min_std(m)}", s, ev)
        if args.plot:
            plot(errs, logs, args.plot)
        return

    grid = list(itertools.product(args.wheelbase, [(1, 1, 1), (1, 2, 1), (1, 3, 1), (2, 3, 1), (1, 5, 1),
                                                   (2, 5, 1), (1, 8, 1)],
                                  [None, (2.0, 2.0, np.radians(1.0)), (3.0, 3.0, np.radians(1.5)),
                                   (5.0, 5.0, np.radians(2.0))]))
    results = []
    print_header()
    for wb, km, mn in grid:
        s, ev, _ = evaluate(logs, masks, calib, args, km, mn, wb)
        label = (f"{'' if wb is None else f'L {wb:.0f} mm, '}K_DIST x{km[0]}, K_TURN x{km[1]}, "
                 f"floor {fmt_min_std(mn)}")
        print_row(label, s, ev)
        results.append((label, s))
    honest = [(lab, s) for lab, s in results if s["in3"].min() >= 95]
    print()
    if honest:
        lab, s = min(honest, key=lambda r: r[1]["sigma"][0] + r[1]["sigma"][1])
        print(f"Smallest uncertainty among the honest settings (>= 95 % within 3 sigma on x, y, theta):\n  {lab}")
    else:
        lab, s = max(results, key=lambda r: r[1]["in3"].min())
        print(f"No setting reaches 95 % within 3 sigma on x, y and theta. Closest:\n  {lab}")


def print_header():
    print(f"{'setting':52s} | {'within 3 sigma x/y/th':>21s} | {'mean sigma x/y/th':>18s} | "
          f"{'rms err x/y/th':>16s} | rej/reset")


def print_row(label, s, ev):
    if s is None:                    # the camera was never hidden: only the rejections and resets
        print(f"{label:52s} | {'camera never hidden':>21s} | {'':>18s} | {'':>16s} | {ev['rejected']}/{ev['reset']}")
        return
    print(f"{label:52s} | {s['in3'][0]:5.0f} {s['in3'][1]:5.0f} {s['in3'][2]:5.0f} %   | "
          f"{s['sigma'][0]:4.1f} {s['sigma'][1]:4.1f} {np.degrees(s['sigma'][2]):4.1f} d | "
          f"{s['err'][0]:4.1f} {s['err'][1]:4.1f} {np.degrees(s['err'][2]):4.1f} d | {ev['rejected']}/{ev['reset']}")


def plot(errs, logs, path):
    """Normalised errors (error / announced sigma) of every hidden window: a consistent filter keeps them
    between -3 and 3 (for a Gaussian error, 95 % between -2 and 2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    names = [("x error / sigma x", 1), ("y error / sigma y", 2), ("theta error / sigma theta", 3)]
    for ax, (name, j) in zip(axes, names):
        ax.axhspan(-2, 2, color="tab:green", alpha=0.08)
        for level in (-3, 3):
            ax.axhline(level, color="tab:red", lw=1, ls="--")
        for e in errs:
            if len(e):
                starts = np.flatnonzero(np.diff(e[:, 0]) < 0) + 1        # one line per hidden window
                for seg in np.split(np.arange(len(e)), starts):
                    ax.plot(e[seg, 0], e[seg, j] / e[seg, j + 3], lw=1, alpha=0.8)
        ax.set_ylabel(name)
        ax.set_ylim(-6, 6)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("time since the camera was hidden [s]")
    fig.suptitle(f"Camera hidden: filter error divided by its own sigma, {len(logs)} logs "
                 f"(red: 3 sigma, green: 2 sigma)")
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    print("plot saved to", os.path.abspath(path))


if __name__ == "__main__":
    main()
