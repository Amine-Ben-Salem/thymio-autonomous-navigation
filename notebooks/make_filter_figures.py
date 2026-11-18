"""Figures of the report, section 5 (filtering), from the logs of notebooks/tracker_live.py.

    python notebooks/make_filter_figures.py          # -> docs/figures/filter_*.png

The logs are replayed with PoseTracker (notebooks/tune_filter.py), so the figures show the filter with the
constants currently in the code.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

import tune_filter as tf  # noqa: E402
from src.filtering import ekf as ekf_module  # noqa: E402
from src.filtering import load_calibration  # noqa: E402
from src.filtering import tracker as tracker_module  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "figures")
OCCLUSION_LOG = os.path.join(tf.LOG_DIR, "run_20261118_154007.csv")   # camera hidden by hand for 7.9 s
CAMERA_STD = (5.0, 5.0, np.radians(3.0))


def figure_occlusion(calib):
    d = tf.load_log(OCCLUSION_LOG)
    mask = tf.hidden_mask(d, 0, 0)          # nothing extra: the camera was really hidden (by hand)
    est, std, _ = tf.replay(d, mask, calib, CAMERA_STD, tracker_module.CAMERA_EXTRA_DELAY,
                            tracker_module.MIN_STD, {})
    t = d["t"] - d["t"][0]
    cam = ~np.isnan(d["cam_x"])
    ic = np.flatnonzero(cam)
    k = np.argmax(np.diff(t[ic]))
    i0, i1 = ic[k], ic[k + 1]                          # last image before, first image after
    w = (t > t[i0] - 6) & (t < t[i1] + 4)
    pred = est[i1 - 1]
    err = np.hypot(pred[0] - d["cam_x"][i1], pred[1] - d["cam_y"][i1])
    derr = np.degrees(tf.wrap_angle(pred[2] - d["cam_theta"][i1]))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
    ax.plot(d["cam_x"][w & cam], d["cam_y"][w & cam], ".", color="tab:green", ms=4, label="camera")
    ax.plot(est[w, 0], est[w, 1], "-", color="tab:orange", lw=1.5, label="filter")
    occ = np.arange(i0, i1)
    for j in list(occ[::12]) + [i1 - 1]:
        ax.add_patch(Ellipse(est[j, :2], 4 * std[j, 0], 4 * std[j, 1], fill=False, color="tab:orange", alpha=0.6))
    ax.plot(est[occ, 0], est[occ, 1], "-", color="tab:red", lw=2.5, label="filter, camera hidden (odometry only)")
    ax.plot(d["cam_x"][i1], d["cam_y"][i1], "kx", ms=10, mew=2, label="first camera pose after")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"Camera hidden {t[i1] - t[i0]:.1f} s: {err:.0f} mm, {derr:+.1f} deg off when it is back\n"
                 "(ellipses: 2 sigma, every ~0.7 s)", fontsize=10)
    bx.axvspan(t[i0], t[i1], color="0.85", label="camera hidden")
    bx.plot(t[w], std[w, 0], label="sigma x [mm]")
    bx.plot(t[w], std[w, 1], label="sigma y [mm]")
    bx.plot(t[w], np.degrees(std[w, 2]), "k--", label="sigma theta [deg]")
    bx.set_xlabel("t [s]")
    bx.grid(alpha=0.3)
    bx.legend(fontsize=8, loc="upper left")
    bx.set_title("Uncertainty announced by the filter", fontsize=10)
    plt.tight_layout()
    path = os.path.join(OUT, "filter_occlusion.png")
    plt.savefig(path, dpi=110)
    plt.close(fig)
    print(f"{path}: hidden {t[i1] - t[i0]:.1f} s, error {err:.1f} mm {derr:+.1f} deg, "
          f"sigma {std[i1 - 1, 0]:.1f} {std[i1 - 1, 1]:.1f} mm {np.degrees(std[i1 - 1, 2]):.1f} deg")


def figure_consistency(calib):
    """Normalised errors with the first constants (left) and the tuned ones (right)."""
    class Args:
        camera_std = (CAMERA_STD[0], np.degrees(CAMERA_STD[2]))
        camera_delay = tracker_module.CAMERA_EXTRA_DELAY

    logs = [d for d in map(tf.load_log, sorted(tf.glob.glob(os.path.join(tf.LOG_DIR, "run_*.csv"))))
            if len(d.get("t", [])) > 100]
    masks = [tf.hidden_mask(d, 15.0, 6.0) for d in logs]
    # first constants: K_DISTANCE / 2, K_TURN / 3 of the current ones, no floor
    settings = [("first constants, no floor", (0.5, 1 / 3, 1.0), None),
                ("tuned: K_DISTANCE x2, K_TURN x3, floor 3 mm / 1.5 deg", (1.0, 1.0, 1.0), tracker_module.MIN_STD)]
    fig, axes = plt.subplots(3, 2, figsize=(13, 7.5), sharex=True, sharey=True)
    for col, (title, km, floor) in enumerate(settings):
        s, ev, errs = tf.evaluate(logs, masks, calib, Args, km, floor, None)
        for row, (name, j) in enumerate([("x error / sigma x", 1), ("y error / sigma y", 2),
                                         ("theta error / sigma theta", 3)]):
            ax = axes[row, col]
            ax.axhspan(-2, 2, color="tab:green", alpha=0.08)
            for level in (-3, 3):
                ax.axhline(level, color="tab:red", lw=1, ls="--")
            for e in errs:
                if len(e):
                    starts = np.flatnonzero(np.diff(e[:, 0]) < 0) + 1
                    for seg in np.split(np.arange(len(e)), starts):
                        ax.plot(e[seg, 0], e[seg, j] / e[seg, j + 3], lw=1, alpha=0.8)
            ax.set_ylim(-6, 6)
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel(name)
        axes[0, col].set_title(f"{title}\nwithin 3 sigma: x {s['in3'][0]:.0f} %, y {s['in3'][1]:.0f} %, "
                               f"theta {s['in3'][2]:.0f} %  |  rejected {ev['rejected']}, resets {ev['reset']}",
                               fontsize=10)
        print(f"{title}: within 3 sigma {np.round(s['in3'])}, sigma {np.round(s['sigma'][:2], 1)} mm "
              f"{np.degrees(s['sigma'][2]):.1f} deg, rejected {ev['rejected']}, resets {ev['reset']}, n {s['n']}")
    for col in range(2):
        axes[-1, col].set_xlabel("time since the camera was hidden [s]")
    hidden = sum(float(np.sum(np.diff(d["t"])[m[1:]])) for d, m in zip(logs, masks))
    fig.suptitle(f"Filter error divided by its own sigma while the camera is hidden ({len(logs)} runs, "
                 f"{hidden:.0f} s hidden; red: 3 sigma, green: 2 sigma)")
    plt.tight_layout()
    path = os.path.join(OUT, "filter_consistency.png")
    plt.savefig(path, dpi=110)
    plt.close(fig)
    print(path)


def main():
    os.makedirs(OUT, exist_ok=True)
    calib = load_calibration(robot="baptiste")
    figure_occlusion(calib)
    figure_consistency(calib)


if __name__ == "__main__":
    main()
