"""Figure of the report, section 5 (odometry): the open-loop squares replayed through the filter with the
camera hidden, with the constants currently in the code.

    python notebooks/make_odometry_figures.py          # -> docs/figures/odometry_squares.png

Data: data/ekf_tests/robot_baptiste/runs_20261114_2231.json, saved by notebooks/ekf_robot_test.ipynb
(measured wheel speeds of every run, and the end pose of the robot's front measured with a ruler).
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from src.filtering import Calibration, PoseEKF  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RUNS = os.path.join(ROOT, "data", "ekf_tests", "robot_baptiste", "runs_20261114_2231.json")
OUT = os.path.join(ROOT, "docs", "figures", "odometry_squares.png")


def run_ekf(data, calib, initial_std):
    """Replay the measured speeds through the filter, camera hidden. The clock starts at the first sample:
    it arrives 0.3-2 s after the first command, and that wait must not be integrated."""
    data = np.asarray(data, dtype=float)
    ekf = PoseEKF(calib, (0.0, 0.0, 0.0), initial_std=initial_std)
    poses, covs, t_prev = [ekf.pose], [ekf.P.copy()], data[0, 0]
    for t, vl, vr in data:
        ekf.predict(vl, vr, t - t_prev)
        t_prev = t
        poses.append(ekf.pose)
        covs.append(ekf.P.copy())
    return np.array(poses), np.array(covs)


def true_end(run, front_mm):
    """End pose of the wheel axis from the ruler measurement of the front (x, y [mm], theta [rad])."""
    m = run["measured"]
    th = np.radians(m["angle"])
    return np.array([front_mm + m["dx"] - front_mm * np.cos(th), m["dy"] - front_mm * np.sin(th), th])


def draw_ellipse(ax, center, cov, n_sigma=2.0, **kw):
    vals, vecs = np.linalg.eigh(cov)                      # ascending: vecs[:, 1] is the long axis
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse(center, 2 * n_sigma * np.sqrt(vals[1]), 2 * n_sigma * np.sqrt(vals[0]),
                         angle=angle, fill=False, **kw))


def main():
    with open(RUNS) as fp:
        saved = json.load(fp)
    c = saved["calibration"]
    calib = Calibration(speed_factor=c["speed_factor"], wheelbase_mm=c["wheelbase_mm"], deadband=c["deadband"])
    squares = [r for r in saved["runs"] if r["test"] == "square"]

    fig, axes = plt.subplots(1, len(squares), figsize=(5 * len(squares), 5.2))
    for i, (ax, run) in enumerate(zip(axes, squares), 1):
        poses, covs = run_ekf(run["data"], calib, saved["initial_std"])
        for j in range(0, len(poses), 20):                # about one ellipse per second
            draw_ellipse(ax, poses[j, :2], covs[j, :2, :2], color="tab:blue", alpha=0.35, lw=0.8)
        ax.plot(poses[:, 0], poses[:, 1], color="tab:blue", lw=2, label="odometry (filter, camera hidden)")
        draw_ellipse(ax, poses[-1, :2], covs[-1, :2, :2], color="tab:red", lw=1.5, label="2σ at the end")
        draw_ellipse(ax, poses[-1, :2], covs[-1, :2, :2], n_sigma=3, color="tab:red", lw=1, ls="--",
                     label="3σ at the end")
        end = true_end(run, saved["front_mm"])
        ax.plot(*end[:2], "kx", ms=11, mew=2.5, label="real end (ruler)")
        ax.plot(0, 0, "o", color="tab:green", label="start")
        err = poses[-1] - end
        d = np.sqrt(err[:2] @ np.linalg.solve(covs[-1][:2, :2], err[:2]))
        dth = np.degrees((err[2] + np.pi) % (2 * np.pi) - np.pi)
        ax.set_title(f"square {i}: end error {np.hypot(*err[:2]):.0f} mm ({d:.1f}σ), {dth:+.0f}°", fontsize=10)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("300 mm squares in open loop: the odometry alone, with the uncertainty announced by the filter")
    plt.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    plt.savefig(OUT, dpi=110)
    print("saved", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
