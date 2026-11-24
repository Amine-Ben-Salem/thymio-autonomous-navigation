"""Figure of the report, section 7 (whole project): a physical obstacle closes the passage of the path.

    python notebooks/make_fsm_figures.py          # -> docs/figures/fsm_closed_passage.png

Full closed loop in the local-navigation simulator (RobotFSM: global plan, motion control, local navigation,
virtual sensors), run twice: without and with the obstacles seen while avoiding added to the map. The proximity
sensors only see the physical box. Same scenario as notebooks/test_fsm_detected_obstacles.py (1000 x 700 mm
arena).
"""

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.fsm import RobotFSM, State  # noqa: E402
from src.local_navigation.simulation import World, box, move  # noqa: E402
from src.vision import Map, config, grow_obstacles  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "figures", "fsm_closed_passage.png")

W, H = 1000.0, 700.0
BLACK = [box(500, 350, 200, 200)]                  # map obstacle (black paper): a passage below and one above
BOX = [box(500, 0, 140, 260)]                      # physical box from the edge up to y = 130: closes the one below
START, GOAL = (100.0, 200.0, 0.0), (900.0, 200.0)


def run(remember, t_max=150.0, dt=0.1):
    fsm = RobotFSM(Map(W, H, BLACK), GOAL, remember_obstacles=remember)
    phys = World(BOX)
    pose, t, poses, replans, first_path = START, 0.0, [START], 0, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while t < t_max:
            cmd = fsm.step(pose, list(phys.prox(pose)), dt)
            if first_path is None and fsm.global_nav is not None:
                first_path = np.array(fsm.global_nav.path)
            replans += "Local navigation finished" in cmd.reason
            if cmd.state in (State.GOAL, State.ERROR):
                break
            pose = move(pose, cmd.left, cmd.right, dt)
            poses.append(pose)
            t += dt
    return dict(poses=np.array(poses), t=t, state=cmd.state, replans=replans, fsm=fsm, first_path=first_path)


def draw(ax, r, title):
    ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False, ec="0.3", lw=1.5))
    for g in grow_obstacles(Map(W, H, BLACK)):
        ax.fill(*g.T, fc="none", ec="orange", ls="--", lw=1)
    for p in BLACK:
        ax.fill(*p.T, fc="k")
    for p in BOX:
        ax.fill(*p.T, fc="0.75", ec="0.4", hatch="//")
    for p in r["fsm"].detected_obstacles:
        ax.fill(*p.T, fc="none", ec="purple", lw=2)
    ax.plot(*r["first_path"].T, ":", c="tab:blue", lw=1.5, label="first path")
    ax.plot(r["poses"][:, 0], r["poses"][:, 1], c="tab:red" if r["state"] != State.GOAL else "tab:green", lw=1.5,
            label="robot")
    ax.plot(*START[:2], "o", c="tab:blue")
    ax.plot(*GOAL, "*", c="tab:green", ms=14)
    end = "goal reached" if r["state"] == State.GOAL else "goal not reached"
    ax.set_title(f"{title}\n{end} after {r['t']:.0f} s, {r['replans']} avoidances", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(-30, W + 30)
    ax.set_ylim(-30, H + 30)
    ax.set_xlabel("x [mm]")


def main():
    config.use_arena(W, H)
    before, after = run(False), run(True)
    config.use_default()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    draw(axes[0], before, "Replanning on the map of the start")
    draw(axes[1], after, "Obstacle seen added to the map (purple)")
    axes[0].set_ylabel("y [mm]")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=130)
    for name, r in (("without", before), ("with", after)):
        print(f"{name:7s}: {r['state'].name} after {r['t']:.1f} s, {r['replans']} avoidances, "
              f"lowest y {r['poses'][:, 1].min():.0f} mm")
    print("saved", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
