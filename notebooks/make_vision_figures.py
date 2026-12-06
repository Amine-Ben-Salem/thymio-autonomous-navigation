"""Figures and numbers of the report, section 2 (vision), from synthetic images and the tracker logs.

    python notebooks/make_vision_figures.py          # -> docs/figures/vision_*.png and .jpg, numbers printed

The synthetic images (src/vision/synthetic.py) come from a pinhole camera 1.3 m above the 6-A3 arena,
with the robot marker really 60 mm above the paper, so the ground truth is exact. They do not contain lens
distortion, so the errors measured on them are those of the method alone, not of the real camera.
"""

import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.global_navigation import global_path_find  # noqa: E402
from src.vision import config, synthetic  # noqa: E402
from src.vision.draw import draw  # noqa: E402
from src.vision.geometry import marker_pose, wrap_angle  # noqa: E402
from src.vision.graph import grow_obstacles, visibility_graph  # noqa: E402
from src.vision.markers import detect  # noqa: E402
from src.vision import StaticSource, Vision  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "figures")
LOG_DIR = os.path.join(ROOT, "data", "tracker_logs")

# The same obstacles as notebooks/test_vision.py (mm, map frame).
OBSTACLES = [np.array([[200, 200], [380, 200], [400, 380], [220, 360]], float),
             np.array([[500, 450], [650, 410], [690, 590], [540, 620]], float),
             np.array([[600, 120], [700, 90], [730, 270]], float)]
LIGHT = dict(light_gradient=0.3, shadow=(1050, 300, 180))   # light falling off to the right + a shadow
START, GOAL = (100.0, 100.0), (780.0, 740.0)


def vision_on(img):
    v = Vision(StaticSource(img))
    v.setup(timeout=0.5)
    return v


def topview_extent():
    return [0, config.ARENA_W_MM, 0, config.ARENA_H_MM]


def figure_map_pipeline():
    img = synthetic.render(obstacles=OBSTACLES, **LIGHT)
    m = vision_on(img).build_map()
    d = m.debug
    ext = topview_extent()
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
    ax[0, 0].imshow(img[:, :, ::-1])
    ax[0, 0].set_title("1. Camera image (1920 x 1080)")
    ax[0, 1].imshow(d["gray"], cmap="gray", vmin=0, vmax=255, extent=ext)
    ax[0, 1].set_title("2. Top view, grayscale (1 px = 1 mm)")
    ax[0, 2].imshow(d["background"], cmap="gray", vmin=0, vmax=255, extent=ext)
    ax[0, 2].set_title("3. Paper brightness L (max filter + blur)")
    ax[1, 0].imshow(d["normalised"], cmap="gray", vmin=0, vmax=255, extent=ext)
    ax[1, 0].set_title("4. Normalised I / L")
    ax[1, 1].imshow(d["binary"], cmap="gray", extent=ext)
    ax[1, 1].set_title("5. Threshold %.0f %% + closing, markers erased" % (100 * d["threshold"] / 255))
    ax[1, 2].imshow(d["gray"], cmap="gray", vmin=0, vmax=255, extent=ext)
    for poly in m.obstacles:
        p = np.vstack([poly, poly[:1]])
        ax[1, 2].plot(p[:, 0], p[:, 1], "r-", lw=2)
    for true in OBSTACLES:
        p = np.vstack([true, true[:1]])
        ax[1, 2].plot(p[:, 0], p[:, 1], "c--", lw=1)
    ax[1, 2].set_title("6. Convex hulls (red), true outlines (cyan)")
    for a in ax.flat:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "vision_map_pipeline.png"), dpi=85)
    plt.close(fig)
    err = max(min(np.min(np.linalg.norm(found - t, axis=1)) for t in true)
              for true, found in ((t, min(m.obstacles, key=lambda o: np.linalg.norm(o.mean(0) - t.mean(0))))
                                  for t in OBSTACLES))
    print(f"map pipeline: {len(m.obstacles)} obstacles found, Otsu {d['otsu_threshold']:.0f}/255, "
          f"threshold used {d['threshold']:.0f}/255, worst vertex error {err:.1f} mm")


def figure_lighting():
    """The same top view thresholded two ways: global Otsu on the grey levels, and ours (I / L, then Otsu)."""
    img = synthetic.render(obstacles=OBSTACLES, **LIGHT)
    m = vision_on(img).build_map()
    gray = m.debug["gray"].astype(np.uint8)
    t_raw, raw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ext = topview_extent()
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    ax[0].imshow(gray, cmap="gray", vmin=0, vmax=255, extent=ext)
    ax[0].set_title("Top view: light falls off to the right, shadow")
    ax[1].imshow(raw, cmap="gray", extent=ext)
    ax[1].set_title("Otsu on the grey levels (threshold %.0f)" % t_raw)
    ax[2].imshow(m.debug["binary"], cmap="gray", extent=ext)
    ax[2].set_title("Ours: Otsu on I / L, capped at 35 %")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "vision_lighting.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)
    dark_paper = 100.0 * np.mean(raw[m.debug["binary"] == 0] > 0)
    print(f"lighting: plain Otsu threshold {t_raw:.0f}, marks {dark_paper:.0f} % of the free paper as obstacle; "
          f"ours finds {len(m.obstacles)} obstacles")


def figure_parallax():
    """Pose error over the arena, with and without the height correction."""
    xs = np.linspace(120, config.ARENA_W_MM - 120, 7)
    ys = np.linspace(120, config.ARENA_H_MM - 120, 6)
    rows = []
    for x in xs:
        for y in ys:
            th = 0.7
            img = synthetic.render(robot=(x, y, th))
            v = vision_on(img)
            p = v.get_robot_pose()
            corners = detect(img)[config.ROBOT_ID]
            x0, y0, th0, _, _ = marker_pose(v.arena, corners, 0.0, config.ROBOT_SIZE_MM)  # as if on the paper
            rows.append((x, y, np.hypot(p[0] - x, p[1] - y), abs(np.degrees(wrap_angle(p[2] - th))),
                         np.hypot(x0 - x, y0 - y), abs(np.degrees(wrap_angle(th0 - th)))))
    r = np.array(rows)
    C = vision_on(synthetic.render()).arena.camera_centre
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    vmax = r[:, 4].max()
    for a, col, title in ((ax[0], 4, "Without height correction"), (ax[1], 2, "With height correction")):
        sc = a.scatter(r[:, 0], r[:, 1], c=r[:, col], s=260, cmap="viridis", vmin=0, vmax=vmax)
        a.plot(C[0], C[1], "r+", ms=14, mew=2)
        a.set_xlim(0, config.ARENA_W_MM)
        a.set_ylim(0, config.ARENA_H_MM)
        a.set_aspect("equal")
        a.set_title(f"{title}: max {r[:, col].max():.1f} mm")
        a.set_xlabel("x (mm)")
        a.set_ylabel("y (mm)")
    fig.colorbar(sc, ax=ax, label="position error (mm)")
    fig.savefig(os.path.join(OUT, "vision_parallax.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"parallax: camera centre estimated at ({C[0]:.0f}, {C[1]:.0f}, {C[2]:.0f}) mm; "
          f"without correction mean {r[:, 4].mean():.1f}, max {r[:, 4].max():.1f} mm; "
          f"with correction mean {r[:, 2].mean():.2f}, max {r[:, 2].max():.2f} mm, "
          f"heading max {r[:, 3].max():.2f} deg ({len(r)} poses)")


def figure_graph_and_overlay():
    img = synthetic.render(obstacles=OBSTACLES, goal=GOAL)
    v = vision_on(img)
    m = v.build_map()
    grown = grow_obstacles(m)
    segments, S, G = visibility_graph(m, START, v.get_goal(), grown)
    path, _, _ = global_path_find(segments, S, G, "A*")   # the planner the FSM uses

    fig, ax = plt.subplots(figsize=(7, 6.6))
    for a, b in segments:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="0.75", lw=0.7)
    for poly in m.obstacles:
        ax.fill(poly[:, 0], poly[:, 1], color="k")
    for poly in grown:
        p = np.vstack([poly, poly[:1]])
        ax.plot(p[:, 0], p[:, 1], color="tab:orange", lw=1.2)
    p = np.array(path)
    ax.plot(p[:, 0], p[:, 1], "g-o", lw=2.5, ms=5)
    ax.plot(*S, "bs", ms=9)
    ax.plot(*G, "m*", ms=15)
    e = config.ROBOT_RADIUS_MM + config.EDGE_MARGIN_MM
    ax.add_patch(plt.Rectangle((e, e), config.ARENA_W_MM - 2 * e, config.ARENA_H_MM - 2 * e, fill=False, ls=":"))
    ax.set_xlim(0, config.ARENA_W_MM)
    ax.set_ylim(0, config.ARENA_H_MM)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(f"{len(segments)} edges, path {sum(np.linalg.norm(np.diff(p, axis=0), axis=1)):.0f} mm")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "vision_graph.png"), dpi=110)
    plt.close(fig)

    v.source.set(synthetic.render(robot=(100.0, 95.0, 0.9), obstacles=OBSTACLES, goal=GOAL))
    pose = v.get_robot_pose()
    out = draw(v.frame, v, pose=pose, world_map=m, grown=grown, path=path)
    cv2.imwrite(os.path.join(OUT, "vision_overlay.jpg"), cv2.resize(out, (1280, 720), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"graph: {len(m.obstacles)} obstacles, {sum(len(g) for g in grown)} grown vertices, "
          f"{len(segments)} edges, {len(path)} waypoints")


def log_numbers():
    """How often the camera gave no pose during the runs of 18 Nov (test arena, see 5.10)."""
    import csv
    n = none = n_move = none_move = 0
    gaps = []
    for f in sorted(glob.glob(os.path.join(LOG_DIR, "run_*.csv"))):
        with open(f) as fh:
            rows = list(csv.DictReader(fh))
        if f.endswith("154007.csv"):
            continue  # the camera was hidden by hand for 7.9 s
        caps = [float(r["cam_t_capture"]) for r in rows if r["cam_t_capture"]]
        gaps += list(np.diff(caps))
        for r in rows:
            moving = abs(float(r["speed_left"])) + abs(float(r["speed_right"])) > 20
            miss = r["cam_x"] == ""
            n += 1
            none += miss
            n_move += moving
            none_move += miss and moving
    gaps = np.array(gaps)
    print(f"logs (5 runs, hand occlusion excluded): {n} iterations, None {100 * none / n:.1f} %, "
          f"while moving {100 * none_move / max(n_move, 1):.1f} % of {n_move}; "
          f"time between camera poses median {1000 * np.median(gaps):.0f} ms, "
          f"95th pct {1000 * np.percentile(gaps, 95):.0f} ms, max {1000 * gaps.max():.0f} ms")


def dictionary_distance():
    """Smallest number of different bits between two of our markers (IDs 0-5), in any rotation."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICT))
    ids = list(config.CORNER_IDS) + [config.ROBOT_ID, config.GOAL_ID]
    bits = {i: cv2.aruco.Dictionary.getBitsFromByteList(d.bytesList[i:i + 1], 4) for i in ids}
    best = 16
    for a in ids:
        for k in range(1, 4):                          # a marker against its own rotations
            best = min(best, int((np.rot90(bits[a], k) != bits[a]).sum()))
        for b in ids:
            if b > a:
                for k in range(4):
                    best = min(best, int((np.rot90(bits[b], k) != bits[a]).sum()))
    print(f"dictionary: markers {ids} differ by at least {best} of 16 bits in any rotation "
          f"(maxCorrectionBits of {config.ARUCO_DICT}: {d.maxCorrectionBits})")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    dictionary_distance()
    figure_map_pipeline()
    figure_lighting()
    figure_parallax()
    figure_graph_and_overlay()
    log_numbers()
