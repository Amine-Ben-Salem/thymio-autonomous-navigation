"""Printable ArUco markers -> docs/markers_A4.pdf (print at 100 %, 'actual size').

    python notebooks/make_markers.py

Drawn with matplotlib on an A4 page whose axes span exactly 0-210 x 0-297, so
one unit = one millimetre on the printed page.
"""

import os
import sys

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vision import config  # noqa: E402
from src.vision.markers import marker_image  # noqa: E402

PAGE_W, PAGE_H = 210.0, 297.0  # A4, mm
PT_PER_MM = 72 / 25.4


def new_page():
    fig = Figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4))  # inches
    ax = fig.add_axes((0, 0, 1, 1))                       # axes = the whole page
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(0, PAGE_H)
    ax.set_axis_off()
    return fig, ax


def line(ax, x, y, lw=0.3):
    ax.plot(x, y, color="black", linewidth=lw, solid_capstyle="butt")


def draw_marker(ax, marker_id, size_mm, cx_mm, cy_mm, title, notes, front_arrow=False):
    cells = marker_image(marker_id, 6)  # 6x6 cells (border + 4x4 bits), 0 = black
    cell = size_mm / 6.0
    quiet = cell * 1.2  # white margin of at least one cell, needed by the detector
    x0, y0 = cx_mm - size_mm / 2, cy_mm - size_mm / 2
    for r in range(6):
        for k in range(6):
            if cells[r, k] == 0:
                ax.add_patch(Rectangle((x0 + k * cell, y0 + (5 - r) * cell), cell, cell,
                                       facecolor="black", edgecolor="none", antialiased=False))

    # cut line (dashes 2 mm on, 1.5 mm off; matplotlib counts them in line widths)
    q0, q1 = x0 - quiet, x0 + size_mm + quiet
    p0, p1 = y0 - quiet, y0 + size_mm + quiet
    lw = 0.3
    ax.add_patch(Rectangle((q0, p0), q1 - q0, p1 - p0, fill=False, edgecolor="black", linewidth=lw,
                           linestyle=(0, (2.0 * PT_PER_MM / lw, 1.5 * PT_PER_MM / lw))))
    # centre ticks (to put the marker centre on the sheet corner)
    t = 4
    for (a, b, d, e) in [(cx_mm, p0, cx_mm, p0 - t), (cx_mm, p1, cx_mm, p1 + t),
                         (q0, cy_mm, q0 - t, cy_mm), (q1, cy_mm, q1 + t, cy_mm)]:
        line(ax, [a, d], [b, e])

    ax.text(cx_mm, p0 - 9, title, ha="center", va="baseline", fontsize=11, fontweight="bold")
    for i, note in enumerate(notes):
        ax.text(cx_mm, p0 - 14 - 4 * i, note, ha="center", va="baseline", fontsize=8)
    if front_arrow:
        ax.text(cx_mm, p1 + 6, "^  FRONT OF THE ROBOT  ^", ha="center", va="baseline",
                fontsize=9, fontweight="bold")


def scale_bar(ax):
    line(ax, [20, 120], [12, 12], lw=0.6)
    for x in (20, 120):
        line(ax, [x, x], [10, 14], lw=0.6)
    ax.text(125, 11, "must measure exactly 100 mm (print at 100 %, no 'fit to page')",
            va="baseline", fontsize=7)


def main():
    out = os.path.join(os.path.dirname(__file__), "..", "docs", "markers_A4.pdf")
    names = {0: "bottom-left (ORIGIN)", 1: "bottom-right", 2: "top-right", 3: "top-left"}
    with PdfPages(out, metadata={"Title": "G17 ArUco markers (DICT_4X4_50)"}) as pdf:
        for mid, name in names.items():
            fig, ax = new_page()
            draw_marker(ax, mid, config.CORNER_SIZE_MM, 105, 175, f"ID {mid}  -  corner {name}",
                        [f"black square {config.CORNER_SIZE_MM:.0f} mm  -  cut along the dashed line",
                         "put the CENTRE of the marker exactly on this corner of the A0 sheet",
                         "(use the 4 ticks: they mark the centre lines), edges parallel to the sheet"])
            scale_bar(ax)
            pdf.savefig(fig)

        fig, ax = new_page()
        draw_marker(ax, config.ROBOT_ID, config.ROBOT_SIZE_MM, 105, 222, f"ID {config.ROBOT_ID}  -  ROBOT",
                    [f"black square {config.ROBOT_SIZE_MM:.0f} mm  -  on a flat rigid card on top of the Thymio",
                     "centre above the midpoint between the wheels, top edge towards the front"], front_arrow=True)
        draw_marker(ax, config.GOAL_ID, config.GOAL_SIZE_MM, 105, 92, f"ID {config.GOAL_ID}  -  GOAL",
                    [f"black square {config.GOAL_SIZE_MM:.0f} mm  -  lies flat on the paper, centre = goal"])
        scale_bar(ax)
        pdf.savefig(fig)
    print("written", os.path.abspath(out))


if __name__ == "__main__":
    main()
