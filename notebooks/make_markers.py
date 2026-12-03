"""Printable ArUco markers -> docs/markers_A4.pdf (print at 100 %, 'actual size').

    python notebooks/make_markers.py

All 6 markers on one A4 page, drawn with matplotlib on axes spanning exactly
0-210 x 0-297, so one unit = one millimetre on the printed page.

Corner markers (IDs 0-3): each is printed on a square piece with a white border
of BORDER_MM. Cut on the solid line and put any corner of the piece on a corner
of the taped A3 paper, edges along the paper edges: the OUTER corner of the black
square then sits that border in from the paper corner, which is the arena corner
(src/vision/config.py). The rotation of the piece does not matter.

The sizes below are the ones drawn on the page. The vision uses the sizes
measured on the printed markers (config.*_SIZE_MM, PAPER_MARGIN_MM): after
printing, measure the black squares and the border with a ruler and put them there.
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
# Drawn on the page, mm: black squares and the white border of the corner pieces.
CORNER_SIZE_MM, ROBOT_SIZE_MM, GOAL_SIZE_MM, BORDER_MM = 40.0, 50.0, 40.0, 10.0


def new_page():
    fig = Figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4))  # inches
    ax = fig.add_axes((0, 0, 1, 1))                       # axes = the whole page
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(0, PAGE_H)
    ax.set_axis_off()
    return fig, ax


def line(ax, x, y, lw=0.3):
    ax.plot(x, y, color="black", linewidth=lw, solid_capstyle="butt")


def draw_marker(ax, marker_id, size_mm, cx_mm, cy_mm, border_mm, title, notes, exact_cut=False,
                front_arrow=False):
    """Marker centred on (cx, cy) with a white border of border_mm, then a cut line.
    exact_cut: solid line (the piece is positioned by its edges), else dashed."""
    cells = marker_image(marker_id, 6)  # 6x6 cells (border + 4x4 bits), 0 = black
    cell = size_mm / 6.0
    x0, y0 = cx_mm - size_mm / 2, cy_mm - size_mm / 2
    for r in range(6):
        for k in range(6):
            if cells[r, k] == 0:
                ax.add_patch(Rectangle((x0 + k * cell, y0 + (5 - r) * cell), cell, cell,
                                       facecolor="black", edgecolor="none", antialiased=False))

    q0, q1 = x0 - border_mm, x0 + size_mm + border_mm
    p0, p1 = y0 - border_mm, y0 + size_mm + border_mm
    lw = 0.3
    # dashes 2 mm on, 1.5 mm off (matplotlib counts them in line widths)
    style = "solid" if exact_cut else (0, (2.0 * PT_PER_MM / lw, 1.5 * PT_PER_MM / lw))
    ax.add_patch(Rectangle((q0, p0), q1 - q0, p1 - p0, fill=False, edgecolor="black", linewidth=lw,
                           linestyle=style))

    ax.text(cx_mm, p0 - 6, title, ha="center", va="baseline", fontsize=10, fontweight="bold")
    for i, note in enumerate(notes):
        ax.text(cx_mm, p0 - 10 - 3.5 * i, note, ha="center", va="baseline", fontsize=6.5)
    if front_arrow:
        ax.text(cx_mm, p1 + 4, "^  FRONT OF THE ROBOT  ^", ha="center", va="baseline",
                fontsize=8, fontweight="bold")


def scale_bar(ax):
    line(ax, [20, 120], [10, 10], lw=0.6)
    for x in (20, 120):
        line(ax, [x, x], [8, 12], lw=0.6)
    ax.text(125, 9, "must measure exactly 100 mm (print at 100 %, no 'fit to page')",
            va="baseline", fontsize=7)


def main():
    out = os.path.join(os.path.dirname(__file__), "..", "docs", "markers_A4.pdf")
    m, s = BORDER_MM, CORNER_SIZE_MM
    names = {0: "bottom-left (ORIGIN)", 1: "bottom-right", 2: "top-right", 3: "top-left"}
    spots = {0: (55, 238), 1: (155, 238), 2: (155, 162), 3: (55, 162)}
    with PdfPages(out, metadata={"Title": "G17 ArUco markers (DICT_4X4_50)"}) as pdf:
        fig, ax = new_page()
        ax.text(PAGE_W / 2, 286, "G17 ArUco markers (DICT_4X4_50)  -  arena = 6 A3 sheets",
                ha="center", va="baseline", fontsize=11, fontweight="bold")
        ax.text(PAGE_W / 2, 280, f"Corners: cut EXACTLY on the solid line ({s + 2 * m:.0f} mm square), then put "
                f"any corner of the piece on the matching corner of the paper,", ha="center", va="baseline", fontsize=7)
        ax.text(PAGE_W / 2, 276, f"edges along the paper edges. The outer black corner ({m:.0f} mm in) is the "
                "arena corner. Rotation does not matter.", ha="center", va="baseline", fontsize=7)
        for mid, name in names.items():
            draw_marker(ax, mid, s, *spots[mid], m, f"ID {mid}  -  corner {name}",
                        [f"black square {s:.0f} mm, white border {m:.0f} mm"], exact_cut=True)

        rs, gs = ROBOT_SIZE_MM, GOAL_SIZE_MM
        quiet = rs / 6.0 * 1.2  # white margin of at least one cell, needed by the detector
        draw_marker(ax, config.ROBOT_ID, rs, 55, 62, quiet, f"ID {config.ROBOT_ID}  -  ROBOT",
                    [f"black square {rs:.0f} mm, on a flat rigid card on the Thymio",
                     "centre above the midpoint between the wheels, top edge to the front"], front_arrow=True)
        quiet = gs / 6.0 * 1.2
        draw_marker(ax, config.GOAL_ID, gs, 155, 62, quiet, f"ID {config.GOAL_ID}  -  GOAL",
                    [f"black square {gs:.0f} mm, flat on the paper, centre = goal",
                     "cut on the dashed line"])
        scale_bar(ax)
        pdf.savefig(fig)
    print("written", os.path.abspath(out))


if __name__ == "__main__":
    main()
