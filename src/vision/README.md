# Vision

Overhead camera → robot pose, goal and static obstacle map, from ArUco markers (`DICT_4X4_50`).

## Use it

```python
from src.vision import Vision          # or MockVision: same API, no camera (noise: NOISE_MM, NOISE_DEG)
vision = Vision()                       # opens config.CAMERA_INDEX
vision.setup()                          # waits until the 4 corner markers are seen
world_map = vision.build_map()          # once, robot and goal OFF the arena
pose = vision.get_robot_pose()          # (x, y, theta) or None
goal = vision.get_goal()                # (x, y) or None
vision.close()
# Also readable, e.g. for drawing: vision.frame (last image), vision.detections
# (its markers), vision.goal (last seen goal), vision.arena (pixel <-> mm mapping).

# Graph for the global planner (src/global_navigation/pathfinding.py):
from src.vision import visibility_graph
segments, S, G = visibility_graph(world_map, start=pose[:2], goal=goal)
path, explored, n_ops = global_path_find(segments, S, G, "Dijkstra")
```

## Conventions
- mm and rad; `theta` in (−π, π], 0 along +x, positive counter-clockwise.
- Arena = 6 A3 sheets, **portrait**, taped 3 columns × 2 rows (paper 891 × 840 mm, nearly square; x along the 3 sheets, from marker 0 to marker 1). Its corners are the **outer corners** of the 4 corner markers' black squares, 9.6 mm in from the paper corners (the 10 mm border printed at 96 %, see below), so the arena is 871.8 × 820.8 mm (measure it once taped and update `ARENA_W_MM`, `ARENA_H_MM`; layout in `SHEETS_X/Y`, `SHEET_X/Y_MM`).
- Origin = bottom-left arena corner (outer corner of marker 0); x along the long edge, y along the short edge, y up.
- `pose` is the midpoint between the wheels.
- `world_map.obstacles`: list of `(N, 2)` arrays, convex hull vertices in mm, counter-clockwise, **not inflated**.
- `visibility_graph()` grows them by `ROBOT_RADIUS_MM + SAFETY_MARGIN_MM` (config) and returns the graph edges `segments` (list of `((x, y), (x, y))`), `S` and `G`, the input of `global_path_find`. Waypoints are corners of the grown obstacles, so following the path keeps the robot at least that clearance away from every obstacle.

## When `get_robot_pose()` returns `None`
`vision.status["reason"]` says why:
- `no new frame`: no new image since the last call (a frame is never used twice);
- `robot marker not detected`: camera hidden, blur, occlusion;
- `marker deformed (...)`: the marker doesn't map to a square of the right size (partly hidden, blurred);
- `pose outside the arena`;
- `camera moved and a corner marker is hidden`: the pixel → mm mapping can't be trusted.

`get_goal()` keeps the last seen goal when it is hidden (e.g. the robot is on top of it).

## Markers
`docs/markers_A4.pdf` (made by `notebooks/make_markers.py` with matplotlib): all 6 on one A4 page. Print at 100 %, check the 100 mm scale bar.

**Our sheet was printed at 96 %** (the scale bar measures 96 mm) and kept: `config.PRINT_SCALE = 0.96`, and the vision uses the printed sizes `*_SIZE_MM = PRINT_SCALE × *_SIZE_DRAWN_MM` (table below). The PDF still draws the 100 % design. After a reprint at 100 %, set `PRINT_SCALE = 1.0`.

Corner markers: cut **exactly** on the solid line (drawn 60 mm = 40 mm marker + 10 mm white border; printed 57.6 = 38.4 + 9.6 mm), put any corner of the piece on the matching corner of the paper with its edges along the paper edges. Their rotation does not matter: the outer corner is the one farthest from the arena centre, and the homography is fitted to all 16 corners of the 4 markers.

| ID | Role | Black square, drawn | printed (96 %) |
|---|---|---|---|
| 0 / 1 / 2 / 3 | corners BL (origin) / BR / TR / TL, outer corner = arena corner | 40 mm | 38.4 mm |
| 4 | robot, centred over the wheel axle, top edge to the front | 50 mm | 48.0 mm |
| 5 | goal, flat on the paper | 40 mm | 38.4 mm |

Camera: AUKEY Stream Series PC-W1, 1920 × 1080 MJPG at 30 fps, fixed focus 0.5–3 m, FOV ≥ 75° on the box (diagonal → `HFOV_DEG = 67.5`, 41° vertical; measure it with `webcam_check.py --fov`). The 840 mm paper depth needs the camera ≥ 1.15 m above the paper: put it at **~1.3 m**, over the middle. A 38.4 mm marker is then ~41 px wide (~7 px per cell).

Opening (`camera.py`): on Windows the default back-end (Media Foundation) took tens of seconds to open the webcam, and every change of resolution afterwards could restart it (main.py took 1-3 min to start). The size and MJPG are now given at the opening, with `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0`; `camera.open_time_s` gives the time, and `python notebooks/webcam_check.py --camera N` compares the back-ends (`CAMERA_BACKEND`, `CAMERA_MJPG` in `config.py`). Measured field of view: 66.5° (`webcam_check.py --fov`).

## Files
`config.py` settings · `camera.py` capture thread · `markers.py` ArUco detection · `geometry.py` pixel → mm, height correction, marker pose · `map_builder.py` obstacle map · `graph.py` grown obstacles + visibility graph · `vision.py` public API + `MockVision` · `draw.py` debug overlay · `synthetic.py` synthetic test images.

Needs `opencv-contrib-python` ≥ 4.7 (`pip install -r requirements.txt`).

Tests: `python -m pytest notebooks/test_vision.py notebooks/test_graph.py -q` · Live viewer: `python notebooks/vision_live.py --list`, then `--camera N` (keys: m map, p path preview, s save frame, q quit).

## Test without printing: iPad arena
Open `notebooks/ipad_test_arena.html` on an iPad (Safari, landscape, full brightness). It shows the 4 corner markers, a draggable robot and goal, two obstacles, and the **true** robot pose at the bottom. Then run
`python notebooks/vision_live.py --camera N --ipad W H` with `W H` as printed on the page, and compare the printed pose with the true one. `config.use_ipad_test(W, H)` switches every setting to the small arena (marker sizes, robot marker flat, map parameters); `config.use_default()` switches back. The iPad page follows the same rule: arena corners = outer corners of the corner markers.

## Another rectangle with the same printed markers
`python notebooks/vision_live.py --camera N --arena W H` (or `config.use_arena(W, H)`), with `W H` = measured distances between the **outer** corners of markers 0 → 1 and 0 → 3. Only the corner positions change. `config.use_a0()` = an A0-sized arena (1189 × 841 mm), used by `test_graph.py`.

## To measure on the real set-up (then update `config.py`)
- printed marker sizes (ruler);
- robot half-width (`ROBOT_RADIUS_MM`, 55 mm with a 25 mm margin: valid because motion control turns in arcs, see `config.py`);
- robot marker height above the paper, and its offset from the wheel axle (spin on the spot, fit a circle);
- camera noise R: σx, σy, σθ from ~200 frames of a still robot, at several places in the arena.
