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
path, explored, n_ops = global_path_find(segments, S, G, "A*")   # the planner of the FSM
```

## Conventions
- mm and rad; `theta` in (−π, π], 0 along +x, positive counter-clockwise.
- Arena = 6 A3 sheets, **portrait**, taped 3 columns × 2 rows (paper 891 × 840 mm, nearly square; x along the 3 sheets, from marker 0 to marker 1). Its corners are the **outer corners** of the 4 corner markers' black squares, 9.6 mm in from the paper corners, so the arena is 871.8 × 820.8 mm (`ARENA_W_MM`, `ARENA_H_MM`).
- Origin = bottom-left arena corner (outer corner of marker 0); x along the long edge, y along the short edge, y up.
- `pose` is the midpoint between the wheels.
- `world_map.obstacles`: list of `(N, 2)` arrays, convex hull vertices in mm, counter-clockwise, **not inflated**.
- `visibility_graph()` grows them by `ROBOT_RADIUS_MM + SAFETY_MARGIN_MM` (config) and returns the graph edges `segments` (list of `((x, y), (x, y))`), `S` and `G`, the input of `global_path_find`. Waypoints are corners of the grown obstacles, so following the path keeps the robot at least that clearance away from every obstacle.

## When `get_robot_pose()` returns `None`
`vision.status["reason"]` says why; the cases are listed at the top of `vision.py`.
`get_goal()` keeps the last seen goal when it is hidden (e.g. the robot is on top of it).

## Markers
`docs/markers_A4.pdf` (made by `notebooks/make_markers.py` with matplotlib): all 6 on one A4 page. The vision uses the sizes measured with a ruler on our markers (table below, `*_SIZE_MM` in `config.py`); measure them again after a reprint.

Corner markers: cut **exactly** on the solid line (piece of 57.6 mm = 38.4 mm marker + 9.6 mm white border), put any corner of the piece on the matching corner of the paper with its edges along the paper edges. Their rotation does not matter: the outer corner is the one farthest from the arena centre, and the homography is fitted to all 16 corners of the 4 markers.

| ID | Role | Black square (measured) |
|---|---|---|
| 0 / 1 / 2 / 3 | corners BL (origin) / BR / TR / TL, outer corner = arena corner | 38.4 mm |
| 4 | robot, centred over the wheel axle, top edge to the front | 48.0 mm |
| 5 | goal, flat on the paper | 38.4 mm |

Camera: AUKEY Stream Series PC-W1, 1920 × 1080 MJPG at 30 fps, fixed focus 0.5–3 m. Horizontal field of view measured on the set-up: `HFOV_DEG = 66.5` (`webcam_check.py --fov`; the box gives ≥ 75° on the diagonal, 67.5° horizontal). Only the 4 corner markers have to be in the image, so the 820.8 mm depth of the arena needs the camera at least 1.11 m above the paper. Ours is at 1115 mm, over the middle: a 38.4 mm marker is then 50 px wide (8.4 px per cell).

Opening (`camera.py`): on Windows the default back-end (Media Foundation) took tens of seconds to open the webcam, and every change of resolution afterwards could restart it (main.py took 1-3 min to start). The size and MJPG are now given at the opening, with `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0`; `camera.open_time_s` gives the time, and `python notebooks/webcam_check.py --camera N` compares the back-ends (`CAMERA_BACKEND`, `CAMERA_MJPG` in `config.py`).

## Files
`config.py` settings · `camera.py` capture thread + `StaticSource` (images you choose) · `markers.py` ArUco detection · `geometry.py` pixel → mm, height correction, marker pose · `map_builder.py` obstacle map · `graph.py` grown obstacles + visibility graph · `vision.py` public API (`Vision`) · `mock.py` `MockVision` · `draw.py` debug overlay · `synthetic.py` synthetic test images · `simulation.py` the whole module on a synthetic image, without robot or webcam (report 2.9).

Needs `opencv-contrib-python` ≥ 4.7 (`pip install -r requirements.txt`).

Tests: `python -m pytest notebooks/test_vision.py notebooks/test_graph.py notebooks/test_arena.py notebooks/test_webcam_check.py -q` · Live viewer: `python notebooks/vision_live.py --list`, then `--camera N` (keys: m map, p path preview, s save frame, q quit).

## Another rectangle with the same printed markers
`python notebooks/vision_live.py --camera N --arena W H` (or `config.use_arena(W, H)`), with `W H` = measured distances between the **outer** corners of markers 0 → 1 and 0 → 3. Only the corner positions change.

## Measured on the real set-up
Details and method in the report, section 2.8.
- Arena 871.8 × 820.8 mm between the outer corners of markers 0 → 1 and 0 → 3; black squares 38.4 mm (corners, goal) and 48.0 mm (robot): `data/vision/arena.csv`.
- Camera 1115 mm above the paper (tape, lens to paper); the homography gives 1114 mm with `HFOV_DEG = 66.5`, so the real field of view is 66.4° and we kept 66.5°: `data/vision/camera.csv`.
- Accuracy of the pose, goal marker at 2 taped points, 30 images each: 4.6 mm near corner 0 and 6.6 mm near corner 2 (`data/vision/accuracy.csv`, `notebooks/vision_measurements.ipynb`). The camera noise R of the filter comes from these two errors.
