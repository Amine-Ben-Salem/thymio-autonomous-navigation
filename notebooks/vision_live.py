"""Live vision viewer (webcam or iPhone via Continuity Camera).

    python notebooks/vision_live.py --list                     # find the camera index
    python notebooks/vision_live.py --camera 1                 # real A3 arena
    python notebooks/vision_live.py --camera 1 --ipad 193 123  # iPad test arena (W H from the page)
    python notebooks/vision_live.py --camera 1 --arena 700 500 # smaller rectangle of printed markers
                                                               # (W H = measured distances between outer corners)

Keys:  m = build the obstacle map (robot and goal off the arena), shows the grown obstacles
       p = path preview on/off (visibility graph + a small Dijkstra, only for this viewer;
           the project's planner is src/global_navigation)
       s = save the current frame to data/captures/
       q = quit
"""

import argparse
import heapq
import math
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vision import Vision  # noqa: E402
from src.vision import config  # noqa: E402
from src.vision.camera import Camera, list_cameras  # noqa: E402
from src.vision.draw import draw  # noqa: E402
from src.vision.graph import grow_obstacles, visibility_graph  # noqa: E402


def preview_path(world_map, grown, start, goal):
    """Shortest path on the visibility graph (viewer only)."""
    segments, S, G = visibility_graph(world_map, start, goal, grown=grown)
    adj = {}
    for a, b in segments:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    dist, prev, heap = {S: 0.0}, {}, [(0.0, S)]
    while heap:
        d, u = heapq.heappop(heap)
        if u == G:
            path = [G]
            while path[-1] != S:
                path.append(prev[path[-1]])
            return path[::-1]
        if d > dist[u]:
            continue
        for v in adj.get(u, []):
            nd = d + math.dist(u, v)
            if nd < dist.get(v, float("inf")):
                dist[v], prev[v] = nd, u
                heapq.heappush(heap, (nd, v))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    ap.add_argument("--list", action="store_true", help="list available cameras and exit")
    arena = ap.add_mutually_exclusive_group()
    arena.add_argument("--ipad", nargs=2, type=float, metavar=("W", "H"),
                       help="use the iPad test arena (notebooks/ipad_test_arena.html), W H in mm as shown on the page")
    arena.add_argument("--arena", nargs=2, type=float, metavar=("W", "H"),
                       help="printed markers placed in a smaller rectangle: W H = measured distances between "
                            "the OUTER corners of markers 0 -> 1 and 0 -> 3, in mm")
    args = ap.parse_args()
    if args.ipad:
        config.use_ipad_test(*args.ipad)
        print(f"iPad test arena {args.ipad[0]:.0f} x {args.ipad[1]:.0f} mm")
    if args.arena:
        config.use_arena(*args.arena)
        print(f"arena {args.arena[0]:.0f} x {args.arena[1]:.0f} mm (printed markers)")

    if args.list:
        for i, w, h in list_cameras():
            print(f"camera {i}: {w}x{h}")
        return

    vision = Vision(Camera(args.camera))
    vision.source.wait_first_frame()
    world_map, grown, show_path, last_pose, last_print = None, None, False, None, 0.0
    save_dir = os.path.join(os.path.dirname(__file__), "..", "data", "captures")
    try:
        while True:
            pose = vision.get_robot_pose()
            frame = vision.frame
            if frame is None:
                time.sleep(0.01)
                continue
            if pose is not None:
                last_pose = pose
            if time.time() - last_print > 0.5:
                txt = "None" if pose is None else "x=%7.1f  y=%7.1f  theta=%6.1f deg" % (pose[0], pose[1], math.degrees(pose[2]))
                print(txt, "|", vision.status["reason"])
                last_print = time.time()
            path = None
            if show_path and world_map is not None and last_pose is not None and vision.get_goal() is not None:
                path = preview_path(world_map, grown, last_pose[:2], vision.get_goal())
            view = draw(frame, vision, pose, world_map, grown, path)
            cv2.imshow("vision", cv2.resize(view, None, fx=0.6, fy=0.6))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                if vision.arena is None:
                    print("corner markers not all visible yet")
                else:
                    world_map = vision.build_map()
                    grown = grow_obstacles(world_map)
                    d = world_map.debug
                    print(f"{len(world_map.obstacles)} obstacles | threshold used {d['threshold']:.0f}/255 "
                          f"(Otsu {d['otsu_threshold']:.0f}, cap {config.MAX_OBSTACLE_RATIO * 255:.0f})")
                    if d["otsu_threshold"] > 1.3 * config.MAX_OBSTACLE_RATIO * 255:
                        print("  note: Otsu is far above the cap: obstacles may look lighter than the cap allows "
                              "(missing or shrunk obstacles -> check config.MAX_OBSTACLE_RATIO)")
                    for i, poly in enumerate(world_map.obstacles):
                        print(f"  obstacle {i}: " + " ".join(f"({x:.0f},{y:.0f})" for x, y in poly))
                    cv2.imshow("map: binary", cv2.resize(world_map.debug["binary"], None, fx=0.6, fy=0.6))
            if key == ord("p"):
                show_path = not show_path
                print("path preview", "on" if show_path else "off", "" if world_map is not None else "(press m first)")
            if key == ord("s"):
                os.makedirs(save_dir, exist_ok=True)
                path = os.path.join(save_dir, time.strftime("frame_%H%M%S.png"))
                cv2.imwrite(path, frame)
                print("saved", path)
    finally:
        vision.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
