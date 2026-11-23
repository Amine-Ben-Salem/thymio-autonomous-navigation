"""Debug drawing on the camera image (for the live viewer and the notebook)."""

import cv2
import numpy as np

from . import config


def _pt(p):
    return tuple(int(round(v)) for v in p)


def draw(frame, vision, pose=None, world_map=None, grown=None, path=None):
    """grown: obstacles grown by the robot clearance (graph.grow_obstacles), drawn thin;
    path: list of (x, y) waypoints in mm, drawn in green."""
    img = frame.copy()
    det = vision.detections
    if det:
        ids = np.array(list(det.keys()), dtype=np.int32).reshape(-1, 1)
        corners = [c.reshape(1, 4, 2).astype(np.float32) for c in det.values()]
        cv2.aruco.drawDetectedMarkers(img, corners, ids)

    arena = vision.arena
    if arena is not None:
        sheet = np.array([[0, 0], [config.ARENA_W_MM, 0], [config.ARENA_W_MM, config.ARENA_H_MM],
                          [0, config.ARENA_H_MM]])
        cv2.polylines(img, [np.round(arena.to_image(sheet)).astype(np.int32)], True, (255, 200, 0), 2)
        L = 0.12 * config.ARENA_W_MM  # axis length: 105 mm on the 6-A3 arena
        o, x, y = arena.to_image([[0, 0], [L, 0], [0, L]])
        cv2.arrowedLine(img, _pt(o), _pt(x), (0, 0, 255), 3)
        cv2.arrowedLine(img, _pt(o), _pt(y), (0, 200, 0), 3)

        if world_map is not None:
            for poly in world_map.obstacles:
                cv2.polylines(img, [np.round(arena.to_image(poly)).astype(np.int32)], True, (0, 0, 255), 2)

        for poly in grown or []:
            cv2.polylines(img, [np.round(arena.to_image(poly)).astype(np.int32)], True, (0, 120, 255), 1)
        if path is not None and len(path) >= 2:
            cv2.polylines(img, [np.round(arena.to_image(np.asarray(path))).astype(np.int32)], False, (0, 220, 0), 3)

        goal = vision.goal
        if goal is not None:
            cv2.circle(img, _pt(arena.to_image([goal])[0]), 12, (255, 0, 255), 3)

        if pose is not None:
            x0, y0, th = pose
            L = 0.085 * config.ARENA_W_MM  # heading arrow: 74 mm on the 6-A3 arena
            tip = (x0 + L * np.cos(th), y0 + L * np.sin(th))
            a, b = arena.to_image([(x0, y0), tip])
            cv2.circle(img, _pt(a), 6, (0, 255, 255), -1)
            cv2.arrowedLine(img, _pt(a), _pt(b), (0, 255, 255), 3, tipLength=0.25)

    lines = [f"reason: {vision.status.get('reason')}"]
    if pose is not None:
        lines.append(f"x={pose[0]:7.1f} mm  y={pose[1]:7.1f} mm  theta={np.degrees(pose[2]):6.1f} deg")
    if arena is not None:
        lines.append("camera height ~ %.0f mm" % arena.camera_centre[2])
    for k, text in enumerate(lines):
        cv2.putText(img, text, (20, 40 + 35 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(img, text, (20, 40 + 35 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return img
