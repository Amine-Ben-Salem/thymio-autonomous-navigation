"""Live window of the main loop: camera image with the map, the visibility graph, the path and the pose.

    view = LiveView(vision)
    view_task = asyncio.create_task(view.run())   # refreshes the window while main() waits or works
    view.message = "Remove the robot and the goal, then press Enter in the terminal"
    ...
    view.world_map, view.grown = world_map, grow_obstacles(world_map)
    ...
    view.fsm = fsm
    while ...:                                    # main loop
        view.set_state(pose, camera_pose, tracker, cmd)
        if view.quit:                             # 'q' pressed in the window
            break
    view.close()

What is drawn on the camera image:
- the arena, the markers, the obstacles (red) and the obstacles grown by the robot clearance (orange);
- the physical obstacles the robot saw while avoiding, added to the map by the FSM (purple);
- the visibility graph (thin grey lines) and the shortest path (green). Before the FSM has planned, they
  are a preview from the robot to the goal, recomputed a few times per second while the robot and the goal
  are placed. Once the FSM plans, its own path is drawn, with the graph it was planned on;
- the camera pose (green) and the filter pose with its 2-sigma ellipse (orange);
- the instruction of the current step, the state of the FSM and of the filter.
"""

import asyncio
import time

import cv2
import numpy as np

from .global_navigation import global_path_find
from .vision import visibility_graph
from .vision.draw import draw

GREEN, ORANGE, GREY, WHITE = (0, 200, 0), (0, 140, 255), (190, 190, 190), (255, 255, 255)
PURPLE = (200, 0, 200)


def _pt(p):
    return tuple(int(round(v)) for v in p)


def ellipse_points(mean_xy, cov_xy, n_sigma=2.0, n=48):
    """Points (mm) of the n-sigma ellipse of a 2x2 covariance."""
    vals, vecs = np.linalg.eigh(cov_xy)
    a = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(a), np.sin(a)])
    return (vecs @ (n_sigma * np.sqrt(np.clip(vals, 0, None))[:, None] * circle)).T + np.asarray(mean_xy)


class LiveView:
    def __init__(self, vision, window="G17 robot", scale=0.6, planner="A*", period=0.1, preview_period=0.5):
        self.vision, self.window, self.scale, self.planner = vision, window, scale, planner
        self.period, self.preview_period = period, preview_period
        self.world_map = None        # vision.build_map()
        self.grown = None            # grown obstacles (vision.grow_obstacles or fsm.grown_obstacles)
        self.fsm = None              # RobotFSM, once created: its path is drawn
        self.message = ""            # instruction of the current step
        self.quit = False            # 'q' pressed in the window
        self.pose = self.camera_pose = self.tracker = self.cmd = None
        self._segments = self._path = self._nav = None
        self._t_preview = 0.0
        self._closed = False
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    def set_state(self, pose=None, camera_pose=None, tracker=None, cmd=None):
        """Called by the main loop at every iteration."""
        self.pose, self.tracker, self.cmd = pose, tracker, cmd
        if camera_pose is not None:
            self.camera_pose = camera_pose
        if self.fsm is not None:                 # grows when the FSM adds a detected obstacle
            self.grown = self.fsm.grown_obstacles

    async def run(self):
        """Refresh the window until close()."""
        while not self._closed:
            self.refresh()
            await asyncio.sleep(self.period)

    def close(self):
        self._closed = True
        cv2.destroyWindow(self.window)

    # ------------------------------------------------------------------ drawing
    def refresh(self):
        if self.tracker is None:
            # Before the main loop: read the camera pose here (the main loop reads it afterwards).
            cam = self.vision.get_robot_pose()
            if cam is not None:
                self.camera_pose = cam
        else:
            self.vision.get_goal()           # only to analyse the newest image
        frame = self.vision.frame
        if frame is None:
            cv2.waitKey(1)
            return
        segments, path = self._graph()
        base = frame.copy()
        arena = self.vision.arena
        if arena is not None and segments:
            for a, b in segments:
                p, q = arena.to_image([a, b])
                cv2.line(base, _pt(p), _pt(q), GREY, 1, cv2.LINE_AA)
        img = draw(base, self.vision, None, self.world_map, self.grown, path)
        if arena is not None:
            for poly in getattr(self.fsm, "detected_obstacles", None) or []:
                cv2.polylines(img, [np.round(arena.to_image(poly)).astype(np.int32)], True, PURPLE, 2)
            if self.camera_pose is not None:
                self._draw_pose(img, arena, self.camera_pose, GREEN)
            if self.tracker is not None and self.tracker.initialized:
                pts = ellipse_points(self.tracker.pose[:2], self.tracker.P[:2, :2])
                cv2.polylines(img, [np.round(arena.to_image(pts)).astype(np.int32)], True, ORANGE, 2)
                self._draw_pose(img, arena, self.tracker.pose, ORANGE)
        self._draw_text(img)
        cv2.imshow(self.window, cv2.resize(img, None, fx=self.scale, fy=self.scale))
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            self.quit = True

    def _graph(self):
        """(segments, path) to draw: the FSM's plan if any, else a preview from the robot to the goal."""
        if self.world_map is None:
            return None, None
        nav = getattr(self.fsm, "global_nav", None) if self.fsm is not None else None
        if nav is not None:
            if nav is not self._nav:         # new plan: graph between its start and its goal
                self._nav, self._path = nav, nav.path
                self._segments, _, _ = visibility_graph(self.world_map, nav.path[0], nav.path[-1], grown=self.grown)
            return self._segments, self._path
        now = time.monotonic()
        if now - self._t_preview > self.preview_period:
            self._t_preview = now
            start = self.pose if self.pose is not None else self.camera_pose
            goal = self.vision.goal
            if start is not None and goal is not None:
                self._segments, s, g = visibility_graph(self.world_map, start[:2], goal, grown=self.grown)
                self._path, _, _ = global_path_find(self._segments, s, g, self.planner)
            else:
                self._segments = self._path = None
        return self._segments, self._path

    @staticmethod
    def _draw_pose(img, arena, pose, colour, length=60.0):
        x, y, th = pose[:3]
        a, b = arena.to_image([(x, y), (x + length * np.cos(th), y + length * np.sin(th))])
        cv2.circle(img, _pt(a), 6, colour, -1)
        cv2.arrowedLine(img, _pt(a), _pt(b), colour, 3, tipLength=0.3)

    def _draw_text(self, img):
        lines = []
        if self.message:
            lines.append(self.message)
        if self.fsm is None and self.world_map is not None:
            if self._path is not None:
                lines.append(f"preview: path of {len(self._path) - 1} segments (grey: visibility graph)")
            elif self.vision.goal is None:
                lines.append("preview: goal marker not seen yet")
            elif self.camera_pose is None:
                lines.append("preview: robot marker not seen yet")
            else:
                lines.append("preview: NO PATH from the robot to the goal")
        if self.cmd is not None:
            lines.append(f"FSM {self.cmd.state.name}  motors ({self.cmd.left:.0f}, {self.cmd.right:.0f})  "
                         f"{self.cmd.reason}")
        if self.tracker is not None and self.tracker.initialized:
            s = self.tracker.std
            lines.append(f"filter: {self.tracker.last_event}  sigma {s[0]:.0f} / {s[1]:.0f} mm, "
                         f"{np.degrees(s[2]):.1f} deg")
        lines.append("q in this window: stop")
        h = img.shape[0]
        for k, text in enumerate(reversed(lines)):
            y = h - 25 - 38 * k
            cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2)
