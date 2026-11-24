"""Live window of main.py: camera image with the map, the visibility graph, the path and the poses, a status
bar on top and the buttons of the session at the bottom (mouse or keyboard).

    view = LiveView(vision)
    view_task = asyncio.create_task(view.run())   # refreshes the window while main() waits or works
    view.phase = "map"                            # which buttons are offered (see BUTTONS)
    action = await view.wait_action()             # "map", "start", "stop", "keep" or "quit"
    view.set_map(world_map, detected)             # map (and the obstacles kept from the previous trials)
    view.start_trial(fsm, n)                      # its path is drawn ...
    view.set_state(pose, camera_pose, tracker, cmd)   # ... and the poses, at every iteration
    action = view.poll_action()                   # during a trial: None, "stop" or "quit"
    view.end_trial(summary)
    view.close()

Buttons (key): Build map (M), Start / Retry (Space or R), Stop (S), Keep detected obstacles (K), Quit (Q).

What is drawn on the camera image:
- the arena, the markers, the obstacles (red) and the obstacles grown by the robot clearance (orange);
- the physical obstacles the robot saw while avoiding, added to the map by the FSM (purple);
- the visibility graph (thin grey lines) and the shortest path (green). Before a trial starts, they are a
  preview from the robot to the goal, recomputed a few times per second while the robot and the goal are
  placed. During a trial, the FSM's own path is drawn, with the graph it was planned on;
- the camera pose (green) and the filter pose with its 2-sigma ellipse (orange);
- the state of the FSM and of the filter.
"""

import asyncio
import time
from collections import deque

import cv2
import numpy as np

from .global_navigation import global_path_find
from .vision import Map, grow_obstacles, visibility_graph
from .vision.draw import draw

GREEN, ORANGE, GREY, WHITE = (0, 200, 0), (0, 140, 255), (190, 190, 190), (255, 255, 255)
PURPLE = (200, 0, 200)
BAR_BG, BAR_FG, DIM, ACCENT = (40, 40, 40), (235, 235, 235), (110, 110, 110), (255, 170, 60)

# (action, label, keys)
BUTTONS = [("map", "Build map", "M", (ord("m"),)),
           ("start", "Start", "Space", (ord(" "), ord("r"))),
           ("stop", "Stop", "S", (ord("s"),)),
           ("quit", "Quit", "Q", (ord("q"), 27))]
# Actions offered in each phase of the session (main.py)
PHASES = {"connecting": {"quit"},
          "map": {"map", "quit", "keep"},
          "place": {"map", "start", "quit", "keep"},
          "running": {"stop", "quit"},
          "done": {"map", "start", "quit", "keep"}}
PHASE_LABEL = {"connecting": ("Connecting", DIM), "map": ("Build the map", ACCENT),
               "place": ("Ready", (90, 200, 90)), "running": ("Running", (90, 200, 90)),
               "done": ("Stopped", ACCENT)}
TOP_H, BOTTOM_H = 44, 76


def _pt(p):
    return tuple(int(round(v)) for v in p)


def ellipse_points(mean_xy, cov_xy, n_sigma=2.0, n=48):
    """Points (mm) of the n-sigma ellipse of a 2x2 covariance."""
    vals, vecs = np.linalg.eigh(cov_xy)
    a = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(a), np.sin(a)])
    return (vecs @ (n_sigma * np.sqrt(np.clip(vals, 0, None))[:, None] * circle)).T + np.asarray(mean_xy)


def _text(img, text, org, scale=0.55, colour=BAR_FG, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


class LiveView:
    def __init__(self, vision, window="G17 robot", scale=0.6, planner="A*", period=0.1, preview_period=0.5,
                 show=True):
        self.vision, self.window, self.scale, self.planner = vision, window, scale, planner
        self.period, self.preview_period, self.show = period, preview_period, show
        self.world_map = None        # vision.build_map()
        self.grown = None            # grown obstacles (with the detected ones)
        self.detected = []           # detected obstacles to draw outside a trial (kept from the previous ones)
        self.fsm = None              # RobotFSM of the current trial: its path is drawn
        self.message = ""            # instruction of the current step (bottom line)
        self.phase = "connecting"    # see PHASES
        self.trial = 0               # number of the current / last trial
        self.trial_info = ""         # e.g. "42 s, 2 replans, 1 obstacle detected"
        self.robot_status = "Thymio: connecting"
        self.keep_obstacles = True   # keep the detected obstacles from one trial to the next
        self.quit = False            # Quit asked (button or key)
        self.pose = self.camera_pose = self.tracker = self.cmd = None
        self._segments = self._path = self._nav = None
        self._t_preview = 0.0
        self._t_trial = None
        self._closed = False
        self._actions = deque()
        self._buttons = []           # (action, x0, y0, x1, y1) in window pixels, for the mouse
        self.last_image = None       # last image shown (tests, screenshots)
        if show:
            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(window, self._on_mouse)

    # ------------------------------------------------------------------ session
    def set_map(self, world_map, detected=()):
        """Map of the vision and the detected obstacles kept from the previous trials (drawn in purple)."""
        self.world_map, self.detected = world_map, [np.asarray(p, dtype=float) for p in detected]
        full = Map(world_map.width_mm, world_map.height_mm, list(world_map.obstacles) + self.detected)
        self.grown = grow_obstacles(full)
        self._nav = None
        self._t_preview = 0.0

    def start_trial(self, fsm, number):
        self.fsm, self.trial, self.trial_info = fsm, number, ""
        self.phase, self.message = "running", ""
        self._t_trial = time.monotonic()

    def end_trial(self, summary):
        self.trial_info = summary
        self.fsm, self.tracker, self.cmd, self.pose = None, None, None, None
        self.phase, self._t_trial, self._nav = "done", None, None

    def set_state(self, pose=None, camera_pose=None, tracker=None, cmd=None):
        """Called by the main loop at every iteration of a trial."""
        self.pose, self.tracker, self.cmd = pose, tracker, cmd
        if camera_pose is not None:
            self.camera_pose = camera_pose
        if self.fsm is not None:                 # grows when the FSM adds a detected obstacle
            self.grown = self.fsm.grown_obstacles

    # ------------------------------------------------------------------ actions (buttons, keys)
    def allowed(self, action):
        return action in PHASES.get(self.phase, set())

    def push(self, action):
        """An action asked by a button or a key (or a test). Ignored when the phase does not offer it."""
        if action == "quit":
            self.quit = True
        if not self.allowed(action):
            return
        if action == "keep":                     # a switch, read by main.py when a trial starts
            self.keep_obstacles = not self.keep_obstacles
            return
        self._actions.append(action)

    def poll_action(self):
        """Next action asked, or None."""
        return self._actions.popleft() if self._actions else None

    async def wait_action(self):
        while not self._actions:
            await asyncio.sleep(0.03)
        return self._actions.popleft()

    def _on_key(self, key):
        if key == ord("k"):
            self.push("keep")
            return
        for action, _, _, keys in BUTTONS:
            if key in keys:
                self.push(action)
                return

    def _on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONUP:
            return
        for action, x0, y0, x1, y1 in self._buttons:
            if x0 <= x <= x1 and y0 <= y <= y1:
                self.push(action)
                return

    # ------------------------------------------------------------------ loop
    async def run(self):
        """Refresh the window until close()."""
        while not self._closed:
            self.refresh()
            await asyncio.sleep(self.period)

    def close(self):
        self._closed = True
        if self.show:
            try:
                cv2.destroyWindow(self.window)
            except cv2.error:
                pass

    # ------------------------------------------------------------------ drawing
    def refresh(self):
        if self.tracker is None:
            # Outside a trial: read the camera pose here (the main loop reads it during a trial).
            cam = self.vision.get_robot_pose()
            if cam is not None:
                self.camera_pose = cam
        else:
            self.vision.get_goal()           # only to analyse the newest image
        frame = getattr(self.vision, "frame", None)
        if frame is None:
            scene = np.full((int(1080 * self.scale), int(1920 * self.scale), 3), 30, np.uint8)
        else:
            scene = cv2.resize(self._scene(frame), None, fx=self.scale, fy=self.scale)
        img = self._compose(scene)
        self.last_image = img
        if self.show:
            cv2.imshow(self.window, img)
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                self._on_key(key)

    def _scene(self, frame):
        segments, path = self._graph()
        base = frame.copy()
        arena = self.vision.arena
        if arena is not None and segments:
            for a, b in segments:
                p, q = arena.to_image([a, b])
                cv2.line(base, _pt(p), _pt(q), GREY, 1, cv2.LINE_AA)
        img = draw(base, self.vision, None, self.world_map, self.grown, path)
        if arena is not None:
            detected = self.fsm.detected_obstacles if self.fsm is not None else self.detected
            for poly in detected or []:
                cv2.polylines(img, [np.round(arena.to_image(poly)).astype(np.int32)], True, PURPLE, 2)
            if self.camera_pose is not None:
                self._draw_pose(img, arena, self.camera_pose, GREEN)
            if self.tracker is not None and self.tracker.initialized:
                pts = ellipse_points(self.tracker.pose[:2], self.tracker.P[:2, :2])
                cv2.polylines(img, [np.round(arena.to_image(pts)).astype(np.int32)], True, ORANGE, 2)
                self._draw_pose(img, arena, self.tracker.pose, ORANGE)
        self._draw_overlay(img)
        return img

    def _graph(self):
        """(segments, path) to draw: the FSM's plan during a trial, else a preview from the robot to the goal."""
        if self.world_map is None:
            return None, None
        nav = getattr(self.fsm, "global_nav", None) if self.fsm is not None else None
        if nav is not None:
            if nav is not self._nav:         # new plan: graph between its start and its goal
                self._nav, self._path = nav, nav.path
                self._segments, _, _ = visibility_graph(self.world_map, nav.path[0], nav.path[-1], grown=self.grown)
            return self._segments, self._path
        if self.fsm is not None:
            return None, None                # trial started, no plan yet
        now = time.monotonic()
        if now - self._t_preview > self.preview_period:
            self._t_preview = now
            start = self.pose if self.pose is not None else self.camera_pose
            goal = getattr(self.vision, "goal", None)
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

    def _draw_overlay(self, img):
        """FSM and filter state, on the camera image (full resolution)."""
        lines = []
        if self.fsm is None and self.world_map is not None and self.phase in ("place", "done"):
            if self._path is not None:
                lines.append(f"preview: path of {len(self._path) - 1} segments (grey: visibility graph)")
            elif getattr(self.vision, "goal", None) is None:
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
        h = img.shape[0]
        for k, text in enumerate(reversed(lines)):
            y = h - 25 - 38 * k
            cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2)

    def _compose(self, scene):
        """Status bar + scene + buttons, at the window resolution (sharp text)."""
        h, w = scene.shape[:2]
        img = np.zeros((TOP_H + h + BOTTOM_H, w, 3), np.uint8)
        img[:TOP_H], img[TOP_H + h:] = BAR_BG, BAR_BG
        img[TOP_H:TOP_H + h] = scene
        # --- status bar
        label, colour = PHASE_LABEL.get(self.phase, (self.phase, DIM))
        if self.phase == "running" and self.cmd is not None and self.cmd.state.name in ("LOCAL", "KIDNAPPING"):
            label = f"Running: {self.cmd.state.name.lower()}"
        if self.phase == "done" and self.trial_info.startswith("goal"):
            label, colour = "Goal reached", (90, 200, 90)
        elif self.phase == "done" and self.trial_info.startswith("error"):
            label, colour = "Error", (80, 80, 230)
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (10, 9), (26 + tw, TOP_H - 9), colour, -1)
        _text(img, label, (18, TOP_H - 16), 0.6, (20, 20, 20), 2)
        x = 40 + tw
        if self.trial:
            info = self.trial_info
            if self.phase == "running" and self._t_trial is not None:
                info = f"{time.monotonic() - self._t_trial:.0f} s"
                if self.fsm is not None:
                    info += f", {len(self.fsm.detected_obstacles)} obstacle(s) detected"
            _text(img, f"Trial {self.trial}" + (f"  -  {info}" if info else ""), (x, TOP_H - 16))
        cam = "camera ok" if getattr(self.vision, "arena", None) is not None else "camera: no arena"
        right = f"{cam}  |  {self.robot_status}"
        (rw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        _text(img, right, (w - rw - 12, TOP_H - 17), 0.5, (200, 200, 200))
        # --- buttons
        self._buttons = []
        y0, y1 = TOP_H + h + 10, TOP_H + h + 44
        bx = 12
        for action, name, key, _ in BUTTONS:
            if action == "start" and self.trial:
                name = "Retry"
            text = f"{name}  {key}"
            (bw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            on = self.allowed(action)
            cv2.rectangle(img, (bx, y0), (bx + bw + 24, y1), ACCENT if on else DIM, 1 if not on else 2)
            _text(img, text, (bx + 12, y1 - 11), 0.55, BAR_FG if on else DIM)
            self._buttons.append((action, bx, y0, bx + bw + 24, y1))
            bx += bw + 36
        box = "[x]" if self.keep_obstacles else "[ ]"
        text = f"{box} keep detected obstacles  K"
        (kw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        _text(img, text, (w - kw - 12, y1 - 11), 0.5, BAR_FG if self.allowed("keep") else DIM)
        self._buttons.append(("keep", w - kw - 16, y0, w - 8, y1))
        # --- instruction
        if self.message:
            _text(img, self.message, (12, TOP_H + h + BOTTOM_H - 10), 0.5, (200, 200, 200))
        return img
