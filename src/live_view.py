"""Live window of main.py: camera image with the map, the visibility graph, the path and the poses, a status
bar on top, the buttons of the session at the bottom (mouse or keyboard), and on the right the panel of the
filter (src/filter_panel.py: map seen from above, filter pose and its uncertainty, odometry alone).

    view = LiveView(vision)
    view_task = asyncio.create_task(view.run())   # refreshes the window while main() waits or works
    view.phase = "map"                            # which buttons are offered (see BUTTONS)
    action = await view.wait_action()             # "map", "start", "stop" or "quit"
    view.set_map(world_map)                       # map of the camera
    view.start_trial(fsm, n)                      # its path is drawn ...
    view.set_state(pose, camera_pose, tracker, cmd)   # ... and the poses, at every iteration
    action = view.poll_action()                   # during a trial: None, "stop" or "quit"
    view.end_trial(summary)
    view.close()

Buttons (key): Build map (M), Start / Retry (Space or R), Stop (S), Quit (Q or Esc).

What is drawn on the camera image:
- the arena, the markers, the obstacles (red) and the obstacles grown by the robot clearance (orange);
- the visibility graph (thin grey lines) and the shortest path (green). Before a trial starts, they are a
  preview from the robot to the goal, recomputed a few times per second while the robot and the goal are
  placed. During a trial, the FSM's own path is drawn, with the graph it was planned on;
- the camera pose (green) and the filter pose with its 2-sigma ellipse (orange);
- the state of the FSM and of the filter.
The panel of the filter shows the last trial until the next one starts.
"""

import asyncio
import time
from collections import deque

import cv2
import numpy as np

from .filter_panel import FilterPanel, _pt, draw_estimate, draw_pose
from .global_navigation import global_path_find
from .vision import Map, grow_obstacles, visibility_graph
from .vision.draw import draw

# Colours (BGR, as OpenCV)
# - on the camera image: camera pose, filter pose, visibility graph, text
GREEN, GREY, WHITE, BLACK = (0, 200, 0), (190, 190, 190), (255, 255, 255), (0, 0, 0)   # filter: filter_panel.ORANGE
# - on the bars: background, text, disabled button, enabled button, secondary text, text of the phase label
BAR_BG, BAR_FG, DIM, ACCENT = (40, 40, 40), (235, 235, 235), (110, 110, 110), (255, 170, 60)
SOFT, LABEL_FG = (200, 200, 200), (20, 20, 20)
GOOD, BAD = (90, 200, 90), (80, 80, 230)       # phase label: ready / running / goal reached, error
FONT = cv2.FONT_HERSHEY_SIMPLEX

# (action, label, key shown, keys)
BUTTONS = [("map", "Build map", "M", (ord("m"),)),
           ("start", "Start", "Space", (ord(" "), ord("r"))),
           ("stop", "Stop", "S", (ord("s"),)),
           ("quit", "Quit", "Q", (ord("q"), 27))]
# Actions offered in each phase of the session (main.py)
PHASES = {"connecting": {"quit"},
          "map": {"map", "quit"},
          "place": {"map", "start", "quit"},
          "running": {"stop", "quit"},
          "done": {"map", "start", "quit"}}
PHASE_LABEL = {"connecting": ("Connecting", DIM), "map": ("Build the map", ACCENT),
               "place": ("Ready", GOOD), "running": ("Running", GOOD),
               "done": ("Stopped", ACCENT)}
TOP_H, BOTTOM_H = 44, 76       # heights of the status bar and of the button bar, window pixels
PANEL_W = 440                  # width of the panel of the filter, window pixels
MAX_SCALE = 0.6                # camera image at most 0.6 x 1920 x 1080 in the window
SCREEN_MARGIN = (40, 60)       # left free on the screen for the window borders (w, h), screen pixels
PERIOD = 1 / 15                # s between two images of the window (the webcam gives 25 per second)
MIN_PAUSE = 0.01               # s left at least to the main loop between two images


def _text(img, text, org, scale=0.55, colour=BAR_FG, thick=1):
    cv2.putText(img, text, org, FONT, scale, colour, thick, cv2.LINE_AA)


def screen_size():
    """(w, h) of the screen a window can use, in the pixels windows are sized in (with the scaling of the
    screen set in Windows, e.g. 1536 x 889 for 3840 x 2400 at 250 %, taskbar excluded); None if unknown."""
    try:
        import ctypes
        user32 = ctypes.windll.user32                                   # Windows only
        return user32.GetSystemMetrics(16), user32.GetSystemMetrics(17)  # SM_CXFULLSCREEN, SM_CYFULLSCREEN
    except (AttributeError, OSError):
        pass
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight() - 80  # menu bar, dock
        root.destroy()
        return size
    except Exception:
        return None


def fit_scale(screen, panel_w=PANEL_W, max_scale=MAX_SCALE):
    """Scale of the 1920 x 1080 camera image such that the whole window (bars, image, panel) fits on the
    screen, at most max_scale."""
    if screen is None:
        return max_scale
    w = (screen[0] - SCREEN_MARGIN[0] - panel_w) / 1920
    h = (screen[1] - SCREEN_MARGIN[1] - TOP_H - BOTTOM_H) / 1080
    return max(0.25, min(max_scale, w, h))


class LiveView:
    def __init__(self, vision, window="G17 robot", scale=None, planner="A*", period=PERIOD, preview_period=0.5,
                 show=True, panel=True):
        """scale: of the camera image in the window; None: as large as fits on the screen, at most MAX_SCALE.
        panel: draw the panel of the filter on the right of the camera image."""
        self._screen = screen_size() if show else None
        if scale is None:
            scale = fit_scale(self._screen, PANEL_W if panel else 0) if show else MAX_SCALE
        self.vision, self.window, self.scale, self.planner = vision, window, scale, planner
        self.period, self.preview_period, self.show = period, preview_period, show
        self.world_map = None        # vision.build_map()
        self.grown = None            # grown obstacles
        self.detected = []           # extra obstacles given to set_map (main.py gives none: the map never changes)
        self.fsm = None              # RobotFSM of the current trial: its path is drawn
        self.message = ""            # instruction of the current step (bottom line)
        self.phase = "connecting"    # see PHASES
        self.trial = 0               # number of the current / last trial
        self.trial_info = ""         # summary of the last trial given by main.py, e.g. "goal, 42 s, ..."
        self.robot_status = "Thymio: connecting"
        # Always False: the K switch (keep the obstacles detected while avoiding) is gone, the map never changes.
        # Still read by main.py, until main.py is cleaned too.
        self.keep_obstacles = False
        self.quit = False            # Quit asked (button or key)
        self.pose = self.camera_pose = self.tracker = self.cmd = None
        self._segments = self._path = self._nav = None
        self._t_preview = 0.0
        self._t_trial = None
        self._closed = False
        self._actions = deque()
        self._buttons = []           # (action, x0, y0, x1, y1) in window pixels, for the mouse
        self.last_image = None       # last image shown (tests, screenshots)
        self.panel = FilterPanel() if panel else None
        self._sized = False          # window set to the size of the image (first image only)
        if show:
            # Resizable (maximise, drag the border): the image is scaled to the window, and OpenCV gives the
            # mouse callback the pixels of the image, so the buttons still work
            cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.setMouseCallback(window, self._on_mouse)

    # ------------------------------------------------------------------ session
    def set_map(self, world_map, detected=()):
        """Map of the vision, plus `detected` obstacles if any (planned around like the others)."""
        self.world_map, self.detected = world_map, [np.asarray(p, dtype=float) for p in detected]
        full = Map(world_map.width_mm, world_map.height_mm, list(world_map.obstacles) + self.detected)
        self.grown = grow_obstacles(full)
        self._nav = None
        self._t_preview = 0.0

    def start_trial(self, fsm, number):
        self.fsm, self.trial, self.trial_info = fsm, number, ""
        self.phase, self.message = "running", ""
        self._t_trial = time.monotonic()
        if self.panel is not None:
            self.panel.clear()                   # the previous trial stays on the panel until now

    def end_trial(self, summary):
        self.trial_info = summary
        self.fsm, self.tracker, self.cmd, self.pose = None, None, None, None
        self.phase, self._t_trial, self._nav = "done", None, None

    def set_state(self, pose=None, camera_pose=None, tracker=None, cmd=None):
        """Called by the main loop at every iteration of a trial."""
        self.pose, self.tracker, self.cmd = pose, tracker, cmd
        if camera_pose is not None:
            self.camera_pose = camera_pose
        if self.panel is not None:
            self.panel.record(tracker)

    # ------------------------------------------------------------------ actions (buttons, keys)
    def allowed(self, action):
        return action in PHASES.get(self.phase, set())

    def push(self, action):
        """An action asked by a button or a key (or a test). Ignored when the phase does not offer it."""
        if action == "quit":
            self.quit = True
        if self.allowed(action):
            self._actions.append(action)

    def poll_action(self):
        """Next action asked, or None."""
        return self._actions.popleft() if self._actions else None

    async def wait_action(self):
        while not self._actions:
            await asyncio.sleep(0.03)
        return self._actions.popleft()

    def _on_key(self, key):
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
            t0 = time.monotonic()
            self.refresh()
            # One image every `period` s: the time of the drawing is part of it (at least MIN_PAUSE s left
            # to the main loop, which runs in the same thread)
            await asyncio.sleep(max(MIN_PAUSE, self.period - (time.monotonic() - t0)))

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
        frame = getattr(self.vision, "frame", None)
        if self.tracker is not None:
            # During a trial the main loop analyses the images (markers, poses) at its own rate; the window
            # shows the newest image of the camera without analysing it again, so that the video stays fluid
            # and the main loop keeps the time (the poses drawn are those of the last iteration).
            latest = getattr(getattr(self.vision, "source", None), "latest", None)
            newest = latest()[0] if latest is not None else None
            if newest is not None:
                frame = newest
        if frame is None:
            scene = np.empty((int(1080 * self.scale), int(1920 * self.scale), 3), np.uint8)
            scene[:] = 30
        else:
            scene = cv2.resize(self._scene(frame), None, fx=self.scale, fy=self.scale)
        img = self._compose(scene)
        self.last_image = img
        if self.show:
            if not self._sized:
                cv2.resizeWindow(self.window, img.shape[1], img.shape[0])
                if self._screen is not None:     # OpenCV may open it partly off the screen: centre it
                    x = max(0, (self._screen[0] - img.shape[1] - SCREEN_MARGIN[0] // 2) // 2)
                    cv2.moveWindow(self.window, x, 0)
                self._sized = True
            cv2.imshow(self.window, img)
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                self._on_key(key)

    def _scene(self, frame):
        segments, path = self._graph()
        arena = self.vision.arena
        base = frame.copy() if arena is not None and segments else frame    # draw() copies it anyway
        if arena is not None and segments:
            for a, b in segments:
                p, q = arena.to_image([a, b])
                cv2.line(base, _pt(p), _pt(q), GREY, 1, cv2.LINE_AA)
        img = draw(base, self.vision, None, self.world_map, self.grown, path)
        if arena is not None:
            if self.camera_pose is not None:
                draw_pose(img, arena, self.camera_pose, GREEN)
            if self.tracker is not None and self.tracker.initialized:
                draw_estimate(img, arena, self.tracker.pose, self.tracker.P)
        self._draw_overlay(img)
        return img

    def _graph(self):
        """(segments, path) to draw: the FSM's plan during a trial, else a preview from the robot to the goal."""
        if self.world_map is None:
            return None, None
        nav = getattr(self.fsm, "global_nav", None) if self.fsm is not None else None
        if nav is not None and nav.path is not None:
            if nav.path is not self._path:
                self._path = nav.path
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
        for k, text in enumerate(reversed(lines)):        # white on a black outline: readable on any image
            y = h - 25 - 38 * k
            cv2.putText(img, text, (20, y), FONT, 0.9, BLACK, 4)
            cv2.putText(img, text, (20, y), FONT, 0.9, WHITE, 2)

    def _compose(self, scene):
        """Status bar + scene and panel of the filter + buttons and instruction, at the window resolution
        (sharp text)."""
        h, w = scene.shape[:2]
        pw = PANEL_W if self.panel is not None else 0
        img = np.zeros((TOP_H + h + BOTTOM_H, w + pw, 3), np.uint8)
        img[:TOP_H], img[TOP_H + h:] = BAR_BG, BAR_BG
        img[TOP_H:TOP_H + h, :w] = scene
        if self.panel is not None:
            img[TOP_H:TOP_H + h, w:] = self.panel.draw(pw, h, self.world_map, self.grown, self._path)
        self._draw_status_bar(img)
        self._draw_buttons(img, TOP_H + h)
        return img

    def _phase_label(self):
        """(text, colour) of the coloured label on the left of the status bar."""
        label, colour = PHASE_LABEL.get(self.phase, (self.phase, DIM))
        if self.phase == "running" and self.cmd is not None and self.cmd.state.name in ("GLOBAL", "LOCAL",
                                                                                          "KIDNAPPING"):
            label = f"Running: {self.cmd.state.name.lower()}"
        if self.phase == "done" and self.trial_info.startswith("goal"):
            label, colour = "Goal reached", GOOD
        elif self.phase == "done" and self.trial_info.startswith("error"):
            label, colour = "Error", BAD
        return label, colour

    def _draw_status_bar(self, img):
        """Top bar: phase label, trial number and time (or summary), camera and Thymio status."""
        w = img.shape[1]
        label, colour = self._phase_label()
        (tw, _), _ = cv2.getTextSize(label, FONT, 0.6, 2)
        cv2.rectangle(img, (10, 9), (26 + tw, TOP_H - 9), colour, -1)
        _text(img, label, (18, TOP_H - 16), 0.6, LABEL_FG, 2)
        if self.trial:
            info = self.trial_info
            if self.phase == "running" and self._t_trial is not None:
                info = f"{time.monotonic() - self._t_trial:.0f} s"
            _text(img, f"Trial {self.trial}" + (f"  -  {info}" if info else ""), (40 + tw, TOP_H - 16))
        cam = "camera ok" if getattr(self.vision, "arena", None) is not None else "camera: no arena"
        right = f"{cam}  |  {self.robot_status}"
        (rw, _), _ = cv2.getTextSize(right, FONT, 0.5, 1)
        _text(img, right, (w - rw - 12, TOP_H - 17), 0.5, SOFT)

    def _draw_buttons(self, img, top):
        """Bottom bar from row `top`: the buttons (remembered for the mouse) and the instruction."""
        self._buttons = []
        y0, y1 = top + 10, top + 44
        bx = 12
        for action, name, key, _ in BUTTONS:
            if action == "start" and self.trial:
                name = "Retry"
            text = f"{name}  {key}"
            (bw, _), _ = cv2.getTextSize(text, FONT, 0.55, 1)
            on = self.allowed(action)
            cv2.rectangle(img, (bx, y0), (bx + bw + 24, y1), ACCENT if on else DIM, 2 if on else 1)
            _text(img, text, (bx + 12, y1 - 11), 0.55, BAR_FG if on else DIM)
            self._buttons.append((action, bx, y0, bx + bw + 24, y1))
            bx += bw + 36
        if self.message:
            _text(img, self.message, (12, top + BOTTOM_H - 10), 0.5, SOFT)
