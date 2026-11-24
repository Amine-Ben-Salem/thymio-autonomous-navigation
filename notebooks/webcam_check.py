"""Webcam check before the arena set-up: real resolution and FPS, delay, and pose noise on a screen.

Run from the repository root, in the project environment, with nothing else using the webcam
(close the Windows Camera app, Teams, ...):

    python notebooks/webcam_check.py --list                         # camera indices
    python notebooks/webcam_check.py --camera 1                     # 1. resolution and real FPS of each mode
    python notebooks/webcam_check.py --camera 1 --latency           # 2. delay: point the webcam at this screen
    python notebooks/webcam_check.py --camera 1 --noise --ipad 193 123    # 3. pose noise, iPad test arena
    python notebooks/webcam_check.py --camera 1 --noise                   #    or on the arena of config.py
    python notebooks/webcam_check.py --camera 1 --accuracy                # 4. accuracy against a tape measure
    python notebooks/webcam_check.py --camera 1 --fov 1050                # 5. field of view (camera height in mm)

The arena is the one of src/vision/config.py; --arena W H overrides it (distances between the OUTER
corners of the corner markers, 0 -> 1 and 0 -> 3, measured with a tape).

1. Many USB webcams give 1920x1080 at 30 FPS only in the MJPG format; in the default (raw) format the
   USB bandwidth limits them to ~5-10 FPS, with older images. This tries the capture back-ends of the
   computer with and without MJPG, and measures what the webcam really delivers.
2. The capture time of an image (vision.t_capture) is taken when OpenCV receives it: the delay of the
   webcam itself (exposure, compression, USB) is not included. To measure it, the screen switches from
   black to white at a known time and we time when the webcam sees it. The result includes the delay of
   the screen (~10-30 ms), so the webcam's own delay is a bit smaller.
3. Either open notebooks/ipad_test_arena.html on a phone, tablet or second screen and pass the W H
   printed on the page (--ipad), or use the printed arena with the robot marker (on the robot or flat)
   inside. Nothing moves, so the spread of the poses is the noise of the vision (a first idea of R).
4. The noise of a still image is tiny; the real error of the vision is larger (lens distortion, arena
   measurements, printing). Put the goal marker (id 5, flat) at several places, measure with a tape the
   distances from its centre to the arena corners 0, 1 and 3 (OUTER corners of the corner markers), and
   compare with the vision. The rms error is the camera standard deviation to give to the filter (R).
5. HFOV_DEG (config.py) is only used to estimate the camera position for the height correction of the
   robot marker. The vision estimates the camera height from it; with the real height (lens to paper,
   tape measure) the field of view follows: tan(fov / 2) = tan(HFOV_DEG / 2) * estimated / real height.
   Exact for a camera looking roughly straight down; in the 1920x1080 mode used by the vision.
"""

import argparse
import os
import platform
import sys
import threading
import time

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")   # as src/vision/camera.py

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

W, H = 1920, 1080

if platform.system() == "Windows":
    BACKENDS = [("DSHOW (default)", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]
elif platform.system() == "Darwin":
    BACKENDS = [("default (as camera.py)", cv2.CAP_AVFOUNDATION)]
else:
    BACKENDS = [("default (as camera.py)", cv2.CAP_ANY), ("V4L2", cv2.CAP_V4L2)]


def open_camera(index, backend, mjpg, width=W, height=H):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return None
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))    # before the size
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def fourcc_name(cap):
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    name = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4))
    return name if name.isprintable() and name.strip() else "?"


def measure_fps(cap, seconds=3.0, warmup=1.0, clock=time.monotonic):
    """Read frames for `seconds` (after `warmup`): (width, height, fps, median and max frame interval [s])."""
    t0 = clock()
    while clock() - t0 < warmup:
        cap.read()
    times, shape = [], None
    t0 = clock()
    while clock() - t0 < seconds:
        ok, frame = cap.read()
        if ok:
            times.append(clock())
            shape = frame.shape
    if len(times) < 2:
        return None
    gaps = np.diff(times)
    return shape[1], shape[0], (len(times) - 1) / (times[-1] - times[0]), float(np.median(gaps)), float(gaps.max())


def check_modes(index):
    from src.vision.camera import open_capture     # same opening as the vision (size given at the opening)
    print(f"Camera {index}, asking for {W}x{H}. Each mode takes a few seconds.\n")
    print(f"{'back-end':24s} {'format asked':12s} {'open':>6s} {'got':>10s} {'format':>7s} {'FPS':>6s} "
          f"{'gap median':>11s} {'gap max':>8s}")
    results = []
    for name, backend in BACKENDS:
        for mjpg in (False, True):
            cap, t_open = open_capture(index, W, H, backend, mjpg)
            if not cap.isOpened():
                print(f"{name:24s} {'MJPG' if mjpg else 'default':12s} cannot open")
                continue
            try:
                r = measure_fps(cap)
                fmt = fourcc_name(cap)
            finally:
                cap.release()
            if r is None:
                print(f"{name:24s} {'MJPG' if mjpg else 'default':12s} no image")
                continue
            w, h, fps, gap_med, gap_max = r
            results.append((name, mjpg, w, h, fps, t_open))
            print(f"{name:24s} {'MJPG' if mjpg else 'default':12s} {t_open:5.1f}s {w:>4d}x{h:<5d} {fmt:>7s} "
                  f"{fps:6.1f} {1000 * gap_med:9.0f} ms {1000 * gap_max:6.0f} ms")
    full = [r for r in results if (r[2], r[3]) == (W, H)]
    print()
    if not full:
        print(f"No mode gives {W}x{H}. Tell Alexandre the resolution above (config.FRAME_W, FRAME_H).")
        return
    top_fps = max(r[4] for r in full)
    good = [r for r in full if r[4] >= 0.9 * top_fps]
    best = min(good, key=lambda r: r[5])             # full size, near the best fps: the fastest to open
    key = {"default": "auto", "MSMF": "msmf", "DSHOW": "dshow", "V4L2": "v4l2"}.get(best[0].split()[0], "auto")
    key = "auto" if "(default)" in best[0] else key
    print(f"Best: {best[0]}, {'MJPG' if best[1] else 'default format'}, {best[4]:.0f} FPS at {W}x{H}, "
          f"opens in {best[5]:.1f} s.")
    print(f'In src/vision/config.py: CAMERA_BACKEND = "{key}", CAMERA_MJPG = {best[1]}')


# ----------------------------------------------------------------------------- 2. delay
class BrightnessLogger:
    """Reads the camera in a thread and logs (receive time, mean brightness of the image centre)."""

    def __init__(self, cap):
        self.cap, self.samples, self.frame = cap, [], None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            t = time.monotonic()
            if not ok:
                time.sleep(0.005)
                continue
            h, w = frame.shape[:2]
            centre = frame[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
            self.samples.append((t, float(centre.mean())))
            self.frame = frame

    def stop(self):
        self._running = False
        self._thread.join(timeout=1.0)


def flash_delays(flash_times, samples, min_contrast=20.0, window=0.8):
    """Delay between each black -> white switch of the screen and the first image that sees it.
    samples: (time, brightness). The image 'sees' the flash when its brightness passes halfway between
    the dark level before the flash and the bright level after it. None if the contrast is too low
    (the webcam does not see the screen)."""
    s = np.asarray(samples, dtype=float).reshape(-1, 2)
    delays = []
    for tf in flash_times:
        before = s[(s[:, 0] > tf - 0.5) & (s[:, 0] <= tf), 1]
        after = s[(s[:, 0] > tf) & (s[:, 0] <= tf + window)]
        if len(before) == 0 or len(after) == 0:
            delays.append(None)
            continue
        dark, bright = np.median(before), after[:, 1].max()
        if bright - dark < min_contrast:
            delays.append(None)
            continue
        first = after[after[:, 1] > dark + 0.5 * (bright - dark)][0, 0]
        delays.append(first - tf)
    return delays


def check_latency(index, backend, mjpg, n_flashes=12):
    cap = open_camera(index, backend, mjpg)
    if cap is None:
        sys.exit(f"Cannot open camera {index}")
    logger = BrightnessLogger(cap)
    print("Point the webcam at this screen, close enough that the screen fills the middle of the image.")
    print("A full-screen window will flash black/white. Do not touch anything. Esc to stop.\n")
    win = "webcam delay test"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    black = np.zeros((480, 640, 3), np.uint8)
    white = np.full((480, 640, 3), 255, np.uint8)
    rng = np.random.default_rng()
    flash_times = []
    try:
        cv2.imshow(win, black)
        cv2.waitKey(1500)              # time to settle (auto-exposure)
        for _ in range(n_flashes):
            cv2.imshow(win, black)
            if cv2.waitKey(int(rng.uniform(1000, 1500))) == 27:
                break
            cv2.imshow(win, white)
            cv2.waitKey(1)             # the window is drawn here
            flash_times.append(time.monotonic())
            if cv2.waitKey(1000) == 27:
                break
    finally:
        cv2.destroyWindow(win)
        logger.stop()
        cap.release()

    delays = flash_delays(flash_times, logger.samples)
    ok = [d for d in delays if d is not None]
    print(f"{len(logger.samples)} images received, {len(ok)}/{len(delays)} flashes seen")
    if not ok:
        print("The webcam did not see the flashes: aim it at the screen (and check it is the right camera).")
        return
    ok = np.array(ok)
    print("delays [ms]:", " ".join(f"{1000 * d:.0f}" for d in ok))
    print(f"median {1000 * np.median(ok):.0f} ms  (min {1000 * ok.min():.0f}, max {1000 * ok.max():.0f})")
    print(f"\nThe screen itself adds ~10-30 ms: the webcam's own delay is about "
          f"{1000 * max(np.median(ok) - 0.02, 0):.0f} ms. That is the value for camera_extra_delay in"
          f" src/filtering/tracker.py (in seconds), to confirm on the robot.")


# ----------------------------------------------------------------------------- 3. pose noise
def check_noise(index, width_mm, height_mm, ipad=False, n_poses=200, timeout=60.0):
    from src.vision import Vision, config
    from src.vision.camera import Camera

    if ipad:
        config.use_ipad_test(width_mm, height_mm)
    elif width_mm is not None:
        config.use_arena(width_mm, height_mm)
    vision = Vision(Camera(index))
    print(f"Arena {config.ARENA_W_MM:.0f} x {config.ARENA_H_MM:.0f} mm. Waiting for the 4 corner markers...")
    vision.setup(timeout=20.0)
    print(f"Arena found. Do not touch the screen or the webcam: collecting {n_poses} poses.")
    poses, n_none, t0 = [], 0, time.monotonic()
    try:
        while len(poses) < n_poses and time.monotonic() - t0 < timeout:
            p = vision.get_robot_pose()
            if p is None:
                if vision.status["reason"] != "no new frame":
                    n_none += 1
                time.sleep(0.005)
                continue
            poses.append(p)
    finally:
        vision.close()
    if len(poses) < 10:
        sys.exit(f"Only {len(poses)} poses (last reason: {vision.status['reason']}). Is the robot marker visible?")
    p = np.array(poses)
    theta = np.unwrap(p[:, 2])
    fps = len(poses) / (time.monotonic() - t0)
    print(f"\n{len(poses)} poses in {time.monotonic() - t0:.1f} s ({fps:.0f} per s), {n_none} frames without pose")
    print(f"mean pose: x {p[:, 0].mean():.1f} mm, y {p[:, 1].mean():.1f} mm, theta {np.degrees(theta.mean()):.1f} deg")
    print(f"std: x {p[:, 0].std():.2f} mm, y {p[:, 1].std():.2f} mm, theta {np.degrees(theta.std()):.2f} deg")
    print("(only a first idea of R: measure it again on the final arena, at several places)")


# ----------------------------------------------------------------------------- 4. accuracy
def position_from_distances(d0, d1, d3, width_mm, height_mm):
    """Position of a point from its distances to the arena corners 0 (0, 0), 1 (W, 0) and 3 (0, H).
    From d0² = x² + y² and d1² = (x - W)² + y²: x = (d0² - d1² + W²) / 2W, and the same for y with d3."""
    x = (d0 ** 2 - d1 ** 2 + width_mm ** 2) / (2 * width_mm)
    y = (d0 ** 2 - d3 ** 2 + height_mm ** 2) / (2 * height_mm)
    return x, y


def mean_goal(vision, n_frames=30, timeout=10.0):
    """Mean goal position over n_frames new images where the goal marker is seen. None if never seen."""
    from src.vision import config
    pts, last_t, t0 = [], None, time.monotonic()
    while len(pts) < n_frames and time.monotonic() - t0 < timeout:
        vision.get_goal()
        if vision.t_capture != last_t and config.GOAL_ID in vision.detections and vision.goal is not None:
            pts.append(vision.goal)
            last_t = vision.t_capture
        time.sleep(0.005)
    return np.mean(pts, axis=0) if pts else None


def check_accuracy(index, width_mm=None, height_mm=None):
    from src.vision import Vision, config
    from src.vision.camera import Camera

    if width_mm is not None:
        config.use_arena(width_mm, height_mm)
    width_mm, height_mm = config.ARENA_W_MM, config.ARENA_H_MM
    vision = Vision(Camera(index))
    print(f"Arena {width_mm:.0f} x {height_mm:.0f} mm. Waiting for the 4 corner markers...")
    vision.setup(timeout=20.0)
    print("Arena found.\n"
          "For each point: put the GOAL marker (id 5) flat on the paper, then measure with a tape the distances\n"
          "from its centre to the arena corners 0, 1 and 3 (the OUTER corner of each corner marker), in mm.\n"
          "6 to 8 points spread over the arena (middle, near each corner, near the edges). 'q' to finish.\n")
    errors = []
    try:
        while True:
            if input(f"Point {len(errors) + 1}: goal marker placed? Enter (or 'q' to finish) ").strip().lower() == "q":
                break
            seen = mean_goal(vision)
            if seen is None:
                print("  goal marker not seen, move it or check the light")
                continue
            print(f"  vision: x {seen[0]:.1f} mm, y {seen[1]:.1f} mm")
            try:
                d0, d1, d3 = (float(input(f"  distance to marker {i} [mm]: ").replace(",", ".")) for i in (0, 1, 3))
            except ValueError:
                print("  point discarded")
                continue
            x, y = position_from_distances(d0, d1, d3, width_mm, height_mm)
            errors.append((seen[0] - x, seen[1] - y))
            print(f"  tape:   x {x:.1f} mm, y {y:.1f} mm   -> error x {errors[-1][0]:+.1f}, y {errors[-1][1]:+.1f} mm")
    finally:
        vision.close()
    if len(errors) < 3:
        print("Not enough points for a result (at least 3, better 6-8).")
        return
    e = np.array(errors)
    rms = np.sqrt((e ** 2).mean(axis=0))
    print(f"\n{len(e)} points. mean error (bias): x {e[:, 0].mean():+.1f} mm, y {e[:, 1].mean():+.1f} mm")
    print(f"rms error: x {rms[0]:.1f} mm, y {rms[1]:.1f} mm   (max {np.hypot(e[:, 0], e[:, 1]).max():.1f} mm)")
    print("The tape itself is good to ~1-2 mm. Camera std for the filter (R): about "
          f"{max(rms.max(), 2.0):.0f} mm on x and y.")


# ----------------------------------------------------------------------------- 5. field of view
def fov_from_height(estimated_mm, real_mm, assumed_deg):
    """Horizontal field of view [deg] for which the estimated camera height equals the real one."""
    return float(2 * np.degrees(np.arctan(np.tan(np.radians(assumed_deg) / 2) * estimated_mm / real_mm)))


def check_fov(index, real_height_mm, width_mm=None, height_mm=None):
    from src.vision import Vision, config
    from src.vision.camera import Camera

    if width_mm is not None:
        config.use_arena(width_mm, height_mm)
    vision = Vision(Camera(index))
    print("Waiting for the 4 corner markers...")
    try:
        vision.setup(timeout=20.0)
        estimated = float(vision.arena.camera_centre[2])
    finally:
        vision.close()
    fov = fov_from_height(estimated, real_height_mm, config.HFOV_DEG)
    print(f"Camera height: estimated {estimated:.0f} mm with HFOV_DEG = {config.HFOV_DEG:.1f}, "
          f"real {real_height_mm:.0f} mm")
    print(f"-> horizontal field of view {fov:.1f} deg: set HFOV_DEG = {fov:.1f} in src/vision/config.py")


def main():
    from src.vision import config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list the cameras and exit")
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="default: CAMERA_INDEX of config.py")
    ap.add_argument("--latency", action="store_true", help="delay test (webcam pointed at this screen)")
    ap.add_argument("--backend", choices=[b[0].split()[0] for b in BACKENDS], default=BACKENDS[0][0].split()[0],
                    help="back-end for --latency (default: as camera.py)")
    ap.add_argument("--mjpg", action="store_true", help="ask for MJPG in --latency")
    ap.add_argument("--noise", action="store_true", help="pose noise (arena of config.py, --arena or --ipad)")
    ap.add_argument("--accuracy", action="store_true", help="vision vs tape measure (arena of config.py or --arena)")
    ap.add_argument("--fov", type=float, metavar="HEIGHT_MM",
                    help="field of view, from the real height of the camera lens above the paper, in mm")
    arena = ap.add_mutually_exclusive_group()
    arena.add_argument("--ipad", nargs=2, type=float, metavar=("W", "H"),
                       help="iPad test arena on a screen, W H as printed on the page")
    arena.add_argument("--arena", nargs=2, type=float, metavar=("W", "H"),
                       help="arena size if not the one of config.py: measured distances between the OUTER "
                            "corners of the corner markers, 0 -> 1 and 0 -> 3, in mm")
    args = ap.parse_args()
    if args.ipad and (args.accuracy or args.fov):
        ap.error("--ipad only works with --noise")
    arena = args.arena or (None, None)

    if args.list:
        from src.vision.camera import list_cameras
        for i, w, h in list_cameras():
            print(f"camera {i}: {w}x{h}")
        return
    if args.latency:
        backend = next(b for name, b in BACKENDS if name.split()[0] == args.backend)
        check_latency(args.camera, backend, args.mjpg)
    elif args.accuracy:
        check_accuracy(args.camera, *arena)
    elif args.fov:
        check_fov(args.camera, args.fov, *arena)
    elif args.noise:
        check_noise(args.camera, *(args.ipad or arena), ipad=bool(args.ipad))
    else:
        check_modes(args.camera)


if __name__ == "__main__":
    main()
