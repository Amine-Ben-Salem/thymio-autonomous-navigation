"""Camera capture in a background thread.

Why a thread: cv2.VideoCapture queues frames. If the main loop reads at 10 Hz
from a 30 fps camera, read() returns frames that are several hundred ms old.
The thread reads continuously and keeps only the newest frame, with an id and
its capture time (time.monotonic(), the clock the filter uses for dt), so
the pose is never computed on a stale image.

Opening on Windows (config.CAMERA_BACKEND). The default back-end there is Media Foundation
(MSMF), which can take tens of seconds to open a USB webcam, and every change of resolution
after the opening can restart the camera: main.py took 1 to 3 minutes to start (23 Nov). So:
  * OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0, the usual fix for the slow MSMF opening;
  * the resolution (and MJPG, needed by many webcams for 1080p at 30 fps) is given when the
    camera is opened, not changed afterwards;
  * camera.open_time_s says how long it took; webcam_check.py --camera N compares the back-ends.
"""

import os
import platform
import threading
import time

# Read by OpenCV when the camera is opened: must be set before.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402

from . import config  # noqa: E402

_BACKENDS = {"any": cv2.CAP_ANY, "msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW,
             "avfoundation": cv2.CAP_AVFOUNDATION, "v4l2": cv2.CAP_V4L2}


def _backend():
    name = getattr(config, "CAMERA_BACKEND", "auto")
    if name == "auto":
        # AVFoundation on a Mac (finds the iPhone via Continuity Camera), MSMF on Windows, default elsewhere.
        return {"Darwin": cv2.CAP_AVFOUNDATION, "Windows": cv2.CAP_MSMF}.get(platform.system(), cv2.CAP_ANY)
    return _BACKENDS[name]


def open_capture(index, width, height, backend=None, mjpg=None):
    """cv2.VideoCapture with the size (and MJPG) given at the opening. Returns (cap, seconds)."""
    backend = _backend() if backend is None else backend
    mjpg = getattr(config, "CAMERA_MJPG", True) if mjpg is None else mjpg
    params = []
    if mjpg:
        params += [cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")]
    params += [cv2.CAP_PROP_FRAME_WIDTH, int(width), cv2.CAP_PROP_FRAME_HEIGHT, int(height)]
    t0 = time.monotonic()
    try:
        cap = cv2.VideoCapture(index, backend, params)
    except (cv2.error, TypeError):            # older OpenCV without open parameters
        cap = cv2.VideoCapture(index, backend)
        if mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap, time.monotonic() - t0


class Camera:
    def __init__(self, index=config.CAMERA_INDEX, width=config.FRAME_W, height=config.FRAME_H):
        self.cap, self.open_time_s = open_capture(index, width, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}. Try another index (see list_cameras()).")
        self._lock = threading.Lock()
        self._frame, self._frame_id, self._t = None, -1, 0.0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            t = time.monotonic()  # same clock as the filter's dt
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame, self._frame_id, self._t = frame, self._frame_id + 1, t

    def latest(self):
        """(frame, frame_id, t_capture); frame is None until the first image arrives."""
        with self._lock:
            return self._frame, self._frame_id, self._t

    def wait_first_frame(self, timeout=5.0):
        t0 = time.monotonic()
        while self.latest()[0] is None:
            if time.monotonic() - t0 > timeout:
                raise RuntimeError("Camera opened but no frame received.")
            time.sleep(0.02)

    def close(self, wait=2.0):
        """Stop the capture. Releasing the camera can take seconds on Windows: it runs in a background
        thread, and we wait for it at most `wait` s (the operating system frees the camera when the
        program exits anyway)."""
        self._running = False
        self._thread.join(timeout=1.0)
        releaser = threading.Thread(target=self.cap.release, daemon=True)
        releaser.start()
        releaser.join(timeout=wait)


def list_cameras(max_index=5):
    """Indices that open, with their resolution (to find the iPhone)."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, _backend())
        if cap.isOpened():
            ok, f = cap.read()
            if ok:
                found.append((i, f.shape[1], f.shape[0]))
        cap.release()
    return found
