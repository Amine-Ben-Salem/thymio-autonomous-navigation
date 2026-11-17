"""Camera capture in a background thread.

Why a thread: cv2.VideoCapture queues frames. If the main loop reads at 10 Hz
from a 30 fps camera, read() returns frames that are several hundred ms old.
The thread reads continuously and keeps only the newest frame, with an id and
its capture time (time.monotonic(), the clock the filter uses for dt), so
the pose is never computed on a stale image.
"""

import platform
import threading
import time

import cv2

from . import config

# AVFoundation on a Mac (finds the iPhone via Continuity Camera), default elsewhere.
_BACKEND = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY


class Camera:
    def __init__(self, index=config.CAMERA_INDEX, width=config.FRAME_W, height=config.FRAME_H):
        self.cap = cv2.VideoCapture(index, _BACKEND)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}. Try another index (see list_cameras()).")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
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

    def close(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


def list_cameras(max_index=5):
    """Indices that open, with their resolution (to find the iPhone)."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, _BACKEND)
        if cap.isOpened():
            ok, f = cap.read()
            if ok:
                found.append((i, f.shape[1], f.shape[0]))
        cap.release()
    return found
