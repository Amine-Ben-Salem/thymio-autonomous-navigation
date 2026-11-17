"""ArUco marker detection.

How the OpenCV detector works (for the report / Q&A):
  1. adaptive threshold of the grayscale image (local, so it copes with uneven light),
  2. find contours that are convex quadrilaterals -> marker candidates,
  3. remove the perspective of each candidate and read its 6x6 grid of cells
     (black border + 4x4 bits),
  4. look the bits up in the dictionary (all 4 rotations) -> ID and corner order,
  5. refine the corners to sub-pixel accuracy (cornerRefinementMethod).
The corners are returned in the marker's own order: top-left, top-right,
bottom-right, bottom-left (as printed), whatever its rotation in the image.
"""

import cv2
import numpy as np

from . import config


# Built once when the module loads (ArucoDetector exists from OpenCV 4.7).
_DICT = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICT))
_PARAMS = cv2.aruco.DetectorParameters()
_PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX  # step 5 above
_DETECTOR = cv2.aruco.ArucoDetector(_DICT, _PARAMS)


def detect(frame):
    """Return {id: (4, 2) float array of pixel corners}."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = _DETECTOR.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.ravel(), corners)}


def marker_image(marker_id, side_px):
    """Marker bitmap (0 = black, 255 = white), used for printing and synthetic tests."""
    return cv2.aruco.generateImageMarker(_DICT, marker_id, side_px)
