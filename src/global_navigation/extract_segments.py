import cv2
import numpy as np
import math

def extract_segments(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Detect red nodes
    red_mask = cv2.inRange(hsv, (0, 130, 130), (10, 255, 255))

    count, _, stats, centers = cv2.connectedComponentsWithStats(red_mask)

    points = [
        tuple(map(int, np.round(centers[i])))
        for i in range(1, count)
        if 90 <= stats[i, cv2.CC_STAT_AREA] <= 650
        and stats[i, cv2.CC_STAT_WIDTH] < 40
        and stats[i, cv2.CC_STAT_HEIGHT] < 40
    ]

    # Detect start (green) and goal (yellow)
    def detect_point(lower, upper):
        mask = cv2.inRange(hsv, lower, upper)
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask)

        candidates = [
            (stats[i, cv2.CC_STAT_AREA], centers[i])
            for i in range(1, count)
            if stats[i, cv2.CC_STAT_AREA] > 80
        ]

        if not candidates:
            raise ValueError("Start or goal not detected")

        return tuple(map(int, np.round(max(candidates)[1])))

    S = detect_point((35, 100, 90), (85, 255, 255))
    G = detect_point((20, 70, 90), (40, 255, 255))

    points.extend([S, G])

    # Detect cyan lines
    cyan_mask = cv2.inRange(hsv, (78, 40, 45), (105, 255, 255))
    cyan_mask = cv2.dilate(cyan_mask, np.ones((5, 5), np.uint8))

    segments = []

    for i, A in enumerate(points):
        for B in points[i + 1:]:

            distance = math.dist(A, B)

            if distance < 10:
                continue

            # Sample pixels along segment AB
            n = max(2, int(1.6 * distance))
            t = np.linspace(0.06, 0.94, n)

            x = np.rint(A[0] + t * (B[0] - A[0])).astype(int)
            y = np.rint(A[1] + t * (B[1] - A[1])).astype(int)

            x = np.clip(x, 0, image.shape[1] - 1)
            y = np.clip(y, 0, image.shape[0] - 1)

            # Check whether AB is already drawn in cyan
            line_ratio = np.mean(cyan_mask[y, x] > 0)

            if line_ratio >= 0.85:
                segments.append((A, B))

    return segments, S, G