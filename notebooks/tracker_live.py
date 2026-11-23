"""Live test of the pose filter: Thymio + webcam + PoseTracker, drawn on the camera image.

    python notebooks/tracker_live.py                      # arena and camera of src/vision/config.py
    python notebooks/tracker_live.py --arena 1238 572     # arena measured with a tape, if it differs

Drive the robot with the keyboard (click on the image window first):
    w / s       forward / backward              a / d    turn on the spot, left / right
    x or space  stop                            h        hide the camera from the filter (on / off)
    c           clear the trail                 q        quit (stops the robot, saves the log)

On the image:
    green       camera pose. It is always measured, also when hidden from the filter (h): it is then the
                reference to see how far the filter drifts on odometry alone.
    orange      filter pose, its 2-sigma ellipse (x, y) and its trail.
    text        last event of the filter, its standard deviations, the age of the camera image, and the
                gap filter - camera.

Every iteration is saved to data/tracker_logs/run_<date>_<time>.csv for the report.

Tests to do (see the report section on filtering):
    1. still robot: the ellipse stays small, the gap filter - camera stays ~0;
    2. spin on the spot (a): the camera pose should stay on one point (marker centred over the axle);
    3. drive, press h, drive a square, press h again: the ellipse grows, the filter drifts a little,
       then jumps back to the camera and the ellipse shrinks;
    4. lift the robot and put it somewhere else: event "reset" after a few frames.
"""

import argparse
import csv
import datetime
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.filtering import PoseTracker, load_calibration  # noqa: E402
from src.filtering.ekf import DEFAULT_CAMERA_STD  # noqa: E402
from src.filtering.odometry import wrap_angle  # noqa: E402
from src.vision import Vision, config  # noqa: E402
from src.vision.camera import Camera  # noqa: E402
from src.vision.draw import draw  # noqa: E402

SPEED, TURN = 100, 60            # Thymio units
KEYS = {ord("w"): (SPEED, SPEED), ord("s"): (-SPEED, -SPEED), ord("a"): (-TURN, TURN),
        ord("d"): (TURN, -TURN), ord("x"): (0, 0), ord(" "): (0, 0)}
GREEN, ORANGE, WHITE = (0, 200, 0), (0, 140, 255), (255, 255, 255)
LOG_FIELDS = ["t", "speed_left", "speed_right", "target_left", "target_right", "camera_hidden",
              "cam_x", "cam_y", "cam_theta", "cam_t_capture", "est_x", "est_y", "est_theta",
              "std_x", "std_y", "std_theta", "event", "camera_age"]


def ellipse_points(mean_xy, cov_xy, n_sigma=2.0, n=48):
    """Points (mm) of the n-sigma ellipse of a 2x2 covariance."""
    vals, vecs = np.linalg.eigh(cov_xy)
    a = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(a), np.sin(a)])
    return (vecs @ (n_sigma * np.sqrt(np.clip(vals, 0, None))[:, None] * circle)).T + np.asarray(mean_xy)


def _pt(p):
    return tuple(int(round(v)) for v in p)


def draw_pose(img, arena, pose, colour, length=60.0):
    x, y, th = pose
    a, b = arena.to_image([(x, y), (x + length * np.cos(th), y + length * np.sin(th))])
    cv2.circle(img, _pt(a), 6, colour, -1)
    cv2.arrowedLine(img, _pt(a), _pt(b), colour, 3, tipLength=0.3)


def overlay(img, arena, tracker, cam_pose, hidden, trail):
    """Draw the camera pose, the filter pose with its ellipse and trail, and the status text."""
    if arena is not None:
        if len(trail) >= 2:
            cv2.polylines(img, [np.round(arena.to_image(np.array(trail))).astype(np.int32)], False, ORANGE, 2)
        if cam_pose is not None:
            draw_pose(img, arena, cam_pose, GREEN)
        if tracker.initialized:
            pts = ellipse_points(tracker.pose[:2], tracker.P[:2, :2])
            cv2.polylines(img, [np.round(arena.to_image(pts)).astype(np.int32)], True, ORANGE, 2)
            draw_pose(img, arena, tracker.pose, ORANGE)

    lines = ["CAMERA HIDDEN FROM THE FILTER (h)" if hidden else "camera used by the filter (h to hide)"]
    if tracker.initialized:
        s = tracker.std
        lines.append(f"filter: {tracker.last_event:10s} sigma x {s[0]:5.1f} mm  y {s[1]:5.1f} mm  "
                     f"theta {np.degrees(s[2]):4.1f} deg")
        if cam_pose is not None:
            gap = np.asarray(tracker.pose) - np.asarray(cam_pose)
            lines.append(f"filter - camera: {np.hypot(gap[0], gap[1]):5.1f} mm  "
                         f"{np.degrees(wrap_angle(gap[2])):+5.1f} deg")
        age = None if hidden else tracker.last_camera_age     # last value is stale while hidden
        lines.append(f"camera image age {1000 * age:.0f} ms (+{1000 * tracker.camera_extra_delay:.0f} ms webcam)"
                     if age is not None else "camera image age -")
    else:
        lines.append("waiting for the camera to see the robot")
    lines.append("w/s forward/back  a/d turn  x stop  h hide camera  c clear trail  q quit")
    h = img.shape[0]
    for k, text in enumerate(reversed(lines)):
        y = h - 25 - 38 * k
        cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2)
    return img


async def run(client, args):
    calib = load_calibration(robot=args.robot)
    node = await client.wait_for_node()
    await node.lock()
    await node.wait_for_variables({"motor.left.speed", "motor.right.speed"})
    print("Connected to:", node.props["name"])
    if node.props["name"] != calib.thymio_name:
        print(f"Warning: the calibration of '{args.robot}' was measured on '{calib.thymio_name}'.")

    async def set_motors(left, right):
        await node.set_variables({"motor.left.target": [int(left)], "motor.right.target": [int(right)]})

    if args.arena:
        config.use_arena(*args.arena)
    vision = Vision(Camera(args.camera))
    tracker_kwargs = {"camera_std": (args.camera_std[0], args.camera_std[0], np.radians(args.camera_std[1]))}
    if args.camera_delay is not None:
        tracker_kwargs["camera_extra_delay"] = args.camera_delay
    tracker = PoseTracker(calib, **tracker_kwargs)

    os.makedirs(args.log_dir, exist_ok=True)
    log_path = os.path.join(args.log_dir, f"run_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv")
    rows, trail = [], []
    hidden, target, last_cam = False, (0, 0), None
    window = "tracker"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)    # sharp image at --scale, like vision_live.py
    try:
        print("Waiting for the 4 corner markers...")
        vision.setup(timeout=20.0)
        print("Arena found. Click on the image window, then drive with w/a/s/d.")
        while True:
            await client.sleep(0.01)
            cam = vision.get_robot_pose()
            t_cam = vision.t_capture
            left, right = node.v.motor.left.speed, node.v.motor.right.speed
            t = time.monotonic()
            pose = tracker.update(left, right, None if hidden else cam, t=t, t_camera=t_cam)
            if cam is not None:
                last_cam = cam
            if pose is not None:
                trail.append(tuple(pose[:2]))
                trail = trail[-600:]
            std = tracker.std if tracker.initialized else (None, None, None)
            rows.append([t, left, right, target[0], target[1], int(hidden),
                         *(cam if cam is not None else (None, None, None)), t_cam if cam is not None else None,
                         *(pose if pose is not None else (None, None, None)), *std, tracker.last_event,
                         tracker.last_camera_age])

            if vision.frame is not None:
                img = draw(vision.frame, vision)
                overlay(img, vision.arena, tracker, last_cam, hidden, trail)
                cv2.imshow(window, cv2.resize(img, None, fx=args.scale, fy=args.scale))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("h"):
                hidden = not hidden
                print("camera hidden from the filter" if hidden else "camera used again")
            if key == ord("c"):
                trail = []
            if key in KEYS and KEYS[key] != target:
                target = KEYS[key]
                await set_motors(*target)
    finally:
        await set_motors(0, 0)
        await node.unlock()
        vision.close()
        cv2.destroyAllWindows()
        with open(log_path, "w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(LOG_FIELDS)
            writer.writerows(rows)
        print(f"{len(rows)} iterations saved to {os.path.abspath(log_path)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    ap.add_argument("--arena", nargs=2, type=float, metavar=("W", "H"),
                    help="arena size if not the one of src/vision/config.py: distances between the OUTER corners of "
                         "the corner markers, 0 -> 1 and 0 -> 3, in mm")
    ap.add_argument("--robot", default="baptiste", help="calibration folder data/calibration/robot_<name>")
    ap.add_argument("--camera-std", nargs=2, type=float, metavar=("MM", "DEG"),
                    default=(DEFAULT_CAMERA_STD[0], np.degrees(DEFAULT_CAMERA_STD[2])),
                    help="standard deviation of the camera pose (R): position in mm, angle in deg")
    ap.add_argument("--camera-delay", type=float, default=None,
                    help="webcam delay before t_capture in s (default: CAMERA_EXTRA_DELAY of tracker.py)")
    ap.add_argument("--scale", type=float, default=0.6, help="display scale of the image")
    ap.add_argument("--log-dir", default=os.path.join(os.path.dirname(__file__), "..", "data", "tracker_logs"))
    args = ap.parse_args()

    from tdmclient import ClientAsync
    with ClientAsync() as client:
        client.run_async_program(lambda: run(client, args))


if __name__ == "__main__":
    main()
