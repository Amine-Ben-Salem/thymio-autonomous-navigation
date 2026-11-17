# Shared conventions

Agreed between the modules so that their data can be exchanged without conversion.

## Map frame

- Origin at the **bottom-left corner of the map**.
- `x` to the right, `y` upwards (in the camera image, `y` points down: vision flips it).
- Positions in **millimetres**, never pixels.
- `theta` in **radians**, in `[-pi, pi]`, `0` when the robot faces `+x`, positive counterclockwise.

## Vision → filtering

A pose of the robot `(x, y, theta)` in the map frame, or **`None`** when the robot is not detected
or the detection is not reliable. The filter never receives an approximate pose: `None` is what tells
it to rely on odometry alone.

## Filtering → FSM / motion control

The estimated pose `(x, y, theta)` in the map frame, with its 3×3 covariance
(units mm², mm·rad, rad²).

## Robot constants

Per-robot constants (speed factor, wheelbase, …) are read from
`data/calibration/robot_<name>/calibration.json`, produced by `notebooks/robot_calibration.ipynb`.
Motor speeds sent to or read from the Thymio are in Thymio units; the speed factor converts them
to mm/s.
