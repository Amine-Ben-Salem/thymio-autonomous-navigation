# Local navigation: around the object with turns and straight lines

Go around the **physical obstacles** placed on the robot's path during the run. They are not on the camera's
map, and they are always the same object: **our cylinder, 65 mm diameter**. The black obstacles of the map are
flat: the global path avoids them, the proximity sensors never see them.

When a front sensor sees the object, the robot leaves its path with turns on the spot and straight lines only,
drives past the object, comes back onto its path behind it, and turns along the path again. Then the FSM
follows the path again. Why this method, compared with those of the course: `docs/local_navigation_method.md`.

![The path, head-on](../../docs/figures/local_nav_v2_drawing.jpg)

## The head-on case (the drawing)

```
C ------------ a ------------ O ------------ a ------------ Q        (the robot's line)
  \ alpha                                           alpha /
 x  \                                                   /  x
      P1 ---------------------- 2y ------------------- P2
```

- C: where the robot turns, its front `Z` from the object; O: the centre of the object.
- a = 80 (axle to front) + Z + 32.5 (radius).
- The sidestep h = 32.5 (radius) + `SIDE_GAP` + 56 (half the robot).
- x = h / sin(alpha), y = a − x·cos(alpha).

The 7 moves: turn alpha, forward x, turn back, forward 2y, turn alpha, forward x, turn back. With the settings
of `config.py` (Z = 20 mm, SIDE_GAP = Z, alpha = 70°): x = 115.5 mm, y = 93.0 mm. Change `Z`, `ALPHA` and
`SIDE_GAP`; `X` and `Y` are computed from them.

## How it is done: three points, then turn / go straight

When the object is seen, `plan()` computes once the three corners of the path, P1, P2 and Q, in map
coordinates. Then the state machine repeats two moves: **TURN** on the spot until facing the next point,
**FORWARD** straight to it (a small steering correction keeps it straight). After Q, **ALIGN** turns along the
path, and the avoidance is finished.

```
IDLE --(object seen: plan())--> TURN --(facing the point)--> FORWARD --(point reached)--> TURN (next point)
                                                                     --(Q reached)--> ALIGN --> IDLE, finished
any state --(no floor under the robot)--> KIDNAPPED --(1 s back on the floor)--> IDLE
```

Why points and not "turn 70°, go 116 mm": the robot stops ~2 cm after it sees the object, and its turns and
distances are never exact. Going to a point corrects that at each move, and head-on it gives exactly the
moves of the drawing.

## When the object is not straight ahead

The same shape, with a sidestep measured from where the object really is.

1. **Where the object is.** Each front sensor that sees it gives a point of its surface (its reading → a
   distance, along the sensor's direction); the centre is one radius further. These estimates are averaged,
   weighted by the readings (a closer sensor reads more and is more accurate). During the first turn the
   sensors sweep across the object: their estimates are added, and the three points are recomputed. Then the
   object is placed in the frame of the line: `ahead` mm along it and `beside` mm to its left.
2. **Which side.** The side where the sensors read less (left = sensors 0 + 1, right = 3 + 4, a difference of
   more than 300; the FSM's virtual readings of the black obstacles count too). If they read about the same:
   away from the object (object to the left: pass on the right). Head-on: **the right**. Then the map is
   checked (below).
3. **How far to the side.** The robot must drive past at `SIDESTEP` from the centre, so from its line it goes
   `beside + side × SIDESTEP`: an object already to the left needs a smaller sidestep to the right, a larger one
   to the left. At least 20 mm.
4. **The three points**, along the line and beside it: P1 = (sidestep / tan alpha, sidestep),
   P2 = (2·ahead − P1, sidestep), Q = (2·ahead, 0). The first and last legs keep the angle alpha, and Q is as
   far past the object as the robot was before it.

**Detection.** All five front sensors react at `Z + BRAKING` (40 mm): the robot needs ~2 cm to stop, so it turns
about `Z` from the object. With only `Z` for the outer sensors, an object ~8 cm beside the path was touched in
simulation before they reacted.

**The black obstacles and the arena edges** are flat: the sensors do not see them. Before choosing the side,
the FSM checks the path (`RobotFSM._path_free`): the robot's body every 15 mm along the legs, against the map
obstacles and the arena edges. If the chosen side touches one and the other does not, the robot takes the other
side. If neither has room, it only turns until the object is beside it and gives up (`finished`): the FSM plans
another way.

**A second object** in front during the moves (a reading far from the first object): the avoidance ends there,
and a new one starts around the second object.

**The line** to come back to goes from where the object was seen towards the current waypoint (the global
path); without a waypoint, straight ahead.

## Use it (what the FSM does)

```python
from src.local_navigation import LocalNavigator
nav = LocalNavigator()
cmd = nav.step(prox, pose, target, dt, can_skip=not is_goal, ground=ground, real_prox=real)
if cmd.kidnapping_detected:  stop                      # robot in the air
elif cmd.kidnapping_finished: replan                   # put down: relocalised by the camera
elif cmd.finished:           resume the path (or replan; cmd.target_blocked: the waypoint is on the object)
elif cmd.active:             drive (cmd.left, cmd.right)
else:                        motion control drives to the waypoint
```

- `prox` may contain the FSM's virtual readings of the black obstacles and arena edges (they count in the side
  choice); `real_prox` the real readings alone (the object is detected and located with them).
- `nav.path_is_free` is set by the FSM (`RobotFSM._path_free`).
- Without a pose (`pose=None`, the robot tested alone), the navigator integrates its own wheel commands.

## Checked in simulation

`python -m pytest src/local_navigation -q` (the simulator: ray-cast sensors with the table of `sensors.py`).
With the settings above:

| Object position | Side taken | Smallest gap | Back on the line |
|---|---|---|---|
| on the path | right | 18 mm (planned 20) | 6 mm off, 1° |
| 30 mm to the left | right | 23 mm | 8 mm off, 1° |
| 15 mm to the right | left | 18 mm | 5 mm off, 0° |
| 50 mm to the right | left | 23 mm | 6 mm off, 2° |
| 70 mm to the left | right | 24 mm | 7 mm off, 0° |

With noise on the readings (± 60) and on the pose (± 5 mm, ± 1.7°), 9 positions from 60 mm to the left to 60 mm to
the right, 4 runs each: smallest gap 11 mm, median 21 mm, no contact. All the scenarios of `simulation.py`
(two objects, diagonal path, waypoint behind or on the object, ...) reach the target without contact, with
and without noise, and so does the whole FSM.

## Settings (`config.py`)

| Setting | Value | What it does |
|---|---|---|
| `Z` | 20 mm | gap to the object when the robot turns |
| `ALPHA` | 70° | first turn |
| `SIDE_GAP` | = `Z` | gap beside the object along 2y |
| `X`, `Y`, `SIDESTEP` | computed | x, y and h of the drawing |
| `BRAKING` | 20 mm | detection at `Z + BRAKING` |
| `TURN_SPEED`, `TURN_TOLERANCE` | 120, 3° | turns on the spot |
| `FORWARD_SPEED`, `K_HEADING`, `MAX_TURN` | 150, 150, 60 | straight legs |
| `POINT_TOLERANCE`, `MAX_TIME` | 10 mm, 60 s | point reached, give up |
| `GROUND_THRESHOLD`, `LIFTED_TIME`, `ON_FLOOR_TIME` | 50, 0.2 s, 1 s | kidnapping |

The reading ↔ distance table (`sensors.py`) was measured on the robot with the front sensor; the centre of the
object is placed from it, so the gaps depend on it.

## Files

| File | |
|---|---|
| `local_navigator.py` | `LocalNavigator`: the state machine above |
| `config.py` | all the settings |
| `sensors.py` | sensor geometry, reading ↔ distance table |
| `simulation.py` | 2D simulator (robot, `cylinder()`, ray-cast sensors), scenarios, plots |
| `robot_test.py` | test on the robot alone (pose from dead reckoning) |
| `test_local_navigation.py` | tests: the drawing, side, centre, map check, kidnapping, the whole FSM |
| `notebooks/local_navigation_test.ipynb` | step by step on the robot: quick test, sensor table, avoidance runs |
| `report.ipynb` §4 | the method, and a standalone cell that runs the simulation |

From the repository root:
```bash
python -m pytest src/local_navigation -q                # tests
python -m src.local_navigation.simulation               # all scenarios; --scenario head-on --animate
python -m src.local_navigation.robot_test target --dist 600   # on the robot, alone
```
