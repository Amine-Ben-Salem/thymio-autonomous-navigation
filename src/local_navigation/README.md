# Local navigation: around the object with turns and straight lines

Go around the **physical obstacles** placed on the robot's path during the run. They are not on the camera's
map, and they are always the same object: **our cylinder, 65 mm diameter**. The black obstacles of the map are
flat: the global path avoids them, the proximity sensors never see them.

When a front sensor sees the object, the robot leaves its path with turns on the spot and straight lines only,
drives past the object, comes back onto its path behind it, and turns along the path again. Then the FSM plans a
new path from there. Why this method, compared with those of the course: `docs/local_navigation_method.md`. The
full explanation, for someone new to the project: `Group_T17_report.ipynb`, section 4.

![The path, head-on](../../docs/figures/local_nav_v2_path.png)

## The head-on case (the figure)

The 7 moves: turn alpha, forward x, turn back, forward 2y, turn alpha, forward x, turn back. With the settings
of `config.py` (Z = 30 mm, SIDE_GAP = 10 mm, alpha = 70°): x = 104.8 mm, y = 106.6 mm. The part after the object
is shortened: P2 is only `Y_FACTOR` × y = 74.7 mm past the centre. Change `Z`, `ALPHA`, `SIDE_GAP` and
`Y_FACTOR`; `X` and `Y` are computed from them.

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

Why points and not "turn 70°, go 105 mm": the robot stops a few cm after it sees the object, and its turns and
distances are never exact. Going to a point corrects that at each move, and head-on it gives exactly the
moves of the figure.

## When the object is not straight ahead

The same shape, with a sidestep measured from where the object really is.

1. **Where the object is.** Each front sensor that sees it gives a point of its surface (its reading → a
   distance with the table of `sensors.py`, along the sensor's direction); the centre is one radius further. These
   estimates are averaged, weighted by the readings (a closer sensor reads more and is more accurate). During the
   first turn the sensors sweep across the object: their estimates are added, and the three points are
   recomputed. Then the object is placed in the frame of the line: `ahead` mm along it and `beside` mm to its left.
2. **Which side.** The side where the sensors read less (left = sensors 0 + 1, right = 3 + 4, a difference of
   more than 300; the virtual readings of the black obstacles count too, below). If they read about the same:
   away from the object (object to the left: pass on the right). Head-on: **the right**. Then the map is
   checked (below).
3. **How far to the side.** The robot must drive past at `SIDESTEP` from the centre, so from its line it goes
   `beside + side × SIDESTEP`: an object already to the left needs a smaller sidestep to the right, a larger one
   to the left. At least 20 mm.
4. **The three points**, along the line and beside it: P1 = (sidestep / tan alpha, sidestep),
   P2 = (ahead + Y, sidestep), Q = P2 + P1 along the line, on it. The first and last legs keep the angle alpha.

**Detection.** All five front sensors react at `Z + BRAKING` (30 + 35 = 65 mm): the robot keeps moving a little
after a reading crosses the threshold, so it turns about `Z` from the object. With only `Z` for the outer sensors,
an object ~8 cm beside the path was touched in simulation before they reacted.

**The black obstacles and the arena edges** are flat: the sensors do not see them. At the start, the FSM gives
the camera's map to the navigator (`set_map()`), which builds a virtual world from it: the black obstacles grown by
15 mm and the arena edges as walls (`sensors.build_virtual_world`). In `navigate()`, while an object is in front
or an avoidance is running, the virtual readings of this world are added to the real ones (the larger of the two,
sensor by sensor). Before the first move, `plan()` checks the path in this world (`path_is_free`: the robot's body
every 15 mm along the legs). If the chosen side touches something and the other does not, the robot takes the
other side. If neither has room, it only turns until the object is beside it and gives up (`finished`): the FSM
plans a new path.

**A second object** during the moves is not looked for (`CHECK_OTHER_OBJECTS = False`): on the robot, the first
estimate of the centre was sometimes ~4 cm off, and the same cylinder was taken for a second one. Keep the objects
apart.

**The line** to come back to goes from where the object was seen towards the current waypoint (the global
path); without a waypoint, straight ahead.

## Use it (what the FSM does)

```python
from src.local_navigation import LocalNavigator
nav = LocalNavigator()
nav.set_map(world_map)                       # once: virtual world of the black obstacles and arena edges
# at every step of the main loop, in every state:
cmd = nav.navigate(prox, pose, target, goal, dt, ground=ground)
if cmd.kidnapping_detected:   stop                  # robot in the air
elif cmd.kidnapping_finished: nav.reset(); replan   # put down: relocalised by the camera
elif cmd.finished:            replan                # back on the path behind the object (or gave up)
elif cmd.active:              drive (cmd.left, cmd.right)
else:                         motion control drives to the waypoint
```

- `navigate()` adds the virtual readings to `prox` and calls `step()`. The object is detected and located with the
  real readings only; the virtual ones only count in the choice of the side.
- `cmd.target_blocked` and `cmd.center` are only used by the simulator and the logs: the FSM always replans after
  an avoidance.
- Robot tested alone (`robot_test.py`): `step()` is called directly; without a pose (`pose=None`), the navigator
  integrates its own wheel commands.

## Checked in simulation

`python -m pytest src/local_navigation -q` (the simulator: ray-cast sensors with the table of `sensors.py`).
With the settings above, at the rate of `main.py`'s loop on the robot (4 steps per second, `dt = 0.25` s), as in
`Group_T17_report.ipynb`, section 4.8:

| Object position | Side taken | Smallest gap (planned 10 mm) | Back on the line |
|---|---|---|---|
| on the path | right | 9 mm | 4 mm off, 2° |
| 30 mm to the left | right | 9 mm | 5 mm off, 1° |
| 15 mm to the right | left | 10 mm | 8 mm off, 1° |
| 50 mm to the right | left | 7 mm | 5 mm off, 1° |
| 70 mm to the left | right | 13 mm | 5 mm off, 2° |

With noise on the readings (± 60) and on the pose (± 5 mm, ± 1.7°), 9 positions from 60 mm to the left to 60 mm to
the right, 4 runs each: median gap 8 mm, and the robot touches the object in 3 runs out of 36 (by up to 9 mm in the
simulator). The scenarios of `simulation.py` (two objects, diagonal path, waypoint behind or on the object, ...) all
reach the target; without noise none touches the object, with noise two of them graze it by 2 to 3 mm (head-on,
waypoint on the object). For more margin on the robot, increase `SIDE_GAP`.

## Settings (`config.py`)

| Setting | Value | What it does |
|---|---|---|
| `Z` | 30 mm | gap to the object when the robot turns |
| `ALPHA` | 70° | first turn |
| `SIDE_GAP` | 10 mm | gap beside the object along 2y |
| `Y_FACTOR` | 0.7 | P2 is `Y_FACTOR` × y past the centre (1: symmetric path) |
| `X`, `Y`, `SIDESTEP` | computed | x, the distance past the centre, and h of the figure |
| `BRAKING` | 35 mm | detection at `Z + BRAKING` = 65 mm |
| `CHECK_OTHER_OBJECTS` | off | look for a second object during the moves |
| `TURN_SPEED`, `TURN_TOLERANCE` | 80, 3° | turns on the spot (fastest), done within 3° |
| `K_TURN`, `TURN_MIN_SPEED` | 300 per rad, 25 | slower near the target angle: with `main.py`'s loop at ~4 Hz, full speed turns 8.5° per step and overshot the ±3° window |
| `FORWARD_SPEED`, `K_HEADING`, `MAX_TURN` | 90, 150, 60 | straight legs |
| `POINT_TOLERANCE`, `MAX_TIME` | 10 mm, 60 s | point reached, give up |
| `GROUND_THRESHOLD`, `LIFTED_TIME`, `ON_FLOOR_TIME` | 50, 0.2 s, 1 s | kidnapping |

All of them are explained in `Group_T17_report.ipynb`, section 4.5. `ROBOT_HALF_WIDTH` is 56 mm (half the width of the
Thymio, ~112 mm); the global path (`src/vision/config.py`, `ROBOT_RADIUS_MM`) uses 55 mm for its clearance: 1 mm
apart, no effect at this scale.

The reading ↔ distance table (`sensors.py`) was measured on the robot with the front sensor; the centre of the
object is placed from it, so the gaps depend on it.

## Files

| File | |
|---|---|
| `local_navigator.py` | `LocalNavigator`: the state machine above, `set_map()` and `navigate()` for the FSM |
| `config.py` | all the settings |
| `sensors.py` | sensor geometry, reading ↔ distance table, virtual world of the map |
| `simulation.py` | 2D simulator (robot, `cylinder()`, ray-cast sensors), scenarios, plots |
| `robot_test.py` | test on the robot alone (pose from dead reckoning) |
| `test_local_navigation.py` | tests: the figure, side, centre, map check, kidnapping, the whole FSM |
| `notebooks/local_navigation_test.ipynb` | step by step on the robot: quick test, sensor table, avoidance runs |
| `Group_T17_report.ipynb` §4 | the method, and a standalone cell that runs the simulation |

From the repository root:
```bash
python -m pytest src/local_navigation -q                # tests
python -m src.local_navigation.simulation               # all scenarios; --scenario head-on --animate
python -m src.local_navigation.robot_test target --dist 600   # on the robot, alone
```
