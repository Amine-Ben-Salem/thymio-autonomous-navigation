# Local navigation

Go around the **physical obstacles** placed on the robot's path during the run. They are not on the camera's
map, and they are always the same object: **our 3D-printed cylinder** (3 copies), radius 65 mm, height
45 mm, light matte plastic. The black obstacles of the map are flat: the global path avoids them, the proximity
sensors never see them.

Why this method, compared with those of the course: `docs/local_navigation_method.md`.

## The idea: the shortest way around the cylinder

Knowing the obstacle, the robot does not need to explore around it. Same structure as the course's solution of
session 4: a state variable, thresholds to change state, one behaviour per state. The path is the shortest way
around a circle: straight onto it (tangent), along it, straight back to the line (the other tangent), and a
turn on the spot to the heading the robot had before.

```
IDLE --(a front sensor sees the cylinder)--> TURN --(pointing along the tangent)--> AROUND
 ^                                                                                    |
 |                                                          (turned back as much as it turned away)
 |                                                                                    v
 +--(same heading as at the start: finished = True)-- ALIGN <--(on its line)-- BACK --+
any state --(ground sensors: lifted)--> KIDNAPPED --(1 s back on the floor)--> IDLE
```

1. **IDLE**: the FSM's motion control drives. A front sensor reads more than 2400 (~60 mm): the reading gives
   the distance to the cylinder, so (radius known) the position of its **centre**.
2. **TURN** on the spot, away from it, until the robot points along the **tangent** to the circle of radius
   `ORBIT_RADIUS` around the centre (head-on: about 40°, not 90°). While turning, the sensors sweep across the
   cylinder: the centre is re-estimated from all the points seen (the point 65 mm from all of them).
   Side: where the sensors read less; the FSM checks with the map that the half circle on that side has room.
3. **AROUND**: drive straight along the tangent onto the circle, then along it. The cylinder is then beside
   the wheels, where no sensor sees: the circle is followed **with the pose** (camera + filter), not with the
   sensors; the points the sensors still see keep refining the centre. Safety: a front sensor reading more
   than `TOO_CLOSE` widens the circle. Leave the circle when the robot has turned past its original direction
   by the angle it turned away in step 2: it then points at the mirror of its start point, behind the cylinder.
4. **BACK**: drive straight to that point, on the line the robot was following.
5. **ALIGN**: turn on the spot to the heading it had when it saw the cylinder. `finished = True`.
6. **KIDNAPPED**: both ground sensors see no floor for 0.2 s → `kidnapping_detected`; back on the floor 1 s →
   `kidnapping_finished` (the FSM replans).

## Use it (what the FSM does)

```python
from src.local_navigation import LocalNavigator
nav = LocalNavigator()
cmd = nav.step(prox, pose, target, dt, can_skip=not is_goal, ground=ground, real_prox=real)
if cmd.kidnapping_detected:  stop                      # robot in the air
elif cmd.kidnapping_finished: replan                   # put down: relocalised by the camera
elif cmd.finished:           add the cylinder (cmd.center) to the map, resume or replan the path
elif cmd.active:             drive (cmd.left, cmd.right)
else:                        motion control drives to the waypoint
```

- `prox` may contain the FSM's virtual readings of the black obstacles and arena edges (they count in the side
  choice); `real_prox` the real readings alone (the cylinder is detected and located with them).
- `nav.side_is_free` is set by the FSM (`RobotFSM._half_circle_free`): it checks the half circle on a side
  against the map (the path stays inside it). If neither side has room, the robot turns towards the cylinder
  (until it is on its side) and gives up: the cylinder is added to the map and the FSM plans another way.
- `cmd.target_blocked`: the waypoint is on the cylinder (closer than 131 mm to its centre): replan, do not resume.

## Settings (`config.py`)

Plain constants, grouped by step. The ones to check on the robot:

| Setting | Value | What it does |
|---|---|---|
| `DETECT_THRESHOLDS` | (3000, 2400, 2400, 2400, 3000) | reading that starts the avoidance (~60 mm); lower = earlier |
| `ORBIT_GAP` | 15 mm | planned gap between the robot's side and the cylinder: **how tight**. `ORBIT_RADIUS` = 65 + 56 + gap = 136 mm |
| `PIVOT_SPEED` | 120 | turns on the spot (to the tangent, and back to the first heading) |
| `ORBIT_SPEED` | 150 | speed onto, on, and away from the circle (~53 mm/s) |
| `K_RADIUS`, `K_HEADING`, `MAX_TURN` | 0.02, 150, 90 | steering onto and along the circle |
| `TOO_CLOSE` | 4300 | safety: a front reading above this (~13 mm) widens the circle by `WIDEN_STEP` (10 mm), `MAX_WIDEN` (30 mm) in all |
| `BACK_TOLERANCE` | 15 mm | how close to the point on its line the robot drives before the last turn |
| `GROUND_THRESHOLD` | 50 | kidnapping: both ground sensors below this = no floor. **To measure** (notebook 5b) |

`robot_test.py` (robot tested alone): `CRUISE` = 200, the speed with no obstacle.

The reading ↔ distance table (`sensors.py`) must be measured **on the printed cylinder** (notebook section 4):
the centre is placed from the readings, so the gap depends on it.

## Files

| File | |
|---|---|
| `local_navigator.py` | `LocalNavigator`: the state machine above |
| `config.py` | all the settings, with the reasons for their values |
| `sensors.py` | sensor geometry, reading ↔ distance table |
| `simulation.py` | 2D simulator (robot, `cylinder()`, ray-cast sensors), scenarios, plots |
| `robot_test.py` | test on the robot alone (pose from dead reckoning) |
| `test_local_navigation.py` | tests: back on the line with the first heading, side, centre, safety, kidnapping, the whole FSM |
| `notebooks/local_navigation_test.ipynb` | step by step on the robot: quick test (1b), sensor table, avoidance runs |
| `report.ipynb` §4 | the method, and a standalone cell that runs the simulation |

From the repository root:
```bash
python -m pytest src/local_navigation -q                # tests
python -m src.local_navigation.simulation               # all scenarios; --scenario head-on --animate
python -m src.local_navigation.robot_test target --dist 600   # on the robot, alone
```
