# Local navigation

Avoid obstacles that are **not on the global map** (placed during the run), using the 5 front
horizontal proximity sensors of the Thymio. Static obstacles are handled by the global planner: the
visibility graph is built on obstacles grown by the robot radius + margin, so following the path
never brings the robot close to them.

## Use it

```python
from src.local_navigation import LocalNavigator
nav = LocalNavigator()                       # LocalNavConfig() for the tuning constants
cmd = nav.step(node.v.prox.horizontal,       # every control loop
               pose=(x, y, theta),           # filtered pose (mm, rad), or None
               target=(tx, ty),              # current waypoint, or None
               dt=dt)                        # s, or None to measure it
if cmd.active:            # local navigation drives
    set_motors(cmd.left, cmd.right)
else:                     # global navigation / motion control drives
    ...
if cmd.finished:          # an avoidance just ended -> replan (see below)
    ...
```

The class does no I/O and has no robot or camera dependency: it can be tested alone, in the
simulator or on the robot, and plugged into the main loop unchanged.

## Algorithm: Bug-style wall following

1. **Detect.** An obstacle is in the way when a front sensor exceeds its threshold. The two outer
   sensors (40° to the side) need a much closer obstacle (3000 vs 2000): something we pass by is not
   something we are about to hit.
2. **Choose a side.** Keep the obstacle on the side where the sensors see more of it (turn away from its
   bulk). When it is centred, go around by the side of the target. If an obstacle is hit again right
   after leaving one (< 20 cm), keep the same side, so the robot does not go back and forth between the
   two sides of a U-shaped obstacle.
3. **Follow its wall.** Proportional control of the wall-side reading (sensors 0–1) around a setpoint
   (~5 cm). The gain is gentle towards the wall and firm away from it, because nothing senses the side
   of the body next to the wheels. On top of that:
   - pivot in place when something is in front;
   - back off when touching;
   - at a corner (wall lost), first drive straight ~13 cm, because sensor 0 looks 40° ahead and loses
     the wall before the body has passed the corner, then curve around it (radius ~9 cm).
4. **Leave.** Leave when the target is no longer on the obstacle side of the robot (its bearing is
   ahead or on the free side) and the way ahead is clear. From then on, heading for the target moves
   *away* from the obstacle, so the robot does not hit it again.
   - Safety net: after 2.5 m (or 90 s) of following, give up and ask for a replan (dead end).
   - Without pose/target (robot tested alone): leave after 1 s with nothing seen.
5. **Hand back.** `finished=True` on that step.
6. **Kidnapping** (when `step()` gets `ground=node.v.prox.ground.delta`): when neither ground sensor sees
   the floor (both below `ground_threshold`) for 0.2 s, the robot was picked up. The avoidance is
   forgotten, and every command has `kidnapping_detected=True` (the FSM stops in `KIDNAPPING`) until
   the robot has been back on the floor for 1 s. That step has `kidnapping_finished=True`: the FSM
   replans from the new pose. The 1 s gives the camera and the filter time to relocalise the robot.
   Requiring both sensors and 0.2 s means a bump, a table edge under one sensor, or a black surface
   (if `ground_threshold` is measured below it, test notebook section 5b) is not taken for a kidnapping.

Everything is written for "obstacle on the left" and mirrored for the right (sensors and wheels
swapped, bearing negated), so both sides behave identically. A test checks this.

Why not a pure Braitenberg / potential field? It is simpler, but it has no memory: it oscillates in
front of wide obstacles and it is in conflict with the go-to-goal behaviour (local minima). Wall
following with an explicit leave rule always makes progress around the obstacle, and its leave rule
uses the pose and target we already have. The full comparison with the methods of the course (examples
1–4, Bug1/Bug2, Pledge, potential field) is in `docs/local_navigation_method.md`.

## Integration: proposed main FSM

```
             path planned                    obstacle in the way
  [INIT] ───────────────► [FOLLOW_PATH] ──────────────────────► [AVOID]
   vision.setup()           motion control       ◄────────────  LocalNavigator drives
   build_map(), plan        to the waypoint      cmd.finished:
                                 │                REPLAN from the current pose
                                 │ last waypoint reached
                                 ▼
                              [GOAL]  stop
  any state ── tracker restarted on the camera (kidnapping) ──► REPLAN ──► FOLLOW_PATH
```

The main loop, ~10 Hz, is `RobotFSM.step()` (`src/fsm/fsm.py`, called by `main.py`). In short:

```python
pose = tracker.update(left_speed, right_speed, vision.get_robot_pose(), t_camera=vision.t_capture)
target = navigation.get_target(pose[:2])                    # GlobalNavigator (waypoint tracking)
cmd = local_nav.step(prox_with_map, pose, target, dt, can_skip=not is_goal, ground=ground)
if cmd.active:                                              # remember where the sensors see the obstacle
    seen_points += sensed_points(node.v.prox.horizontal, pose)
if cmd.finished:                                            # the avoidance ended (left it, blocked, too long)
    world_map.obstacles += obstacles_from_points(seen_points)   # the obstacle seen, added to the map
    navigation = replan(world_map, pose, goal)              # visibility graph + A* from the current pose
if cmd.active:
    left, right = cmd.left, cmd.right
else:
    left, right = motion_control(pose, target)
# prox_with_map: real readings + virtual ones for the black map obstacles and the arena edges.
# Kidnapping (ground sensors, or tracker restarted on the camera): local_nav.reset(), then replan.
```

**Why replan after an avoidance** instead of resuming the old path:
- the detour can take the robot past some waypoints, or put a static obstacle between the robot and
  its next waypoint;
- `GlobalNavigation` only moves to the next waypoint once the current one is reached, so it would
  send the robot back.

Planning from the current pose is cheap (small visibility graph) and always valid.

**The obstacle seen is added to the map before replanning.** While avoiding, every reading of the
proximity sensors gives a point of its surface (sensor pose + reading/distance model); when the avoidance
ends, the FSM adds the convex hull of these points to the map, grown like the other obstacles. Without it,
the replanned path is computed on the map of the start, which does not know the obstacle: if the obstacle
closes the passage of the path, the new path goes through it again and the robot goes back and forth
behind it (simulation: 17 replans in 5 min, never at the goal). With it, the new path takes another
passage (`notebooks/test_fsm_detected_obstacles.py`). The sensors only see ~10 cm, so only the part of the
obstacle that was seen is known; if the new path runs into an unseen part, the robot goes around it again
and that part is added too.

**Waypoint under the obstacle** (a pitfall listed by the course): the leave rule never fires, because
the waypoint stays on the obstacle side. Local navigation detects it and returns `target_blocked=True`:
- the robot came within 25 cm of the waypoint while following the wall, and is now moving away from it
  again (it passed the waypoint without being able to reach it); or
- it made a full lap of the obstacle.

The avoidance ends, the obstacle seen is added to the map and the path is replanned: the waypoint, now
inside the grown obstacle, is no longer a node of the graph, so the new path does not use it. A reachable
waypoint keeps getting closer until the leave rule fires, so the avoidance does not end early (tested).
This check is disabled for the final goal (`can_skip=False`).

On the robot (23 Nov, a bottle) the first rule fired by mistake: the robot was backing around the bottle
with the waypoint 20 cm behind it. The FSM now gives `can_skip=True` only when the obstacle points it has
seen are within 80 mm of the waypoint, or after half a lap (`RobotFSM._target_blocked_possible`). After a
normal end of the avoidance, the FSM resumes the old path when it is still free instead of replanning
(`RobotFSM._resume_path`), and detected obstacles are grown by 65 mm instead of 80 (`DETECTED_MARGIN_MM`).

## Project requirements → design (Week 9 project presentation + "Common pitfalls")

| Requirement / pitfall | How it is handled |
|---|---|
| Global obstacles must be avoided by global navigation, **without the sensors** | They must never trigger the prox sensors. Either make them flat (paper/fabric), or make the vision growing margin larger than the sensor range (~10 cm). To check on the set-up |
| Local obstacles can be **put in the path at any time**, we choose what they are | Detection runs every loop. Choose one kind of obstacle (e.g. white boxes ~10–15 cm, tall enough for the sensors) and tune `PROX_TABLE` / thresholds to it |
| "Local navigation does not need to be very generic, customise it to your environment" | One algorithm, tuned for convex obstacles of the chosen size |
| "When is the obstacle passed, and how to go back to global navigation" | Leave rule (target on the free side) + obstacle seen added to the map + replan from the current pose |
| "Students go to the next waypoint that is under the obstacle" | `target_blocked` ends the avoidance; the obstacle is added to the map, so the replanned path no longer uses that waypoint |
| Kidnapping, camera hidden during the demo | `local_nav.reset()` on kidnapping. Without camera the EKF pose (odometry) is enough for the leave rule |
| Live visualisation (10 % of the grade) | Show `cmd.state`, `cmd.side`, `cmd.reason` and the 5 prox bars on the vision overlay; top LED colour on the robot |
| Report: theory, choices, measured parameters, sources; modules runnable alone | This README + the simulator figures + the measured prox table. Runnable alone: report.ipynb §4, `notebooks/local_navigation_test.ipynb`. Source to cite: Bug algorithms (Lumelsky & Stepanov, 1987) |

## Files

| File | |
|---|---|
| `local_navigator.py` | `LocalNavigator`: detection, side choice, wall following, leave rule |
| `config.py` | `LocalNavConfig`: all thresholds, speeds and gains |
| `sensors.py` | sensor geometry, reading ↔ distance model (approximate, to be measured) |
| `sim.py` | 2D simulator (robot, polygon obstacles, ray-cast sensors), test scenarios, plots, placeholder go-to-point |
| `robot_test.py` | real robot alone (dead-reckoning pose): `connect`, `show_sensors`, `run_test`, `plot_log`. Motors driven with `drive` events by a small program loaded on the robot, with a 1 s watchdog (the course tutorial advises against `set_variables` with the current Thymio Device Manager) |
| `test_local_navigation.py` | 16 tests: unit tests, 11 scenarios with and without sensor noise, waypoint under the obstacle, robot-test code on a simulated Thymio |
| `notebooks/local_navigation_test.ipynb` | test on the robot, step by step: simulation, sensor reading vs distance, avoidance runs saved to `data/local_navigation/` |
| `report.ipynb` §4 | 4.1 simulation cell (no robot), 4.2 robot cells (Thymio only) |

From the repository root:
```bash
python -m pytest src/local_navigation -q                # tests (or: python -m src.local_navigation.test_local_navigation)
python -m src.local_navigation.simulation                    # all scenarios; --scenario "wide wall" --animate
python -m src.local_navigation.robot_test sensors       # robot: live readings
python -m src.local_navigation.robot_test target --dist 800 --robot baptiste
```

## To do on the real robot

All in `notebooks/local_navigation_test.ipynb`:
- [ ] Check that the readings are 0 or >= ~1000, as the course tutorial says, and set `PROX_MIN_READING`
      (`sensors.py`) to the smallest non-zero reading measured.
- [ ] Measure reading vs distance with the real obstacles (section 4: colour and material change the
      readings a lot), then update `PROX_TABLE` in `sensors.py`.
- [ ] Check `enter_thresholds`, `wall_setpoint`, `wall_lost` and `corner_straight_mm` with the avoidance
      runs (section 6), then the reactive run (section 7).
- [ ] Check that the static obstacles of the map do not trigger the sensors when the robot follows the
      path. They should not if they are flat (drawn on the paper) or if the growing margin is larger
      than ~10 cm.
- [ ] Agree with motion control on the cruise speed: the thresholds assume ≤ ~150 units (~5 cm/s)
      when meeting an obstacle.
