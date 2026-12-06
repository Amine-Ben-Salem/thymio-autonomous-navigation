# Local navigation — choice of the method

**Our obstacle:** all the physical obstacles of the project are the same object, a cylinder of 65 mm diameter.

**Our method:** a fixed path of turns on the spot and straight lines around it. When the object is detected, the
robot turns 70° away from it, drives straight to the side, turns back parallel to the line it was following,
drives past the object, turns back towards the line, drives straight back onto it behind the object, and turns
along it. This is **Bug2** (example 4 of the course's obstacle avoidance strategies, slides *Mobile Robots
4/5 – Navigation*, slide 29), made for a known obstacle: Bug2 follows the obstacle's boundary and leaves when
it gets back to the start–goal line; here the obstacle is known, so the way around it is a fixed shape computed
once, and the line is the one the robot was following.

The course pitfalls allow exactly this simplification: local navigation *"does not need to be very generic,
can be simplified and customized to a choice of environment"*.

Implementation: `src/local_navigation/` (`local_navigator.py`, settings in `config.py`). Tests:
`src/local_navigation/test_local_navigation.py` (simulation) and `notebooks/local_navigation_test.ipynb`
(robot).

---

## 1. What local navigation has to do in our project

**Requirements** (project presentation, Week 9):
- avoid *"physical obstacles that can be put in its path at any point in time"*. These are not on the map
  built by the camera;
- the global obstacles must be avoided by global navigation, *without the sensors*;
- go back to the global path afterwards. The course's list of common pitfalls names this explicitly:
  *"when deciding the object is past and we can go back to global navigation, and how to go back"*,
  *"students go to the next waypoint that is under the obstacle"*.

**What we have:**
- **5 front infrared proximity sensors** (`prox.horizontal[0..4]`). Range ~7 cm on our robot and object (measured); the reading
  is 0 or between ~2290 (70 mm) and ~4440 (touching), and depends on the colour and material of the obstacle. They
  look 40° to each side at most: **nothing senses the side of the robot next to the wheels**.
- **A pose estimate at every step** (camera + odometry in the filter, or odometry alone when the camera
  is hidden).
- **A global path** and the map of the black obstacles, which the FSM gives to the local navigation (`set_map()`).

**What the course says a good obstacle avoidance method must take into account** (slide 8):
*the sensor readings, the kinematics/dynamics of the robot, and the overall goal direction*.

---

## 2. The methods seen in the course

| Method (course slide) | How the robot leaves the obstacle | + | − in our project |
|---|---|---|---|
| **Ex. 1** – follow the obstacle, go to the goal when it is *visible* again (slide 23) | goal direction visible | very simple | local traps (slide 24); "visible" needs a long-range sensor, which the Thymio does not have |
| **Ex. 2** – follow the obstacle, go to the goal as soon as its direction is *free* (slide 25) | goal direction free | short detours | following the boundary with the sensors: for a tight turn the obstacle is beside the wheels, where no sensor sees (§3) |
| **Pledge** – like ex. 2, but leave only when the angle turned is back to 0 (slide 27) | goal direction free **and** turning counter = 0 | escapes the traps of concave obstacles | not needed: our obstacle is convex |
| **Ex. 3 (Bug1)** – circle the obstacle completely, leave at the point closest to the goal (slide 28) | after a full lap | complete | **always a full lap**: twice as long as needed |
| **Ex. 4 (Bug2)** – follow on one side, leave when crossing the start–goal line (slide 29) | back on the line | brings the robot back onto its path | general obstacles: needs a boundary follower; **ours: the obstacle is known, the way around it is a fixed shape** |
| **Local mapless potential field** – sensor readings as repulsive forces, goal as attractive force (slides 30, 69–72) | none: no states | little code, smooth | local minima → dead-lock in front of an obstacle placed on the path (slide 72); see §5 |

---

## 3. Our method: turns on the spot and straight lines around a known object

The algorithm (`LocalNavigator.step()`, called through `navigate()` at every step of `main.py`'s loop, about
4 times per second on the robot) is a small state machine, inspired by the course's solution of session 4 (a state variable, a condition to change state, one
behaviour per state):

```
IDLE --(object seen: plan())--> TURN --(facing the point)--> FORWARD --(point reached)--> TURN (next point)
                                                                     --(Q reached)--> ALIGN --> IDLE, finished
```

The path, head-on:

![The path, head-on](figures/local_nav_v2_path.png)

With Z = 30 mm, SIDE_GAP = 10 mm and alpha = 70°: x = 104.8 mm, y = 106.6 mm; P2 is only `Y_FACTOR` × y = 74.7 mm
past the centre (the robot turns back towards its line sooner).

1. **Detect** (`IDLE`): a front sensor sees the object closer than `Z + BRAKING` = 65 mm (the robot keeps moving
   a little after it sees it, so it turns about Z from it). All five sensors use this distance: with only Z for the outer ones, an
   object ~8 cm beside the path was touched in simulation before they reacted.
2. **Plan** (`plan()`): the centre of the object from the real readings (each sensor that sees it gives a surface
   point, the centre is one radius further; the estimates are averaged, weighted by the readings), the side (the
   one where the sensors read less, the virtual readings of the black obstacles counting too; the same:
   away from the object; head-on: the right), and the three corners P1, P2, Q in map coordinates, measured from
   where the object is: the sidestep from the robot's line is `beside + side × SIDESTEP`, so an object already a
   bit to the side needs a smaller (or larger) sidestep; P2 is `Y_FACTOR` × y past the centre, and Q on the line.
   The legs are checked against the map (§4); if the side is blocked and the other is not, the other side.
3. **Turn / go straight** (`TURN`, `FORWARD`): turn on the spot until facing the next point, then drive straight
   to it with the pose (camera + filter). During the first turn the sensors sweep across the object: their
   estimates are added and the three points recomputed. Going to points rather than "turn 70°, go 105 mm":
   braking, slip and noise are corrected at each move, and head-on it is exactly the moves of the figure.
4. **Align** (`ALIGN`): at Q, turn on the spot along the line. `finished = True`: the FSM plans a new path from
   there (the robot is back on its path, behind the object). **The map is never changed.** `target_blocked`
   (the waypoint was closer than 98.5 mm to the object's centre) is only used by the simulator and the logs.

A second object is not looked for during the moves (`CHECK_OTHER_OBJECTS = False`, §7).

**How tight:** the gap beside the object is `SIDE_GAP` (10 mm). In simulation (ray-cast sensors with the measured
table, 4 steps per second like `main.py` on the robot): 9 mm head-on, 7–13 mm with the object up to 70 mm to the
side; with noise on the readings (± 60) and the pose (± 5 mm, ± 1.7°), 9 positions × 4 runs: median 8 mm, and the
robot touches the object in 3 runs out of 36 (`Group_T17_report.ipynb`, 4.8).

**How far from the path:** about the sidestep (~10 cm head-on), less when the object is to the side.

**How it meets slide 8:** *sensor readings* (detection, centre of the object, side), *kinematics* (turns on the
spot and straight lines, the robot's size in the sidestep), *goal direction* (the robot comes back onto the line
towards its waypoint, along it).

---

## 4. The 2D obstacles of the map and the arena edges

The black obstacles are flat: the proximity sensors do not see them. At the start, the FSM gives the camera's map
to the local navigation (`set_map()`), which builds a **virtual world** from it: the black obstacles grown by 15 mm
and the arena edges as walls (`sensors.build_virtual_world`). Two things keep the path around the object off them:
- **Virtual readings**: while an object is in front or an avoidance is running, `navigate()` adds the readings the
  sensors *would* give if the black obstacles and the arena edges were walls (the larger of the real and virtual
  reading, sensor by sensor). They count in the side choice (the side where the sensors read less).
- **A check of the path** (`path_is_free`): the sensors only see ~7 cm, the path around the object goes ~10 cm to
  the side. So before it starts, `plan()` checks, in the virtual world, the robot's body every 15 mm along the legs
  on the chosen side; if it would touch a black obstacle or leave the arena, the other side is taken; if neither
  has room, the robot turns towards the object until it is beside it, and gives up. The cylinder is not put on the
  map, so the FSM's new path can lead back to it (back and forth until the time limit in simulation): the cylinders
  must be placed with room on at least one side.
- **The virtual readings never locate the cylinder**: on a test, a black obstacle's virtual reading was stronger
  than the cylinder's real one and placed the centre 20 cm off. The real readings are kept apart (`real_prox`):
  the cylinder is detected and located with them only.

The cylinders must be placed ~20 cm from the black obstacles and the arena edges, on at least one side.

---

## 5. Why not the potential field

The course itself lists its main weakness: *"local minima problem exists → can result in oscillations
or dead-locks"*, *"usually incomplete"*, *"more complex if the robot cannot be considered as a point
mass"* (slide 72), and the *"problem of combination between attraction to a target and repulsion from the
obstacles"* (slide 30). In our project:

- **A cylinder placed straight on the path**, the target right behind it: the attraction points forward and
  the repulsion straight back. Their sum has no sideways part: the robot stops or wobbles (dead-lock).
- **Short-range sensors**: the repulsion is zero until ~7 cm, then grows fast: late, sharp reactions; and
  nothing senses the side of the robot next to the wheels.
- **No explicit end**: the field never says *"the obstacle is passed"*, but the FSM needs that moment to
  replan the path.

**What we give up:** smoother trajectories, and obstacles of any shape (ours must be the cylinder).

---

## 6. Why not Bug1, the Pledge algorithm, or following the boundary with the sensors

- **Bug1** (ex. 3) circles the obstacle completely before leaving: a full lap instead of one side.
- **Pledge** solves the traps of concave obstacles; ours is convex.
- **Following the boundary with the sensors** (ex. 2, our first version): it works with obstacles of any
  shape, but it cannot be tight: the side sensors look 40° forward, so the robot must stay ~5 cm away to keep
  seeing the obstacle, and it needed many extra rules (corners, side memory, lap detection). Knowing the
  shape, the path is computed once and driven with the pose, tighter, and with a simpler code: one state
  machine, no rules for corners, side memory or laps.
- **A circle around the object** (our previous version, branch `local_nav_v1`): smooth, but its steering law
  (tangent, then the circle, then a return angle) was harder to tune and to explain than turns and straight lines.

---

## 7. Known limitations

- **Only our object**: an obstacle of another size is passed at the wrong distance (a larger one could be
  touched). We use only our 65 mm objects.
- **The gap depends on the sensor table**: the centre is placed from the readings. The reading/distance
  table is measured on the printed cylinder (`local_navigation_test.ipynb`, section 4).
- **The moves rely on the pose**: with the camera hidden, the odometry drifts during one avoidance (~20 s).
  On a robot tested alone (dead reckoning only), a constant offset of one wheel's measured speed makes it drift
  in one direction: it went around better on one side than on the other, though the code is symmetric. The
  filter with the camera corrects the heading at every frame.
- **The left and right sensors do not read exactly the same** on a Thymio: the centre is placed a bit worse on
  one side. The reading/distance table is one table for all the sensors.
- **Two objects close together**: a second object met while going around the first is not looked for
  (`CHECK_OTHER_OBJECTS = False`: on the robot, a first centre estimate ~4 cm off made the same cylinder look
  like a second one). Keep the objects apart.
- **The loop runs at about 4 Hz on the robot** (recorded runs of `main.py`): the turns move further between two
  steps than at 10 Hz, hence the slower turns near the target angle (`K_TURN`, `TURN_MIN_SPEED`); the results
  above are simulated at the same 4 Hz.

---

## 8. Place in the architecture

This follows the course's hybrid architecture (slide 6): deliberative path planning on top, reactive
obstacle avoidance below, and a supervisory layer between them: the FSM, *follow path* ⇄ *go around the
cylinder* → *replan*, plus *kidnapping* (ground sensors).

---

## References

- F. Mondada, *Mobile Robots 4/5 – Navigation*, MICRO-452, EPFL, 2025–2026: slides 6, 8, 23–30, 69–72.
- *Project presentation* and *Common pitfalls*, MICRO-452, EPFL, 2026.
- V. Lumelsky, A. Stepanov, "Path-planning strategies for a point mobile automaton moving amidst unknown
  obstacles of arbitrary shape", *Algorithmica*, 1987 (Bug1, Bug2).
- H. Abelson, A. diSessa, *Turtle Geometry*, MIT Press, 1980 (Pledge algorithm).
- O. Khatib, "Real-time obstacle avoidance for manipulators and mobile robots", *International Journal
  of Robotics Research*, 1986 (potential field).
