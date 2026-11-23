# Local navigation — choice of the method

**Choice:** obstacle following with a *"go to the goal as soon as its direction is free"* leave rule.
This is example 2 of the course's obstacle avoidance strategies (slides *Mobile Robots 4/5 – Navigation*,
slide 25). We added a few rules for the problems of our set-up: choosing the side, the Thymio's corners,
a waypoint under the obstacle, dead ends, and the hand-over to global navigation.

This note explains the choice against the other local navigation methods of the course: examples 1–4,
the Pledge algorithm and the potential field. Implementation: `src/local_navigation/`
(see its `README.md`). Tests: `notebooks/local_navigation_test.ipynb`.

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
- **5 front infrared proximity sensors** (`prox.horizontal[0..4]`). Range ~10–13 cm, and the reading
  depends on the colour and material of the obstacle. The sensors look 40° to each side at most:
  **nothing senses the side of the robot next to the wheels**, and nothing beyond ~13 cm.
- **A pose estimate at every step** (filtering: camera + odometry, or odometry alone when the camera is
  hidden). So the bearing to the target is known continuously, which the course's strategies 2–4 and
  the Pledge algorithm assume.
- **A global path** (visibility graph + A*/Dijkstra) and a static map that can be replanned on cheaply.

**What the course says a good obstacle avoidance method must take into account** (slide 8):
*the sensor readings, the kinematics/dynamics of the robot, and the overall goal direction*. It should
also run as an independent task at high frequency.

---

## 2. The methods seen in the course

| Method (course slide) | How the robot leaves the obstacle | + | − in our project |
|---|---|---|---|
| **Ex. 1** – follow the obstacle, go to the goal when it is *visible* again (slide 23) | goal direction visible | very simple | local traps (slide 24); "visible" needs a long-range sensor, which the Thymio does not have |
| **Ex. 2** – follow the obstacle, go to the goal as soon as its direction is *free*, bearing updated by odometry (slide 25) | goal direction free | simple, short detours, uses the pose we already have | trap with spiral/G-shaped obstacles (slide 26) |
| **Pledge** – like ex. 2, but leave only when the angle turned is back to 0, not ±360° (slide 27) | goal direction free **and** turning counter = 0 | escapes the ex. 2 trap | longer detours; the counter must be integrated precisely over the whole avoidance |
| **Ex. 3 (Bug1)** – circle the obstacle completely, leave at the point closest to the goal (slide 28) | after a full lap, at the closest point | complete: always finds the way if there is one | **always a full lap** of every obstacle: very slow on the Thymio (~30–60 s per obstacle), long odometry drift |
| **Ex. 4 (Bug2)** – follow on one side, leave when crossing the start–goal line (slide 29) | on the start–goal line, closer to the goal | more efficient than Bug1; brings the robot back onto the planned line | needs the line, and the detour is longer than ex. 2 (it must go around to the line); inefficient cases remain |
| **Local mapless potential field** – sensor readings as repulsive forces, goal as attractive force (slides 30, 69–72) | none: no states, the forces just add up | very little code, smooth trajectories | local minima → oscillations or dead-locks, incomplete, harder when the robot is not a point mass (slide 72); see §4 |

A purely reactive sensor-to-motor mapping (Braitenberg-like weights or a small neural network) belongs
to the same family as the potential field: it reacts to what the sensors see now and has no memory, so it
has the same local minima.

---

## 3. Our method: example 2 + rules for our set-up

The algorithm (`LocalNavigator.step()`, called at every control step, ~10 Hz, no I/O):

1. **Detect**: an obstacle is in the way when a front sensor exceeds its threshold. The outer sensors
   need a closer obstacle, so passing *next to* an obstacle does not trigger an avoidance.
2. **Choose the side** to go around (the course's strategies follow "always on the left (or right)"):
   keep the obstacle on the side where the sensors see more of it, or, when it is centred, go around on
   the side of the target. *Side memory:* if the robot hits an obstacle again just after leaving one, it
   keeps the same side, so it cannot go back and forth between both sides.
3. **Follow the obstacle**: proportional control of the wall-side sensors around a setpoint (~5 cm), and
   pivot when something is in front. *Kinematics/body:* the side sensor looks 40° ahead and loses the wall
   ~11 cm before the body has passed a corner. So at a corner the robot first drives straight ~13 cm,
   then curves around it. Without this rule, the side of the robot hit the corners in simulation.
4. **Leave** (the ex. 2 rule, written with the pose): leave when the **bearing to the target is no longer
   on the obstacle side** (target ahead or on the free side) **and the front sensors see nothing**.
   From there, heading for the target moves *away* from the obstacle.
5. **Hand over to global navigation**: the step where the avoidance ends returns `finished`. The main
   loop **adds the obstacle seen to the map** (convex hull of the points where the proximity sensors saw
   it) and **replans from the current pose**, because the detour may have passed some waypoints, and
   because the obstacle may close the passage of the old path (without it on the map, the new path would go
   through it again). This answers the course pitfall *"how to go back to global navigation"*.
6. **Waypoint under the obstacle** (the other course pitfall): the ex. 2 rule never fires, because the
   waypoint stays on the obstacle side. We detect it in two ways:
   - the robot came within 25 cm of the waypoint and is moving away from it again;
   - it made a full lap of the obstacle (the Bug1 idea, used only as a detector).

   Then the avoidance ends (`target_blocked`): the obstacle is added to the map and the path replanned;
   the waypoint, now inside the grown obstacle, is no longer in the graph.
7. **Dead end**: after 2.5 m (or 90 s) of following, give up and replan.

**How it meets slide 8:** it uses the *sensor readings* (detection, wall following), the *kinematics*
of the robot (differential-drive commands, body shape at corners), and the *goal direction* (side choice,
leave rule). It runs at every control step.

**In simulation** (`src/local_navigation/simulation.py`, 12 scenarios: boxes head-on/offset/rotated, wide wall,
cylinders, two obstacles, waypoint under the obstacle):
- 12/12 runs without noise and 36/36 with sensor noise reach the target without collision;
- the smallest gap between the robot and an obstacle is 16 mm (median 23 mm).

The real-robot results come from `notebooks/local_navigation_test.ipynb`.

---

## 4. Why not the potential field

The course itself lists its main weakness: *"local minima problem exists → can result in oscillations
or dead-locks"*, *"usually incomplete"*, *"more complex if the robot cannot be considered as a point
mass"* (slide 72). It also notes the *"problem of combination between attraction to a target and
repulsion from the obstacles"* (slide 30). In our project these weaknesses hit the most likely demo
situations:

- **An obstacle placed straight on the path**, with the target right behind it. The attraction points
  forward and the repulsion straight back. Their sum has no sideways part, so the robot slows down and
  stops or wobbles in front of the obstacle (dead-lock). This is exactly what happens when someone puts
  a box on the path during the demo.
- **Wide obstacles**: the same thing over a larger area. The robot slides back and forth along the
  obstacle instead of going around it.
- **Short-range sensors**: with the Thymio's ~10 cm range, the repulsion is zero until the obstacle is
  very close, then grows fast. The result is late, sharp reactions. And nothing senses the side of the
  robot next to the wheels, so the field cannot keep the body away from a corner it is passing.
- **Tuning**: the result depends entirely on the balance between attraction and repulsion. Too much
  attraction and the robot touches the obstacle; too much repulsion and it does not get past. The right
  balance changes with the obstacle size and the approach angle.
- **No explicit end**: the field never says *"the obstacle is passed"*. But our architecture needs that
  moment, to add the obstacle to the map and replan (§3, points 5–6).

The usual fixes (a sideways force, a random push, a "stuck" detector, a fixed preferred side) add the
states and rules that the method was supposed to avoid. A potential field with a fixed preferred side
behaves a lot like obstacle following.

**What we give up:** the potential field is shorter to write and gives smoother trajectories near
small, round obstacles placed beside the path.

---

## 5. Why not Bug1, Bug2 or the Pledge algorithm

- **Bug1** (ex. 3) is the only complete one, but it circles **every** obstacle completely before leaving.
  On the Thymio (~3 cm/s while following), that is 30–60 s per obstacle in a 3-minute demo, and the
  odometry drifts during the lap when the camera is hidden. We use its idea only to *detect* a blocked
  waypoint (one full lap → the avoidance ends and the path is replanned).
- **Bug2** (ex. 4) would be easy for us: the "start–goal line" is the current segment of the global path.
  But it leaves the obstacle only when it is back on that line. Our rule leaves as soon as the way to the
  target is free, which gives a shorter detour, and we replan anyway. Bug2 would only change the leave
  condition in `local_navigator.py`; it is a possible variant if we want the robot to come back exactly
  onto the planned path.
- **Pledge** fixes the trap of ex. 2 with G/spiral-shaped obstacles. We do not need it, because we choose
  the local obstacles (see §6). We already integrate the angle turned during an avoidance (`turned`, used
  for the lap detector), so the Pledge condition could be added to the leave rule if needed.

---

## 6. Known limitations

- **Concave (U-, G- or spiral-shaped) local obstacles** can trap ex. 2 (slide 26), and so our method too.
  The course pitfalls say local navigation *"does not need to be very generic, can be simplified and
  customized to a choice of environment"*. So **we choose simple convex local obstacles** (boxes,
  cylinders, ~10–20 cm). Large concave shapes are only global obstacles, which the planner avoids.
  Safety nets: side memory, and the dead-end limit → replan.
- **Sensor readings depend on the obstacle** (colour, material). The reading/distance table and the
  thresholds are measured on the obstacles used for the demo (`local_navigation_test.ipynb`, section 4).
- **Global obstacles must never reach the sensors**: they are flat, or the planner's safety margin is
  larger than the sensor range.
- **The leave rule relies on the pose**. When the camera is hidden, the odometry drift during one
  avoidance (< 1 m) is small compared with the 6° leave margin.

---

## 7. Place in the architecture

This follows the course's hybrid architecture (slide 6): deliberative path planning on top, reactive
obstacle avoidance below, and a supervisory layer between them. Here the main loop's state machine is
that layer: *follow path* ⇄ *avoid* → *replan*.

---

## References

- F. Mondada, *Mobile Robots 4/5 – Navigation*, MICRO-452, EPFL, 2025–2026: slides 6, 8, 23–30, 69–72.
- *Project presentation* and *Common pitfalls*, MICRO-452, EPFL, 2026.
- V. Lumelsky, A. Stepanov, "Path-planning strategies for a point mobile automaton moving amidst unknown
  obstacles of arbitrary shape", *Algorithmica*, 1987 (Bug1, Bug2).
- H. Abelson, A. diSessa, *Turtle Geometry*, MIT Press, 1980 (Pledge algorithm).
- O. Khatib, "Real-time obstacle avoidance for manipulators and mobile robots", *International Journal
  of Robotics Research*, 1986 (potential field).
- Y. Koren, J. Borenstein, "Potential field methods and their inherent limitations for mobile robot
  navigation", *IEEE ICRA*, 1991.
