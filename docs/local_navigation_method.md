# Local navigation — choice of the method

**Our obstacle:** all the physical obstacles of the project are the same 3D-printed cylinder (3 copies),
radius 65 mm, height 45 mm, light matte plastic.

**Our method:** the shortest way around it. When the cylinder is detected, the robot turns on the spot to the
tangent of a circle of fixed radius around it, drives straight onto the circle, along it, straight back onto the
line it was following behind the cylinder, and turns back to the heading it had before. This is **Bug2** (example 4 of the course's obstacle avoidance strategies, slides *Mobile Robots
4/5 – Navigation*, slide 29), made for a known obstacle: Bug2 follows the obstacle's boundary and leaves when
it gets back to the start–goal line; here the boundary is a known circle, and the line is the one the robot
was following.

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
- **5 front infrared proximity sensors** (`prox.horizontal[0..4]`). Range ~11 cm; the reading is 0 or
  between ~1000 (far) and ~4500 (touching), and depends on the colour and material of the obstacle. They
  look 40° to each side at most: **nothing senses the side of the robot next to the wheels**.
- **A pose estimate at every step** (camera + odometry in the filter, or odometry alone when the camera
  is hidden).
- **A global path** and the map of the black obstacles, which the FSM can check.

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
| **Ex. 4 (Bug2)** – follow on one side, leave when crossing the start–goal line (slide 29) | back on the line | brings the robot back onto its path | general obstacles: needs a boundary follower; **ours: the boundary is a known circle** |
| **Local mapless potential field** – sensor readings as repulsive forces, goal as attractive force (slides 30, 69–72) | none: no states | little code, smooth | local minima → dead-lock in front of an obstacle placed on the path (slide 72); see §5 |

---

## 3. Our method: Bug2 around a known circle, by the shortest way

The algorithm (`LocalNavigator.step()`, called at every control step, ~10 Hz) is a small state machine, with
the same structure as the course's solution of session 4 (a state variable, thresholds to change state, one
behaviour per state):

```
IDLE --(a front sensor sees the cylinder)--> TURN --(pointing along the tangent)--> AROUND
 ^                                                                                    |
 |                                                          (turned back as much as it turned away)
 |                                                                                    v
 +--(same heading as at the start: finished = True)-- ALIGN <--(on its line)-- BACK --+
```

The path is the shortest way around a circle: a tangent onto it, an arc, the other tangent back to the line,
then a turn on the spot to the first heading.

```
  path ─────────●P ─ ─ ─ ─ ─ ─ ─( O )─ ─ ─ ─ ─ ─ ─ Q●───────── path
                  ╲                               ╱
           tangent  ╲                           ╱  tangent        at Q: turn on the spot back
                      `──────── arc ──────────´                   to the heading it had at P
```

1. **Detect** (`IDLE`): a front sensor reads more than 2400 (outer sensors: 3000), about 60 mm. Far enough
   to turn on the spot without touching it (the front of the robot sweeps 80 mm around the wheel axle).
   The reading gives the distance to the surface; with the known radius, **the position of the centre**. The
   robot remembers its pose *P*: the line to come back to and the heading to end with.
2. **Turn on the spot** (`TURN`), away from the cylinder, until the robot points along the **tangent** to the
   circle of radius *r* around the centre: the centre is then seen at asin(*r*/*d*) on the side, *d* being the
   distance from the wheel axle to the centre (head-on about 40°). While the robot turns, its sensors sweep across
   the cylinder and see more points of its surface: the centre is re-estimated as the point at 65 mm from all of
   them (each point "votes" for the place 65 mm behind it; the votes are averaged). Seen from the side, a single
   reading is up to ~2 cm off; with the votes, at most ~13 mm in simulation. Only the real readings are used
   here, never the FSM's virtual ones (§4).
   **Side**: where the sensors read less (the free side). The FSM also checks with the map that the half
   circle on that side stays clear of the black obstacles and of the arena edges; otherwise the other side;
   if neither has room, the robot only turns until the cylinder is on its side, and gives up: the FSM plans
   another way (§4).
3. **Go around** (`AROUND`): straight along the tangent onto the circle, then along it (radius 136 mm from the
   centre to the wheel axle). **Why with the pose and not with the sensors:** for a tight circle the cylinder is
   beside the wheels, where no sensor sees. The steering keeps the centre at the wanted angle: asin(*r*/*d*) far
   from the circle (a straight line), 90° minus a correction proportional to the distance error close to it, plus
   the steering of a circle of that radius. The points the sensors still see keep refining the centre. Safety: a
   front reading above 4300 (~13 mm) widens the circle by 10 mm, 30 mm at most.
   **Leave the circle** when the robot has turned past its original direction by **the angle it turned away in
   step 2**: by symmetry it is then on the other tangent, pointing at *Q*, the start point mirrored behind the
   cylinder, on its line.
4. **Back** (`BACK`): drive straight to *Q*.
5. **Align** (`ALIGN`): turn on the spot to the heading it had at *P*. The robot is on its path, behind the
   cylinder, pointing the same way as before.
6. **Hand over**: `finished = True`, with the estimated centre. The FSM adds the whole cylinder to its map (a
   circle of 65 mm around that centre: the sensors only saw part of it), then resumes the old path (the robot
   is back on it) or replans from the current pose. If the waypoint was on the cylinder (closer than 131 mm to
   its centre), `target_blocked = True`: the FSM replans instead of resuming.

A first version turned 90° and drove a half circle at a fixed radius; with the robot ~20 cm from the centre after
the turn, it spiralled onto the circle and went much wider than planned. The tangent is both shorter and tighter.

**How tight:** the wheel axle follows a circle of radius 65 + 56 (half the robot's width) + `ORBIT_GAP`, the
planned gap. The circle can never be smaller than 121 mm (contact).

| `ORBIT_GAP` (planned) | Circle radius $r$ | Normal noise: min / median gap | Strong noise: min / median gap | Collisions |
|---|---|---|---|---|
| 10 mm | 131 mm | 0.7 / 4 mm | 1.2 / 6 mm | 0 |
| **15 mm** | **136 mm** | **6 / 10 mm** | **4 / 10 mm** | **0** |
| 20 mm | 141 mm | 12 / 15 mm | 6 / 16 mm | 0 |
| 25 mm | 146 mm | 17 / 21 mm | 14 / 20 mm | 0 |

(Normal noise: proximity readings ± 60, pose ± 5 mm / 1.7°; strong: ± 120, ± 10 mm / 2.9°. 7 scenarios × 3
seeds.) at 10 mm the robot comes within 1 mm of the cylinder, at 15 mm it keeps at least 4–6 mm with the noise and 10 mm on median, which leaves room for the errors of the real robot. The simulated gap is a few mm smaller than planned: the wide beam of the sensors makes the
surface look a bit closer, and the robot cuts slightly inside the circle where the tangent meets it. On the robot:
start at 15, go to 20 if it ever touches.

**How far from the path:** at most about the radius (~14 cm) around the cylinder, then the robot is back on its
line. This is what keeps it off the black obstacles beside the path, together with the FSM's check against the map.

**In simulation** (`simulation.py`, 9 scenarios: head-on, 40 and 90 mm to the side, grazing, diagonal path,
two cylinders, waypoint behind or on the cylinder; and 25 positions from 12 cm on one side of the path to
12 cm on the other): all 9 scenarios (on the path, 40 or 90 mm beside it, grazing, diagonal path, two cylinders, waypoint behind or on the cylinder), with and without noise, reach the target without collision (27/27 runs; smallest gap 6 mm, normal noise). Over 25 positions from 12 cm on one side of the path to 12 cm on the other: gap 5–18 mm (median 10 mm), at most 15 cm off the path. Through the whole FSM (global path + motion control + this local navigation): a cylinder on the path is passed with a gap of 10 mm; a cylinder closing a passage next to a black obstacle makes the robot take the other passage, 22 mm from the black obstacle.

**How it meets slide 8:** *sensor readings* (detection, centre of the cylinder, side, safety), *kinematics*
(turns on the spot, tangent lines and a circle the differential drive can follow, body size in the radius), *goal
direction* (the robot comes back onto the line towards its waypoint, with its heading).

---

## 4. The 2D obstacles of the map and the arena edges

The black obstacles are flat: the proximity sensors do not see them. Two things keep the path around the cylinder off them:
- **The FSM's virtual readings** (Baptiste): while the local navigation decides and avoids, the FSM adds the
  readings the sensors *would* give if the black obstacles and the arena edges were walls. They count in the
  side choice (the side where the sensors read less).
- **The FSM's check of the half circle** (`RobotFSM._half_circle_free`): the sensors only see ~11 cm, the
  path around the cylinder goes ~14 cm to the side. So before it starts, the FSM checks, with the map, the robot's
  body every 15° along the half circle on the chosen side (the path stays inside it); if it would touch a black
  obstacle or leave the arena, the other side is taken; if neither has room, the robot turns towards the cylinder
  (its front clears it: it was detected far enough) until the cylinder is on its side, and gives up; the cylinder is added to the map and the FSM plans another way
  (simulation: a cylinder closing a passage next to a black obstacle → the robot takes the other passage).
- **The virtual readings never locate the cylinder**: on a test, a black obstacle's virtual reading was stronger
  than the cylinder's real one and placed the centre 20 cm off. The FSM now also gives the real readings
  (`real_prox`): the cylinder is detected and located with them only.

On presentation day, keep the cylinders ~15–20 cm from the black obstacles so that both sides have room.

---

## 5. Why not the potential field

The course itself lists its main weakness: *"local minima problem exists → can result in oscillations
or dead-locks"*, *"usually incomplete"*, *"more complex if the robot cannot be considered as a point
mass"* (slide 72), and the *"problem of combination between attraction to a target and repulsion from the
obstacles"* (slide 30). In our project:

- **A cylinder placed straight on the path**, the target right behind it: the attraction points forward and
  the repulsion straight back. Their sum has no sideways part: the robot stops or wobbles (dead-lock), the
  most likely demo situation.
- **Short-range sensors**: the repulsion is zero until ~11 cm, then grows fast: late, sharp reactions; and
  nothing senses the side of the robot next to the wheels.
- **No explicit end**: the field never says *"the obstacle is passed"*, but the FSM needs that moment to
  resume or replan the path.

**What we give up:** smoother trajectories, and obstacles of any shape (ours must be the cylinder).

---

## 6. Why not Bug1, the Pledge algorithm, or following the boundary with the sensors

- **Bug1** (ex. 3) circles the obstacle completely before leaving: a full circle instead of about half.
- **Pledge** solves the traps of concave obstacles; ours is convex.
- **Following the boundary with the sensors** (ex. 2, our first version): it works with obstacles of any
  shape, but it cannot be tight: the side sensors look 40° forward, so the robot must stay ~5 cm away to keep
  seeing the obstacle, and it needed many extra rules (corners, side memory, lap detection). Knowing the
  shape, the circle is followed with the pose, tighter, and with a simpler code: one state machine, no rules for
  corners, side memory or laps.

---

## 7. Known limitations

- **Only our cylinder**: an obstacle of another size is circled at the wrong distance (a larger one could
  be touched). We use only the printed cylinders.
- **The gap depends on the sensor table**: the centre is placed from the readings. The reading/distance
  table is measured on the printed cylinder (`local_navigation_test.ipynb`, section 4).
- **The circle relies on the pose**: with the camera hidden, the odometry drifts during one avoidance (~10 s).
  On a robot tested alone (dead reckoning only), a constant offset of one wheel's measured speed makes it drift
  in one direction: it went around better on one side than on the other, though the code is symmetric. The
  filter with the camera corrects the heading at every frame.
- **The left and right sensors do not read exactly the same** on a Thymio: the centre is placed a bit worse on
  one side. The reading/distance table is one table for all the sensors.
- **Two cylinders closer than ~30 cm**: the second one can be met around the first; the robot then ends the
  first avoidance (another obstacle in front) and starts the next one, and strays more from its path.

---

## 8. Place in the architecture

This follows the course's hybrid architecture (slide 6): deliberative path planning on top, reactive
obstacle avoidance below, and a supervisory layer between them: the FSM, *follow path* ⇄ *go around the
cylinder* → *resume or replan*, plus *kidnapping* (ground sensors).

---

## References

- F. Mondada, *Mobile Robots 4/5 – Navigation*, MICRO-452, EPFL, 2025–2026: slides 6, 8, 23–30, 69–72.
- *Project presentation* and *Common pitfalls*, MICRO-452, EPFL, 2026.
- V. Lumelsky, A. Stepanov, "Path-planning strategies for a point mobile automaton moving amidst unknown
  obstacles of arbitrary shape", *Algorithmica*, 1987 (Bug1, Bug2).
- H. Abelson, A. diSessa, *Turtle Geometry*, MIT Press, 1980 (Pledge algorithm).
- O. Khatib, "Real-time obstacle avoidance for manipulators and mobile robots", *International Journal
  of Robotics Research*, 1986 (potential field).
