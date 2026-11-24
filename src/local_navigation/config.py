"""Tuning constants of the local navigation (obstacle avoidance).

All proximity values are raw Thymio `prox.horizontal` readings (0 = nothing, ~4500 = touching).
All speeds are Thymio motor units (the calibration converts them to mm/s, ~0.35 mm/s per unit).

The thresholds were tuned in the simulator (src/local_navigation/simulation.py) with the sensor model of
sensors.py. They must be checked on the real robot with notebooks/local_navigation_test.ipynb.
"""
from dataclasses import dataclass


@dataclass
class LocalNavConfig:
    # --- Detection: start avoiding when one front sensor exceeds its threshold -------------------
    # prox.horizontal[0..4] = left, front-left, front, front-right, right. The outer sensors look 40°
    # to the side, so they only trigger when really close: an obstacle we are passing by is not one
    # we are about to hit.
    enter_thresholds: tuple = (3000, 2300, 2000, 2300, 3000)
    # A real reading is 0 or >= ~1000 (sensors.py): "below 1000" means "nothing within ~11 cm".
    exit_threshold: float = 1000.0   # front sensors all below this = the way ahead is clear

    # --- Wall following (written for "obstacle on the left", mirrored for the right) -------------
    wall_setpoint: float = 1800.0    # wanted reading of the wall-side sensors (~50 mm gap)
    wall_lost: float = 500.0         # below this (in practice: reading 0) the wall is lost: corner
    front_block: float = 2600.0      # front reading above which we pivot in place
    too_close: float = 3900.0        # front reading above which we back off

    follow_speed: float = 90.0       # forward speed while following the wall
    lost_speed: float = 70.0         # forward speed while curving around a corner
    lost_turn: float = 35.0          # wheel speed difference / 2 while curving (radius ~ 90 mm)
    # Sensor 0 looks 40° forward, so it loses the wall ~11 cm before the body has passed the corner:
    # first drive straight this far, then curve (otherwise the side of the robot hits the corner).
    corner_straight_mm: float = 130.0
    speed_factor: float = 0.35       # mm/s per Thymio unit, only to estimate that distance
    pivot_turn: float = 80.0         # wheel speed while pivoting away from a front obstacle
    backup_speed: float = 50.0       # reverse speed when too close
    k_wall: float = 45.0             # gain on the normalised wall error, too close (turn away)
    k_wall_in: float = 15.0          # same, too far (turn towards the wall): gentler
    k_front: float = 60.0            # gain pushing away from what is in front
    max_turn: float = 90.0

    # --- Leaving the obstacle --------------------------------------------------------------------
    # With a pose and a target: leave when the target is no longer on the obstacle side
    # (bearing on the free side, small margin) and nothing is in front.
    leave_bearing: float = 0.10      # rad
    min_avoid_dist: float = 60.0     # mm travelled before we may leave (not while pivoting)
    max_avoid_dist: float = 2500.0   # mm; beyond this give up and ask for a replan (dead end)
    # The target (waypoint) is under/against the obstacle: while following the wall we came within
    # target_blocked_radius of it and are now moving away from it again (it was passed without being
    # reachable), or we went once around the obstacle. Report it: the caller skips that waypoint.
    # (A reachable target keeps getting closer until the leave rule fires.)
    target_blocked_radius: float = 250.0   # mm
    target_passed_margin: float = 30.0     # mm the distance must grow again above its minimum
    max_lap_angle: float = 6.0             # rad of heading change while avoiding (~ one lap)
    # Without a pose (reactive mode, robot tested alone): leave after this long with nothing seen.
    clear_time: float = 1.0          # s
    min_avoid_time: float = 1.0      # s
    max_avoid_time: float = 90.0     # s

    # --- Side choice -----------------------------------------------------------------------------
    w_sensor_side: float = 1.2       # weight of "which side the obstacle is on" in the sensors
    w_bearing_side: float = 0.5      # weight of "which side the target is on"
    side_memory_mm: float = 200.0    # re-entering within this distance of the last exit keeps the side
    side_memory_s: float = 4.0       # same, in time, when there is no pose

    # --- Kidnapping: the robot is picked up (ground sensors) --------------------------------------
    # prox.ground.delta (2 values, left and right): light reflected by the surface under the robot,
    # 0..1023 (course tutorial). High on the floor, about 0 in the air.
    #
    # TODO (next robot session): ground_threshold = 50 is an ESTIMATE, not measured. To measure it:
    #   1. Thymio Suite open (Aseba Studio closed or robot unlocked), robot plugged in, on the arena.
    #   2. notebooks/local_navigation_test.ipynb: run sections 0, 2, 3, then section 5b. The robot does
    #      not move. During the 30 s:
    #        a. leave it on the white paper                      -> must print "on the floor"
    #        b. put it on a black obstacle, then on a marker     -> must STILL print "on the floor"
    #        c. lift it (a few cm)                               -> "KIDNAPPED" within 0.2 s
    #        d. put it back down                                 -> "kidnapping finished" after 1 s
    #   3. At the end it prints "lowest reading on the floor" (L) and "highest reading in the air" (H).
    #      Pick a value between the two, closer to H: e.g. H + (L - H) / 3. If b. printed "KIDNAPPED",
    #      the threshold is too high: lower it below the readings printed on black.
    #   4. Write the value below, rerun section 5b to check a. to d., and note L and H here for the report.
    ground_threshold: float = 50.0   # both sensors below this = no floor under the robot
    lifted_time: float = 0.2         # s without floor before kidnapping_detected (ignores a bump)
    on_floor_time: float = 1.0       # s back on the floor before kidnapping_finished: the robot is put
                                     # down and still, and the camera and the filter relocalise it

    default_dt: float = 0.1          # s, used when step() gets no dt and cannot measure it
    # (prox.horizontal is updated at 10 Hz, so a 0.1 s control period uses every new reading)
