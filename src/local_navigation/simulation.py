"""Small 2D simulator to develop and test the local navigation without a robot.

Unicycle robot driven by Thymio wheel speeds, convex polygon obstacles (our cylinder: cylinder()), the 7
horizontal proximity sensors simulated by ray casting + the reading/distance model of sensors.py.

    from src.local_navigation import LocalNavigator
    from src.local_navigation.simulation import World, cylinder, run
    world = World([cylinder(400, 0)])
    result = run(world, LocalNavigator(), start=(0, 0, 0), target=(800, 0))
    result.reached, result.collided, result.min_clearance, result.max_deviation

Demo, from the repository root:
    python -m src.local_navigation.simulation                    # all scenarios in one figure
    python -m src.local_navigation.simulation --scenario "head-on" --animate
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from . import config
from .local_navigator import LocalNavigator, bearing_to
from .sensors import (BODY_CENTER_X, BODY_RADIUS, MAX_RANGE_MM, N_SENSORS, PROX_MIN_READING,
                      SENSOR_POSES, distance_to_prox)

SPEED_FACTOR = 0.35164   # mm/s per Thymio unit (data/calibration/robot_baptiste)
WHEELBASE = 94.61        # mm
CONE_HALF_ANGLE = math.radians(12)   # the IR beam is not a line: 3 rays per sensor


def box(cx, cy, w, h, angle=0.0):
    """Rectangle centred at (cx, cy), rotated by `angle` rad, counter-clockwise vertices."""
    c, s = math.cos(angle), math.sin(angle)
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return pts @ np.array([[c, s], [-s, c]]) + [cx, cy]


def polygon_circle(cx, cy, r, n=16):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def cylinder(cx, cy, r=None, n=48):
    """Our obstacle: the printed cylinder (radius config.OBSTACLE_RADIUS), as a polygon that contains the
    circle (its flat sides are at r, its corners slightly outside: the clearances are on the safe side)."""
    r = config.OBSTACLE_RADIUS if r is None else r
    return polygon_circle(cx, cy, r / math.cos(math.pi / n), n)


def _ray_segment(o, d, a, b):
    """Distance along the ray o + t d (|d| = 1) to segment ab, inf if no hit."""
    e = b - a
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 1e-12:
        return math.inf
    w = a - o
    t = (w[0] * e[1] - w[1] * e[0]) / den
    u = (w[0] * d[1] - w[1] * d[0]) / den
    return t if t >= 0 and 0 <= u <= 1 else math.inf


def _point_polygon_distance(pt, poly):
    """Distance from pt to a convex polygon, negative inside."""
    inside = True
    best = math.inf
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        e = b - a
        if e[0] * (pt[1] - a[1]) - e[1] * (pt[0] - a[0]) < 0:
            inside = False
        t = np.clip(np.dot(pt - a, e) / np.dot(e, e), 0, 1)
        best = min(best, float(np.linalg.norm(pt - (a + t * e))))
    return -best if inside else best


@dataclass
class World:
    obstacles: List[np.ndarray] = field(default_factory=list)   # convex, counter-clockwise, mm

    def raycast(self, origin, angle, max_range=MAX_RANGE_MM):
        o = np.asarray(origin, dtype=float)
        d = np.array([math.cos(angle), math.sin(angle)])
        best = math.inf
        for poly in self.obstacles:
            for i in range(len(poly)):
                best = min(best, _ray_segment(o, d, poly[i], poly[(i + 1) % len(poly)]))
        return best if best <= max_range else math.inf

    def prox(self, pose, noise_std=0.0, rng=None):
        """Simulated prox.horizontal of a robot at pose (x, y, theta)."""
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        out = np.zeros(N_SENSORS)
        for i, (sx, sy, sa) in enumerate(SENSOR_POSES):
            origin = (x + c * sx - s * sy, y + s * sx + c * sy)
            d = min(self.raycast(origin, th + sa + k * CONE_HALF_ANGLE) for k in (-1, 0, 1))
            out[i] = distance_to_prox(d)
        if noise_std > 0:
            rng = rng or np.random.default_rng()
            out = np.where(out > 0, out + rng.normal(0, noise_std, N_SENSORS), out)
            out = np.where(out < PROX_MIN_READING, 0.0, out)    # the real sensor gives 0 or >= ~1000
        return np.clip(np.round(out), 0, 4500)

    def clearance(self, pose):
        """Distance from the robot body to the nearest obstacle (negative = collision)."""
        x, y, th = pose
        centre = np.array([x + BODY_CENTER_X * math.cos(th), y + BODY_CENTER_X * math.sin(th)])
        if not self.obstacles:
            return math.inf
        return min(_point_polygon_distance(centre, poly) for poly in self.obstacles) - BODY_RADIUS


def move(pose, left, right, dt, speed_factor=SPEED_FACTOR, wheelbase=WHEELBASE):
    """Exact unicycle integration of the wheel speeds (Thymio units) over dt."""
    x, y, th = pose
    v = (left + right) / 2 * speed_factor
    w = (right - left) * speed_factor / wheelbase
    if abs(w) < 1e-9:
        return (x + v * dt * math.cos(th), y + v * dt * math.sin(th), th)
    r = v / w
    th2 = th + w * dt
    return (x + r * (math.sin(th2) - math.sin(th)), y - r * (math.cos(th2) - math.cos(th)),
            (th2 + math.pi) % (2 * math.pi) - math.pi)


def goto_command(pose, target, speed=120.0, k_turn=150.0, max_turn=120.0):
    """Placeholder go-to-point controller (motion control is not written yet): (left, right)."""
    beta = bearing_to(pose, target)
    turn = float(np.clip(k_turn * beta, -max_turn, max_turn))
    forward = speed * max(math.cos(beta), 0.0)
    return forward - turn, forward + turn


def plot_run(world, start, targets, result, ax=None, title=""):
    """Obstacles + trajectory coloured by who drives (blue: go to target, orange: avoidance)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    ax = ax or plt.gca()
    for poly in world.obstacles:
        ax.add_patch(Polygon(poly, color="0.35"))
    p = result.poses
    for i in range(len(p) - 1):
        ax.plot(p[i:i + 2, 0], p[i:i + 2, 1], color="tab:orange" if result.active[i + 1] else "tab:blue",
                lw=2)
    ax.plot(*start[:2], "ko")
    targets = [targets] if np.ndim(targets) == 1 else list(targets)
    for k, tg in enumerate(targets):
        ax.plot(*tg, "g*" if k == len(targets) - 1 else "gx", ms=12)
    status = "reached" if result.reached else "NOT reached"
    status += ", COLLISION" if result.collided else f", gap {result.min_clearance:.0f} mm"
    status += f", off path {result.max_deviation:.0f} mm"
    ax.set_title(f"{title}\n{status}" if title else status, fontsize=9)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    return ax


@dataclass
class SimResult:
    poses: np.ndarray            # (N, 3)
    active: np.ndarray           # (N,) local navigation driving
    events: list                 # (time, text)
    reached: bool
    collided: bool
    min_clearance: float
    time: float
    max_deviation: float = 0.0   # largest distance from the straight line start -> first waypoint (mm)


def run(world: World, navigator: LocalNavigator, start: Sequence[float],
        target: Optional[Sequence[float]] = None, dt: float = 0.1, max_time: float = 120.0,
        goal_tol: float = 30.0, noise_std: float = 0.0, seed: int = 0,
        cruise_speed: float = 110.0, waypoints: Optional[Sequence] = None,
        pose_noise: Sequence[float] = (0.0, 0.0)) -> SimResult:
    """Drive to `target`, or through `waypoints` (go-to-point + local navigation), like the main
    loop: a waypoint is passed when reached, or skipped when local navigation reports it
    blocked by an obstacle. Without target: straight ahead.
    noise_std: noise of the proximity readings; pose_noise: (mm, rad) noise of the pose given to the
    local navigation (camera + filter error). cruise_speed 110: the cruise speed of motion control."""
    rng = np.random.default_rng(seed)
    pose = tuple(float(v) for v in start)
    targets = list(waypoints) if waypoints is not None else ([target] if target is not None else [])
    i = 0
    target = targets[0] if targets else None
    line = (np.array(pose[:2]), np.array(targets[0], dtype=float)) if targets else None
    max_dev = 0.0
    poses, active, events = [pose], [False], []
    min_clear = world.clearance(pose)
    reached = False
    t = 0.0
    while t < max_time:
        prox = world.prox(pose, noise_std, rng)
        seen = None
        if target is not None:
            seen = (pose[0] + rng.normal(0, pose_noise[0]), pose[1] + rng.normal(0, pose_noise[0]),
                    pose[2] + rng.normal(0, pose_noise[1])) if pose_noise[0] or pose_noise[1] else pose
        cmd = navigator.step(prox, pose=seen, target=target, dt=dt, can_skip=i < len(targets) - 1)
        if cmd.reason:
            events.append((round(t, 1), f"{'start' if cmd.active else 'end'}: {cmd.reason}"
                                        f" (side {cmd.side})"))
        if cmd.target_blocked and i < len(targets) - 1:
            i += 1
            target = targets[i]
            events.append((round(t, 1), f"skip to waypoint {i}"))
        if cmd.active:
            left, right = cmd.left, cmd.right
        elif target is not None:
            left, right = goto_command(pose, target, speed=cruise_speed)
        else:
            left, right = cruise_speed, cruise_speed
        pose = move(pose, left, right, dt)
        t += dt
        poses.append(pose)
        active.append(cmd.active)
        min_clear = min(min_clear, world.clearance(pose))
        if line is not None:
            a, b = line
            u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            max_dev = max(max_dev, abs(float(np.cross(u, np.array(pose[:2]) - a))))
        if target is not None and math.dist(pose[:2], target) < goal_tol:
            if i == len(targets) - 1:
                reached = True
                break
            i += 1
            target = targets[i]
    return SimResult(np.array(poses), np.array(active), events, reached, min_clear < 0,
                     min_clear, t, max_dev)


# ---------------------------------------------------------------------- scenarios and demo
# name: (obstacles, start pose (x, y, theta), waypoints). Also used by the tests.
# Our obstacle is always the cylinder (config.OBSTACLE_RADIUS). Robot from (0, 0) facing +x unless written,
# path straight to (800, 0). "offset N": the cylinder is N mm beside the path (it would hit it up to
# OBSTACLE_RADIUS + ROBOT_HALF_WIDTH = 121 mm).
SCENARIOS = {
    "head-on": (World([cylinder(400, 0)]), (0.0, 0.0, 0.0), [(800.0, 0.0)]),
    "offset left 40": (World([cylinder(400, 40)]), (0.0, 0.0, 0.0), [(800.0, 0.0)]),
    "offset right 40": (World([cylinder(400, -40)]), (0.0, 0.0, 0.0), [(800.0, 0.0)]),
    "offset left 90": (World([cylinder(400, 90)]), (0.0, 0.0, 0.0), [(800.0, 0.0)]),
    "grazing 115": (World([cylinder(400, -115)]), (0.0, 0.0, 0.0), [(800.0, 0.0)]),
    "diagonal path": (World([cylinder(400, 0)]), (0.0, -230.0, math.atan2(230, 400)), [(800.0, 230.0)]),
    "two cylinders": (World([cylinder(300, 0), cylinder(650, 30)]), (0.0, 0.0, 0.0), [(950.0, 0.0)]),
    "waypoint behind it": (World([cylinder(400, 0)]), (0.0, 0.0, 0.0), [(560.0, 0.0), (900.0, 0.0)]),
    "waypoint on it": (World([cylinder(400, 0)]), (0.0, 0.0, 0.0), [(400.0, 0.0), (800.0, 0.0)]),
}


def run_scenario(name, noise_std=0.0, seed=0, navigator=None, pose_noise=(0.0, 0.0), cruise_speed=110.0):
    world, start, waypoints = SCENARIOS[name]
    return run(world, navigator or LocalNavigator(), start, waypoints=waypoints, noise_std=noise_std,
               seed=seed, pose_noise=pose_noise, cruise_speed=cruise_speed)


def plot_scenarios(names=None, noise_std=0.0, cols=3, verbose=True, pose_noise=(0.0, 0.0)):
    """Run scenarios and draw them in one figure. Returns (figure, {name: SimResult})."""
    import matplotlib.pyplot as plt
    names = list(names or SCENARIOS)
    cols = min(cols, len(names))
    rows = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.6 * rows), squeeze=False)
    results = {}
    for ax, name in zip(axes.flat, names):
        world, start, waypoints = SCENARIOS[name]
        results[name] = run_scenario(name, noise_std, pose_noise=pose_noise)
        plot_run(world, start, waypoints, results[name], ax=ax, title=name)
        if verbose:
            print(f"{name:28s}", results[name].events)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.suptitle("Local navigation in simulation (blue: go to target, orange: around the cylinder)")
    fig.tight_layout()
    return fig, results


def animate(name, noise_std=0.0, step=4):
    """Replay one scenario with the robot body and its 5 front sensor beams."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    world, start, waypoints = SCENARIOS[name]
    result = run_scenario(name, noise_std)
    fig, ax = plt.subplots(figsize=(9, 6))
    plot_run(world, start, waypoints, result, ax=ax, title=name)
    body = Circle((0, 0), BODY_RADIUS, fill=False, color="k")
    ax.add_patch(body)
    beams = [ax.plot([], [], "r-", lw=1)[0] for _ in range(5)]
    p = result.poses
    ax.set_xlim(p[:, 0].min() - 150, max(p[:, 0].max(), max(w[0] for w in waypoints)) + 150)
    ax.set_ylim(p[:, 1].min() - 200, p[:, 1].max() + 200)
    for x, y, th in p[::step]:
        c, s = math.cos(th), math.sin(th)
        body.center = (x + BODY_CENTER_X * c, y + BODY_CENTER_X * s)
        for line, (sx, sy, sa) in zip(beams, SENSOR_POSES[:5]):
            ox, oy = x + c * sx - s * sy, y + s * sx + c * sy
            line.set_data([ox, ox + MAX_RANGE_MM * math.cos(th + sa)],
                          [oy, oy + MAX_RANGE_MM * math.sin(th + sa)])
        plt.pause(0.02)
    plt.show()


def main():
    """python -m src.local_navigation.simulation [--scenario NAME] [--noise 80] [--animate] [--save fig.png]"""
    import argparse
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser(description="Local navigation in the simulator (no robot needed).")
    ap.add_argument("--scenario", choices=list(SCENARIOS), help="one scenario (default: all)")
    ap.add_argument("--noise", type=float, default=0.0, help="std of the prox noise")
    ap.add_argument("--animate", action="store_true", help="replay one scenario (default: head-on)")
    ap.add_argument("--save", help="save the figure instead of showing it")
    args = ap.parse_args()
    if args.animate:
        animate(args.scenario or "head-on", args.noise)
        return
    fig, _ = plot_scenarios([args.scenario] if args.scenario else None, args.noise)
    if args.save:
        fig.savefig(args.save, dpi=130)
        print("saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
