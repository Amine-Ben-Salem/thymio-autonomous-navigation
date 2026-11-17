"""Run the local navigation on the real Thymio, alone: no camera, no global planner.

The pose comes from dead reckoning (measured wheel speeds + calibration), which is good enough over
the 1-2 m of a test. Used by notebooks/local_navigation_test.ipynb and report.ipynb (top-level await):

    from src.local_navigation import robot_test as rt
    client, node = await rt.connect()
    await rt.show_sensors(client, node, duration=10)        # live prox.horizontal
    log = await rt.run_test(client, node, mode="target", dist=800)
    rt.plot_log(log)
    await rt.disconnect(node)

Modes:
- "reactive": drive straight; go around anything in the way, then continue straight.
- "target":   drive to a point `dist` mm ahead (rotated by `angle` deg); put an obstacle on the way.

From a terminal: `python -m src.local_navigation.robot_test target --dist 800` (see main()).

Top LED: green = cruising, orange = avoiding, blue = arrived. Interrupting (Ctrl+C / Jupyter stop
button) stops the motors.

How the motors are commanded. The course tutorial ("Control your Thymio in Python", sections 3.1 and
6.2) warns that writing robot variables from the computer (`node.set_variables`) "is not reliably
applied by the robot with the current Thymio Device Manager", and recommends driving the robot with
events. So connect() loads a small program on the robot (DRIVER_PROGRAM) that receives
`drive(left, right, red, green, blue)` events. Since it runs on the robot, it also has a watchdog: with
no command for WATCHDOG_S (the Python side crashed or was interrupted), the robot stops by itself.
`connect(use_driver=False)` keeps the old `set_variables` way.
"""
import json
import math
import time
from pathlib import Path

from .local_navigator import LocalNavigator
from .sim import goto_command

ROOT = Path(__file__).resolve().parents[2]
DT = 0.1             # s, control period. prox.horizontal is updated at 10 Hz ("prox" event), no use going faster
CRUISE = 120         # Thymio units when no obstacle
GOAL_TOL = 30        # mm
DEADBAND = 10        # measured speeds below this are 0 (Thymio units)
MAX_TARGET = 500     # motor.*.target range is -500..500
LED_GO, LED_AVOID, LED_DONE, LED_OFF = [0, 32, 0], [32, 12, 0], [0, 0, 32], [0, 0, 0]

WATCHDOG_S = 1.0     # the robot stops if it receives no command for this long
# Runs on the robot (transpiled to Aseba by tdmclient, as %%run_python does in the tutorial).
DRIVER_PROGRAM = f"""
watchdog = 0
timer_period[0] = 100

@onevent
def drive(left, right, red, green, blue):
    global motor_left_target, motor_right_target, watchdog
    motor_left_target = left
    motor_right_target = right
    nf_leds_top(red, green, blue)
    watchdog = 0

@onevent
def timer0():
    global watchdog, motor_left_target, motor_right_target
    watchdog += 1
    if watchdog >= {round(WATCHDOG_S / 0.1)}:
        watchdog = {round(WATCHDOG_S / 0.1)}
        motor_left_target = 0
        motor_right_target = 0
"""
_DRIVER_NODES = {}   # id(node) -> last top LED colour, for the nodes running DRIVER_PROGRAM


def load_calibration(robot):
    """(speed_factor, wheelbase_mm) from data/calibration/robot_<robot>/calibration.json."""
    path = ROOT / "data" / "calibration" / f"robot_{robot}" / "calibration.json"
    if path.exists():
        c = json.loads(path.read_text())
        return c["speed_factor"], c["wheelbase_mm"]
    print(f"no calibration for robot '{robot}', using defaults (0.35 mm/s per unit, 94.6 mm)")
    return 0.35, 94.6


def dead_reckoning(pose, left, right, dt, speed_factor, wheelbase):
    left = 0 if abs(left) < DEADBAND else left
    right = 0 if abs(right) < DEADBAND else right
    x, y, th = pose
    v = (left + right) / 2 * speed_factor
    w = (right - left) * speed_factor / wheelbase
    th_mid = th + w * dt / 2
    return (x + v * dt * math.cos(th_mid), y + v * dt * math.sin(th_mid),
            (th + w * dt + math.pi) % (2 * math.pi) - math.pi)


async def connect(client=None, use_driver=True):
    """Connect to the first Thymio, lock it and load DRIVER_PROGRAM. Returns (client, node)."""
    from tdmclient import ClientAsync
    client = client or ClientAsync()
    node = await client.wait_for_node()
    await node.lock()
    await node.wait_for_variables({"prox.horizontal", "motor.left.speed", "motor.right.speed"})
    print("connected to", node.props["name"])
    if use_driver:
        await load_driver(node)
    return client, node


async def load_driver(node):
    """Load DRIVER_PROGRAM on the robot; set_motors() then sends `drive` events."""
    from tdmclient.atranspiler import ATranspiler
    await node.register_events([("drive", 5)])
    error = await node.compile(ATranspiler.simple_transpile(DRIVER_PROGRAM))
    if error is not None:
        raise RuntimeError(f"the driver program did not compile on the robot: {error}")
    await node.run()
    _DRIVER_NODES[id(node)] = list(LED_OFF)
    print(f"driver program running on the robot (watchdog {WATCHDOG_S} s)")


async def set_motors(node, left, right, led=None):
    """Motor targets (Thymio units, clipped to ±500) and optionally the top LED colour (0..32 each)."""
    left = int(round(max(-MAX_TARGET, min(MAX_TARGET, left))))
    right = int(round(max(-MAX_TARGET, min(MAX_TARGET, right))))
    if id(node) in _DRIVER_NODES:
        if led is not None:
            _DRIVER_NODES[id(node)] = [int(c) for c in led]
        await node.send_events({"drive": [left, right, *_DRIVER_NODES[id(node)]]})
    else:
        v = {"motor.left.target": [left], "motor.right.target": [right]}
        if led is not None:
            v["leds.top"] = [int(c) for c in led]
        await node.set_variables(v)


async def disconnect(node):
    """Stop the motors, stop the driver program and release the robot."""
    await set_motors(node, 0, 0, LED_OFF)
    if _DRIVER_NODES.pop(id(node), None) is not None:
        await node.stop()
    await node.unlock()


async def show_sensors(client, node, duration=10.0, period=0.2):
    """Print prox.horizontal for `duration` s (0 left .. 4 right | 5, 6 back)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration:
        p = list(node.v.prox.horizontal)
        print(" ".join(f"{v:5d}" for v in p[:5]), " |", " ".join(f"{v:5d}" for v in p[5:]))
        await client.sleep(period)


async def run_test(client, node, mode="target", dist=800.0, angle=0.0, robot="baptiste",
                   max_time=60.0, navigator=None, verbose=True):
    """Drive with the local navigation. Returns a log dict (see plot_log)."""
    if mode not in ("reactive", "target"):
        raise ValueError("mode must be 'reactive' or 'target'")
    nav = navigator or LocalNavigator()
    speed_factor, wheelbase = load_calibration(robot)
    pose = (0.0, 0.0, 0.0)
    target = None
    if mode == "target":
        a = math.radians(angle)
        target = (dist * math.cos(a), dist * math.sin(a))
    log = {"mode": mode, "target": target, "t": [], "pose": [], "active": [], "prox": [],
           "cmd": [], "events": [], "arrived": False}

    t0 = last = time.monotonic()
    try:
        while time.monotonic() - t0 < max_time:
            now = time.monotonic()
            dt, last = now - last, now
            pose = dead_reckoning(pose, node.v.motor.left.speed, node.v.motor.right.speed, dt,
                                  speed_factor, wheelbase)
            if target is not None and math.dist(pose[:2], target) < GOAL_TOL:
                log["arrived"] = True
                log["events"].append((round(now - t0, 1), "arrived"))
                await set_motors(node, 0, 0, LED_DONE)
                break

            prox = list(node.v.prox.horizontal)
            cmd = nav.step(prox, pose=pose if target else None, target=target, dt=dt)
            if cmd.active:
                left, right, led = cmd.left, cmd.right, LED_AVOID
            elif target is not None:
                (left, right), led = goto_command(pose, target, speed=CRUISE), LED_GO
            else:
                left, right, led = CRUISE, CRUISE, LED_GO
            await set_motors(node, left, right, led)

            if cmd.reason:
                text = f"{'start' if cmd.active else 'end'}: {cmd.reason} (side {cmd.side})"
                log["events"].append((round(now - t0, 1), text))
                if verbose:
                    print(f"{now - t0:6.1f}s  {text}  pose {pose[0]:.0f}, {pose[1]:.0f}")
            log["t"].append(now - t0)
            log["pose"].append(pose)
            log["active"].append(cmd.active)
            log["prox"].append(prox)
            log["cmd"].append((left, right))
            await client.sleep(DT)
    finally:
        await set_motors(node, 0, 0, LED_DONE if log["arrived"] else LED_OFF)
    if verbose:
        print("arrived" if log["arrived"] else "stopped", f"after {log['t'][-1] if log['t'] else 0:.1f} s;",
              f"final pose {pose[0]:.0f}, {pose[1]:.0f}, {math.degrees(pose[2]):.0f}°")
    return log


def save_log(log, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(log))


def load_log(path):
    return json.loads(Path(path).read_text())


def plot_log(log, title=None):
    """Trajectory (dead reckoning) coloured by who drives + front prox readings over time."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    p = np.array(log["pose"]) if log["pose"] else np.zeros((0, 3))
    active = np.array(log["active"], dtype=bool)
    for i in range(len(p) - 1):
        ax1.plot(p[i:i + 2, 0], p[i:i + 2, 1], color="tab:orange" if active[i + 1] else "tab:blue", lw=2)
    ax1.plot(0, 0, "ko")
    if log.get("target"):
        ax1.plot(*log["target"], "g*", ms=14)
    ax1.set_aspect("equal")
    ax1.grid(alpha=0.3)
    ax1.set_xlabel("x [mm]")
    ax1.set_ylabel("y [mm]")
    ax1.set_title(title or f"{log['mode']} test (blue: cruise, orange: avoidance)")

    if log["prox"]:
        t = np.array(log["t"])
        prox = np.array(log["prox"])
        for k, name in enumerate(["0 left", "1", "2 front", "3", "4 right"]):
            ax2.plot(t, prox[:, k], label=name)
        ax2.fill_between(t, 0, prox[:, :5].max() * 1.05, where=active, color="tab:orange", alpha=0.15,
                         step="post", label="avoiding")
    ax2.set_xlabel("t [s]")
    ax2.set_ylabel("prox.horizontal")
    ax2.legend(fontsize=8, ncol=3)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def main():
    """Same tests from a terminal, at the repository root:

        python -m src.local_navigation.robot_test sensors [--time 30]
        python -m src.local_navigation.robot_test reactive [--time 60]
        python -m src.local_navigation.robot_test target --dist 800 [--angle 0] [--robot baptiste] [--save run.json]
    """
    import argparse
    from tdmclient import ClientAsync

    ap = argparse.ArgumentParser(description="Local navigation on the Thymio alone (no camera, no planner).")
    ap.add_argument("mode", choices=["sensors", "reactive", "target"])
    ap.add_argument("--dist", type=float, default=800.0, help="target distance, mm (target mode)")
    ap.add_argument("--angle", type=float, default=0.0, help="target direction, deg (target mode)")
    ap.add_argument("--robot", default="baptiste", help="calibration: data/calibration/robot_<name>")
    ap.add_argument("--time", type=float, default=60.0, help="max duration, s")
    ap.add_argument("--save", help="save the run log (json)")
    args = ap.parse_args()

    async def session():
        client, node = await connect()
        try:
            if args.mode == "sensors":
                await show_sensors(client, node, duration=args.time)
            else:
                log = await run_test(client, node, mode=args.mode, dist=args.dist, angle=args.angle,
                                     robot=args.robot, max_time=args.time)
                if args.save:
                    save_log(log, args.save)
                    print("log saved to", args.save)
        finally:
            await disconnect(node)

    async def emergency_stop():
        _, node = await connect()
        await disconnect(node)

    try:
        ClientAsync.run_async_program(session)
    except KeyboardInterrupt:
        print("\nstopping the robot")
        ClientAsync.run_async_program(emergency_stop)


if __name__ == "__main__":
    main()
