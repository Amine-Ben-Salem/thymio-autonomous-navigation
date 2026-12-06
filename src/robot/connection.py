
"""Communication interface for the Thymio robot.

Handles connection, motor commands, LEDs, and the safety watchdog.
The navigation modules remain independent of the robot hardware.
"""

import asyncio
import time

from tdmclient import ClientAsync
from tdmclient.clientasync import NodeLockError
from tdmclient.atranspiler import ATranspiler


# Motor limits
MAX_TARGET = 500

# Safety watchdog (seconds)
WATCHDOG_S = 1.0

# Connection: give up after this long, with the reason, if the Thymio does not become available.
CONNECT_TIMEOUT_S = 10.0

# LED colors
LED_GO = [0, 32, 0]
LED_AVOID = [32, 12, 0]
LED_DONE = [0, 0, 32]
LED_OFF = [0, 0, 0]

LINK_TIMEOUT_S = 1.5
SEND_TIMEOUT_S = 1.0
FRESH_TIMEOUT_S = 3.0

# Program executed directly on the Thymio.
# Receives motor commands through events.
# Stops the robot if no command is received for WATCHDOG_S.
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


# Track nodes running the embedded driver.
_DRIVER_NODES = {}

# Number of variable messages received from each node (see variable_updates).
_UPDATES = {}


async def connect(client=None, use_driver=True, timeout=CONNECT_TIMEOUT_S):
    """Connect to the first available Thymio.

    Locks the node and loads the motor driver.
    Returns (client, node).
    """
    if client is None:
        try:
            client = ClientAsync()
        except ConnectionRefusedError:
            raise RuntimeError("The Thymio Device Manager is not running: open Thymio Suite, then start "
                               "again.") from None
    client.DEFAULT_SLEEP = 0.005

    if hasattr(client, "NODE_STATUS_AVAILABLE"):         # tdmclient
        try:
            node = await asyncio.wait_for(_lock_when_available(client), timeout)
        except asyncio.TimeoutError:
            raise RuntimeError(_not_available(client, timeout)) from None
    else:                                                # simulated robot (tests)
        node = await client.wait_for_node()
        await node.lock()

    await node.wait_for_variables({
        "prox.horizontal",
        "prox.ground.delta",      # floor under the robot (kidnapping)
        "motor.left.speed",
        "motor.right.speed"
    })

    print("Connected to", node.props["name"])
    track_updates(node)

    if use_driver:
        await load_driver(node)

    return client, node


async def _lock_when_available(client):
    """Lock the first Thymio once the Thymio Device Manager says it is available.

    The manager first reports a robot as "connected" while it reads its description (longer with the radio
    dongle), and only then "available": locking it before (wait_for_node() then node.lock(), as before) gave
    "Node lock error (current status: connected)" right after switching the robot on or restarting main.py.
    """
    while True:
        try:
            return await client.lock(wait_for_busy_node=True)    # waits for "available", then locks
        except NodeLockError:                                    # taken in between: wait and try again
            await client.sleep(0.2)


def _not_available(client, timeout):
    """Why no Thymio could be locked within `timeout` s."""
    node = client.first_node()
    if node is None:
        return (f"No Thymio seen in {timeout:.0f} s: is it switched on, with the radio dongle plugged in "
                "(or the cable)?")
    if node.status == client.NODE_STATUS_BUSY:
        return ("The Thymio is used by another program (a Thymio Suite programming window, a notebook, "
                "another main.py): close it, then start again.")
    return (f"The Thymio is seen but still not ready after {timeout:.0f} s: switch it off and on again, "
            "or use the cable.")


def track_updates(node):
    """Count the variable messages the node sends (tdmclient listener), to notice a lost link."""
    if not hasattr(node, "add_variables_changed_listener"):
        return
    _UPDATES[id(node)] = 0

    def on_variables(_node, _variables):
        if id(node) in _UPDATES:          # messages can still arrive after disconnect() has removed the node
            _UPDATES[id(node)] += 1

    node.add_variables_changed_listener(on_variables)


def variable_updates(node):
    """Variable messages received from the node so far, or None if they are not counted (simulated robot).

    The Thymio sends its sensors several times a second (the ground sensors are never perfectly still): a
    count that stops growing means the link is lost (24 Nov: radio link of a wireless Thymio, the values
    stayed frozen and a motor command hung for 166 s).
    """
    return _UPDATES.get(id(node))


async def load_driver(node):
    """Load and start the motor driver on the Thymio."""
    await node.register_events([("drive", 5)])

    program = ATranspiler.simple_transpile(DRIVER_PROGRAM)
    error = await node.compile(program)

    if error is not None:
        raise RuntimeError(
            f"Driver program compilation failed: {error}"
        )

    await node.run()

    _DRIVER_NODES[id(node)] = list(LED_OFF)

    print(
        f"Motor driver running "
        f"(watchdog: {WATCHDOG_S} s)"
    )


async def set_motors(node, left, right, led=None):
    """Send motor speed commands to the Thymio.

    Motor speeds are expressed in Thymio units [-500, 500].
    An optional RGB LED color can be provided.
    """
    left = int(round(max(-MAX_TARGET, min(MAX_TARGET, left))))
    right = int(round(max(-MAX_TARGET, min(MAX_TARGET, right))))

    if id(node) in _DRIVER_NODES:

        if led is not None:
            _DRIVER_NODES[id(node)] = [int(c) for c in led]

        await node.send_events({
            "drive": [
                left,
                right,
                *_DRIVER_NODES[id(node)]
            ]
        })

    else:
        # Fallback when the embedded driver is disabled.
        variables = {
            "motor.left.target": [left],
            "motor.right.target": [right]
        }

        if led is not None:
            variables["leds.top"] = [int(c) for c in led]

        await node.set_variables(variables)


async def disconnect(node):
    """Stop the motors, stop the driver and unlock the robot."""
    await set_motors(node, 0, 0, LED_OFF)

    _UPDATES.pop(id(node), None)
    if _DRIVER_NODES.pop(id(node), None) is not None:
        await node.stop()

    await node.unlock()


class LinkLost(Exception):
    pass


class ThymioLink:
    def __init__(self, node):
        self.node = node
        self.count = variable_updates(node)
        self.t_last = time.monotonic()

    def new_values(self):
        count = variable_updates(self.node)

        if count is None:
            return True

        if count != self.count:
            self.count = count
            self.t_last = time.monotonic()
            return True

        return False

    def check(self):
        if (
            not self.new_values()
            and time.monotonic() - self.t_last > LINK_TIMEOUT_S
        ):
            raise LinkLost(
                f"no sensor values for "
                f"{time.monotonic() - self.t_last:.1f} s"
            )

    async def wait_fresh(self, client, period):
        t0 = time.monotonic()
        self.new_values()

        while not self.new_values():
            if time.monotonic() - t0 > FRESH_TIMEOUT_S:
                raise LinkLost(
                    f"no sensor values within {FRESH_TIMEOUT_S:.0f} s"
                )

            await client.sleep(period)


async def send_motors(node, left, right):
    try:
        await asyncio.wait_for(
            set_motors(node, left, right),
            SEND_TIMEOUT_S
        )
    except asyncio.TimeoutError:
        raise LinkLost(
            f"motor command not acknowledged "
            f"within {SEND_TIMEOUT_S:.0f} s"
        ) from None
