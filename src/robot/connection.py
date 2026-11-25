
"""Communication interface for the Thymio robot.

Handles connection, motor commands, LEDs, and the safety watchdog.
The navigation modules remain independent of the robot hardware.
"""

import time

from tdmclient import ClientAsync
from tdmclient.atranspiler import ATranspiler


# Motor limits
MAX_TARGET = 500

# Safety watchdog (seconds)
WATCHDOG_S = 1.0

# LED colors
LED_GO = [0, 32, 0]
LED_AVOID = [32, 12, 0]
LED_DONE = [0, 0, 32]
LED_OFF = [0, 0, 0]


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


async def connect(client=None, use_driver=True):
    """Connect to the first available Thymio.

    Locks the node and loads the motor driver.
    Returns (client, node).
    """
    client = client or ClientAsync()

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
