"""connect(): the Thymio is locked only once the Thymio Device Manager says it is available, and a clear
message is given when it never is (no robot program running needed).

Run from the repository root:   python -m pytest notebooks/test_robot_connection.py -q
"""

import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tdmclient.clientasync import NodeLockError  # noqa: E402

from src.robot import connection  # noqa: E402

CONNECTED, AVAILABLE, BUSY = 1, 2, 3


class Node:
    def __init__(self, status):
        self.status, self.props = status, {"name": "fake"}

    async def wait_for_variables(self, names):
        pass


class FakeTDM:
    """Like tdmclient's ClientAsync: the robot's status changes over time (one entry per 0.05 s)."""
    NODE_STATUS_CONNECTED, NODE_STATUS_AVAILABLE, NODE_STATUS_BUSY = CONNECTED, AVAILABLE, BUSY

    def __init__(self, statuses, lock_errors=0):
        self.statuses, self.lock_errors, self.node = list(statuses), lock_errors, None
        self.locked = False

    def _tick(self):
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if status is not None:
            self.node = self.node or Node(status)
            self.node.status = status

    def first_node(self):
        return self.node

    async def sleep(self, duration):
        await asyncio.sleep(duration)

    async def lock(self, wait_for_busy_node=False):
        while True:                                   # tdmclient: wait for "available", then lock
            self._tick()
            if self.node is not None and self.node.status == AVAILABLE:
                break
            await asyncio.sleep(0.05)
        if self.lock_errors:
            self.lock_errors -= 1
            raise NodeLockError(self.node.status)
        self.locked = True
        return self.node


def connect(client, timeout=1.0):
    return asyncio.run(connection.connect(client=client, use_driver=False, timeout=timeout))


def test_waits_while_the_robot_is_only_connected():
    """24 Nov / 1 Dec: "Node lock error (current status: connected)" right after switching the robot on."""
    tdm = FakeTDM([None, CONNECTED, CONNECTED, CONNECTED, AVAILABLE])
    client, node = connect(tdm)
    assert client is tdm and tdm.locked and node.status == AVAILABLE


def test_lock_taken_in_between_is_retried():
    tdm = FakeTDM([AVAILABLE], lock_errors=2)
    connect(tdm)
    assert tdm.locked


@pytest.mark.parametrize("statuses, why", [([BUSY], "another program"), ([CONNECTED], "not ready"),
                                           ([None], "No Thymio seen")])
def test_clear_message_when_never_available(statuses, why):
    with pytest.raises(RuntimeError, match=why):
        connect(FakeTDM(statuses), timeout=0.3)


def test_clear_message_when_the_device_manager_is_not_running(monkeypatch):
    def refused():
        raise ConnectionRefusedError
    monkeypatch.setattr(connection, "ClientAsync", refused)
    with pytest.raises(RuntimeError, match="Thymio Suite"):
        asyncio.run(connection.connect(use_driver=False))
