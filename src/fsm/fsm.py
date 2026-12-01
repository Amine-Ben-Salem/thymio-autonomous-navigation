"""Finite state machine coordinating global navigation, local avoidance,
motion control and replanning."""

from dataclasses import dataclass
from enum import Enum, auto
from math import dist, pi, radians
from typing import Optional

from ..global_navigation import GlobalNavigator
from ..local_navigation import LocalNavigator
from ..motion_control import MotionController


RESET_REPLAN_MM = 100.0
RESET_REPLAN_DEG = 45.0


class State(Enum):
    INIT = auto()
    GLOBAL = auto()
    LOCAL = auto()
    GOAL = auto()
    ERROR = auto()
    KIDNAPPING = auto()


@dataclass
class Command:
    left: float = 0.0
    right: float = 0.0
    state: State = State.INIT
    target: Optional[tuple] = None
    reason: str = ""


class RobotFSM:
    def __init__(
        self,
        world_map,
        goal,
        motion_controller=None,
        waypoint_tolerance=20.0,
        goal_tolerance=30.0,
        planner="A*",
        local_nav=None
    ):
        self.world_map = world_map
        self.goal = tuple(goal) if goal is not None else None
        self.goal_tolerance = goal_tolerance

        self.global_nav = GlobalNavigator(
            world_map,
            tolerance=waypoint_tolerance,
            planner=planner
        )

        self.local_nav = (
            local_nav if local_nav is not None
            else LocalNavigator()
        )
        self.local_nav.set_map(world_map)

        self.motion_controller = (
            motion_controller if motion_controller is not None
            else MotionController()
        )

        self.state = State.INIT
        self.reason = ""
        self._prev_pose = None

    @staticmethod
    def _pose_jumped(before, after):
        if before is None:
            return True

        turn = abs(
            (after[2] - before[2] + pi) % (2 * pi) - pi
        )

        return (
            dist(before[:2], after[:2]) > RESET_REPLAN_MM
            or turn > radians(RESET_REPLAN_DEG)
        )

    def _plan(self, pose, reason):
        if not self.global_nav.plan(pose, self.goal):
            self.state = State.ERROR
            self.reason = "No global path available"
            return Command(state=self.state, reason=self.reason)

        self.state = State.GLOBAL
        return Command(state=self.state, reason=reason)

    def step(
        self,
        pose,
        proximity,
        dt,
        localization_event=None,
        ground=None
    ):
        if self.state in (State.ERROR, State.GOAL):
            return Command(state=self.state, reason=self.reason)

        if self.goal is None:
            self.state = State.ERROR
            self.reason = "Goal unknown"
            return Command(state=self.state, reason=self.reason)

        if pose is None:
            return Command(
                state=self.state,
                reason="Waiting for filtered pose"
            )

        prev_pose = self._prev_pose
        self._prev_pose = tuple(pose[:3])

        target = self.global_nav.get_target(pose[:2])

        if target is None:
            target = self.goal

        local = self.local_nav.navigate(
            proximity,
            pose,
            target,
            self.goal,
            dt,
            ground=ground
        )

        if local.kidnapping_detected:
            self.state = State.KIDNAPPING
            return Command(
                state=self.state,
                reason="Kidnapping detected"
            )

        if self.state == State.KIDNAPPING:
            if local.kidnapping_finished:
                self.local_nav.reset()
                return self._plan(
                    pose, "Kidnapping finished: path replanned"
                )

            return Command(
                state=self.state,
                reason="Kidnapping in progress"
            )

        if dist(pose[:2], self.goal) <= self.goal_tolerance:
            self.local_nav.reset()
            self.state = State.GOAL
            self.reason = "Goal reached"
            return Command(state=self.state, reason=self.reason)

        if (
            localization_event == "reset"
            and self._pose_jumped(prev_pose, pose)
        ):
            self.local_nav.reset()
            return self._plan(
                pose, "Localization reset: path replanned"
            )

        if self.state == State.INIT:
            return self._plan(pose, "Initial path computed")

        if local.finished:
            return self._plan(
                pose, "Local navigation finished: path replanned"
            )

        if local.active:
            self.state = State.LOCAL
            return Command(
                local.left,
                local.right,
                self.state,
                tuple(target),
                local.reason
            )

        self.state = State.GLOBAL
        left, right = self.motion_controller.compute(pose, target)

        return Command(
            left, right, self.state, tuple(target)
        )