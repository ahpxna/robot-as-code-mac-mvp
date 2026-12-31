"""A simulated person moving the puppet, to run the whole teaching chain without hardware.

The person thinks in terms of the robot (put the hand there, stand here); inverse kinematics turns
that into puppet joint angles, and those into encoder counts of servos mounted at random angles and
in random directions. Hands tremble, and no two demonstrations have the same pace or the same path.
"""
from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from ..boxing import ArmIK
from ..humanoid import ARM_JOINTS
from .bus import COUNTS_PER_TURN, SimulatedChain
from .leader import ARMS, RAD_PER_COUNT, TRIGGER, LeaderConfig, _kinematics
from .motion import BASE, RATE_HZ, ease

TRIGGER_TRAVEL = 0.6                    # rad
RIGHT_ARM = [f"R_{j}" for j in ARM_JOINTS]
Waypoint = tuple[float, dict]           # seconds to get there, channels


class SimulatedPerson:
    def __init__(self, config: LeaderConfig, *, seed: int = 0, tremor: float = 0.004):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.tremor = tremor                                    # rad, slow shaking of each joint
        self._arm = ArmIK(*_kinematics(config.robot))
        self._joint = {i: j for j, i in config.servos.items()}
        self._mount = {j: self.rng.uniform(0, COUNTS_PER_TURN) for j in config.servos}
        self._direction = {j: int(self.rng.choice((-1, 1))) for j in config.servos}
        self._phase = {j: self.rng.uniform(0, 2 * math.pi, 3) for j in config.servos}
        self.angles = dict(config.at_zero)
        self.clock = 0.0

    def chain(self, **noise) -> SimulatedChain:
        return SimulatedChain(self.config.servos.values(), position=self._count, **noise)

    def _count(self, servo: int) -> float:
        j = self._joint[servo]
        shake = self.tremor * sum(math.sin(2 * math.pi * f * self.clock + p)
                                  for f, p in zip((1.3, 4.1, 8.7), self._phase[j])) / 3
        return self._mount[j] + self._direction[j] * (self.angles[j] - self.config.at_zero[j] + shake) / RAD_PER_COUNT

    def obey(self, joint: str | None) -> None:
        """Follow the calibration instructions."""
        if joint is None:
            self.angles = dict(self.config.at_zero)
        else:
            self.angles[joint] += TRIGGER_TRAVEL if joint == TRIGGER else 0.8

    # ---- demonstrations ----------------------------------------------------------------------
    def perform(self, waypoints: list[Waypoint], *, pace: float = 0.2, slack: float = 0.004) -> Iterator[None]:
        """Move through the waypoints, one tick (1/RATE_HZ) per step of the iterator. `pace` is how much
        the timing varies, `slack` how far (m) the hand and the standing place miss each waypoint."""
        here = self.channels()
        for seconds, goal in waypoints:
            goal = {k: v + self._miss(k, slack) for k, v in goal.items()}
            ticks = max(1, round(seconds * self.rng.uniform(1 - pace, 1 + pace) * RATE_HZ))
            start = dict(here)
            u = np.arange(1, ticks + 1) / ticks
            for s in u if seconds < 0.2 else ease(u):           # many short stretches are one flowing curve
                here = {k: start[k] + (goal.get(k, start[k]) - start[k]) * float(s) for k in start}
                self.pose(here, by_hand=any(k.startswith("hand") for k in goal))
                self.clock += 1 / RATE_HZ
                yield
            if any(k.startswith("hand") for k in goal):
                here |= {j: self.angles[j] for j in ARMS}       # joints followed the hand
            else:
                here |= self._hand()

    def _miss(self, channel: str, slack: float) -> float:
        if channel == "gripper":
            return 0.0
        # On the table the same hand error is a bigger distance for the robot.
        size = slack * (self.config.scale if channel in ("base_x", "base_y") else 1.0)
        return float(self.rng.normal(0, 0.03 if channel in ARMS or channel == "base_yaw" else size))

    def channels(self) -> dict[str, float]:
        from .leader import table_pose

        return ({j: self.angles[j] for j in ARMS} | self._hand() | dict(zip(BASE, table_pose(self.angles, self.config)))
                | {"gripper": self.angles[TRIGGER] / TRIGGER_TRAVEL})

    def _hand(self) -> dict[str, float]:
        return dict(zip(("hand_x", "hand_y", "hand_z"), self._arm.fist({j: self.angles[j] for j in ARMS}, "R")))

    def pose(self, channels: dict[str, float], *, by_hand: bool) -> None:
        """Bring the puppet into a pose: arms by joint angles, or the right arm by where its hand is."""
        if by_hand:
            q = {j: self.angles[j] for j in ARMS}
            q, _ = self._arm.solve("R", [channels[f"hand_{a}"] for a in "xyz"], q, RIGHT_ARM, iterations=15)
            self.angles |= q
        else:
            self.angles |= {j: channels[j] for j in ARMS}
        self.angles[TRIGGER] = channels["gripper"] * TRIGGER_TRAVEL
        x, y = (channels[k] / self.config.scale for k in ("base_x", "base_y"))
        l1, l2 = self.config.links
        cosine = (x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2)
        if abs(cosine) > 1:
            raise ValueError(f"the puppet cannot reach ({x:.2f}, {y:.2f}) m on the table")
        b = math.acos(cosine)
        a = math.atan2(y, x) - math.atan2(l2 * math.sin(b), l1 + l2 * math.cos(b))
        self.angles |= {"table_1": a, "table_2": b, "table_3": channels["base_yaw"] - a - b}
