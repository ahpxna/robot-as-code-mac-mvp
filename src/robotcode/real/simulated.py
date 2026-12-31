"""Simulated motors on the servo wire: turns, stalls and overheats like the real thing, without hardware."""
from __future__ import annotations

import math

import numpy as np

from ..teach.bus import (CENTRE, COUNTS_PER_TURN, GOAL_POSITION, MAX_ANGLE, MAX_TORQUE, MIN_ANGLE, ON, PRESENT_POSITION,
                         TORQUE_ENABLE, TORQUE_LIMIT, SimulatedChain)
from ..teach.leader import RAD_PER_COUNT
from .motors import RobotConfig

FULL_SPEED = 2800                       # counts/s, unloaded at 6 V
LAG_S = 0.05


class SimulatedMotors(SimulatedChain):
    def __init__(self, config: RobotConfig, *, seed: int = 0, **noise):
        super().__init__(config.servos.values(), seed=seed, **noise)
        rng = np.random.default_rng(seed)
        self.config, self.time = config, 0.0
        self.shaft = {i: rng.uniform(0, COUNTS_PER_TURN) for i in config.servos.values()}
        self.direction = {j: int(rng.choice((-1, 1))) for j in config.servos}
        self._offset = dict.fromkeys(self.shaft, 0.0)
        self._pose = dict(self.shaft)           # shaft in the calibration pose
        self.stops: dict[str, tuple[float, float]] = {}     # joint -> angles (rad) between which it can move
        self.dead: set[str] = set()
        self.fastest = dict.fromkeys(config.servos, 0.0)    # rad/s
        for memory in self._memory.values():
            memory[MAX_ANGLE[0]:MAX_ANGLE[0] + 2] = (COUNTS_PER_TURN - 1).to_bytes(2, "little")
            for register in (MAX_TORQUE, TORQUE_LIMIT):
                memory[register[0]:register[0] + 2] = (1000).to_bytes(2, "little")

    def angle(self, joint: str) -> float:
        i = self.config.servos[joint]
        return self.direction[joint] * (self.shaft[i] - self._pose[i]) * RAD_PER_COUNT

    def by_hand(self, joint: str | None) -> None:
        """The person who does the setup."""
        if joint is None:
            self.shaft = dict(self._pose)
        else:
            self.shaft[self.config.servos[joint]] += self.direction[joint] * 0.8 / RAD_PER_COUNT

    def sleep(self, seconds: float) -> None:
        """Time passes: motors that are on turn towards their goals."""
        self.time += seconds
        for joint, i in self.config.servos.items():
            memory = self._memory[i]
            here = (self.shaft[i] + self._offset[i]) % COUNTS_PER_TURN
            moved = 0.0
            if memory[TORQUE_ENABLE[0]] == ON:
                word = lambda r: int.from_bytes(memory[r[0]:r[0] + 2], "little")
                error = min(max(word(GOAL_POSITION), word(MIN_ANGLE)), word(MAX_ANGLE)) - here
                moved = error * (1 - math.exp(-seconds / LAG_S))
                moved = min(max(moved, -FULL_SPEED * seconds), FULL_SPEED * seconds)
            before = self.angle(joint)
            self.shaft[i] += moved
            if joint in self.stops:
                low, high = self.stops[joint]
                self.shaft[i] += self.direction[joint] * (min(max(self.angle(joint), low), high) - self.angle(joint)) / RAD_PER_COUNT
            self.fastest[joint] = max(self.fastest[joint], abs(self.angle(joint) - before) / max(seconds, 1e-9))

    def heat(self, joint: str, celsius: int) -> None:
        self._memory[self.config.servos[joint]][63] = celsius

    def _load(self, servo: int, address: int, size: int) -> bytes:
        counts = round(self.shaft[servo] + self._offset[servo]) % COUNTS_PER_TURN
        self._memory[servo][PRESENT_POSITION[0]:PRESENT_POSITION[0] + 2] = counts.to_bytes(2, "little")
        return super()._load(servo, address, size)

    def _store(self, servo: int, address: int, data: bytes) -> None:
        if address == TORQUE_ENABLE[0] and data[0] == CENTRE:
            self._offset[servo] = COUNTS_PER_TURN / 2 - self.shaft[servo]
            data = b"\0"
        super()._store(servo, address, data)
        if address == GOAL_POSITION[0]:         # some firmware switches the motor on with the first goal
            super()._store(servo, TORQUE_ENABLE[0], bytes([ON]))

    def _answer(self, servo: int, data: bytes) -> None:
        if not any(self.config.servos[j] == servo for j in self.dead):
            super()._answer(servo, data)
