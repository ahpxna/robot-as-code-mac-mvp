"""Cut demonstrations out of the puppet's stream, hands free.

Both hands are on the puppet, so there is no button: hold still for a moment, move, hold still again.
Everything between the two pauses is one demonstration. The next one counts only from the same starting
pose, so carrying the puppet back is not mistaken for a demonstration.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from ..humanoid import ARM_JOINTS
from .leader import ARMS, HAND, Reading
from .motion import BASE, SMALL_STEP, Motion, from_samples, trim

STILL_S = 0.8
SAME_START, REAL_MOVE = 8, 5            # in small steps: how close to the first start, how large a motion
LEAD_IN_S = 0.3
MAX_AGE_S = 0.1                         # older readings are gaps, not data
PARTS = {"arms": ARMS, "right": tuple(f"R_{j}" for j in ARM_JOINTS), "left": tuple(f"L_{j}" for j in ARM_JOINTS),
         "waist": ("waist_yaw",), "hand": HAND, "feet": BASE}


def channels_of(parts: list[str]) -> tuple[str, ...]:
    unknown = [p for p in parts if p not in PARTS]
    if unknown or not parts:
        raise ValueError(f"unknown part {', '.join(unknown)}; choose from {', '.join(PARTS)}")
    return tuple(dict.fromkeys(c for p in parts for c in PARTS[p]))


def _step(key: str) -> float:
    return SMALL_STEP.get(key, 0.03)


class Recorder:
    def __init__(self, name: str, keys: tuple[str, ...]):
        self.name, self.keys = name, keys
        self.demos: list[Motion] = []
        self.state = "settle"           # settle -> ready -> moving -> (return ->) ready ...
        self._start: dict[str, float] | None = None
        self._recent: deque[tuple[float, dict[str, float]]] = deque()
        self._samples: list[tuple[float, dict[str, float]]] = []

    def add(self, now: float, reading: Reading | None) -> str:
        """Feed one reading. Returns 'settle' (hold still), 'ready' (go ahead), 'moving' (recording) or
        'return' (go back to where the first demonstration started)."""
        if reading is None or reading.age > MAX_AGE_S:
            return self.state
        sample = (now, {k: reading.channels[k] for k in self.keys})
        self._recent.append(sample)
        while now - self._recent[0][0] > STILL_S:
            self._recent.popleft()
        still = self._still()
        if self.state in ("settle", "return") and still:
            self.state = "ready" if self._at_start(sample[1]) else "return"
        elif self.state == "ready" and self._left_rest(sample[1]):
            self.state = "moving"
            self._samples = [s for s in self._recent if now - s[0] <= LEAD_IN_S]
        elif self.state == "moving":
            self._samples.append(sample)
            if still:
                self._finish()
                self.state = "ready" if self._at_start(sample[1]) else "return"
        return self.state

    def _still(self) -> bool:
        if self._recent[-1][0] - self._recent[0][0] < 0.9 * STILL_S:
            return False
        return all(np.ptp([s[1][k] for s in self._recent]) < 1.5 * _step(k) for k in self.keys)

    def _left_rest(self, sample: dict[str, float]) -> bool:
        return not self._near(sample, self._recent[0][1], 1.5)

    def _at_start(self, sample: dict[str, float]) -> bool:
        return self._start is None or self._near(sample, self._start, SAME_START)

    def _near(self, a: dict[str, float], b: dict[str, float], steps: float) -> bool:
        return all(abs(a[k] - b[k]) <= steps * _step(k) for k in self.keys)

    def _finish(self) -> None:
        times, samples = zip(*self._samples)
        if all(np.ptp([s[k] for s in samples]) < REAL_MOVE * _step(k) for k in self.keys):
            return                      # just a twitch
        self._start = self._start or samples[0]
        motion = from_samples(self.name, times, {k: [s[k] for s in samples] for k in self.keys})
        self.demos.append(trim(motion))
