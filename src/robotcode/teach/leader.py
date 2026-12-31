"""The leader device: a hand-moved puppet whose servos, motors off, report every joint angle.

    encoder counts -> joint angles (calibration) -> channels a robot can follow (see motion.py)

The arms carry the robot's own joints, so their angles need no conversion. The gripper position comes
from the same angles through the robot's kinematics. The puppet stands on a planar three-joint arm
fixed to the table; its forward kinematics tells where the robot should stand, without drift.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..balance import HumanoidBody
from ..boxing import ArmIK
from ..config import ROOT, load_robot, load_yaml
from ..humanoid import ARM_JOINTS, UPPER_JOINTS
from .bus import COUNTS_PER_TURN, BusError, FeetechBus
from .motion import BASE

LEADERS_DIR = ROOT / "leaders"
RAD_PER_COUNT = 2 * math.pi / COUNTS_PER_TURN
TRIGGER = "trigger"
TABLE = ("table_1", "table_2", "table_3")
ARMS = tuple(UPPER_JOINTS)
HAND = ("hand_x", "hand_y", "hand_z", "gripper")
RIGHT_ARM = {f"R_{j}" for j in ARM_JOINTS}


def turn_difference(counts: float) -> float:
    """The short way round between two encoder readings: 4090 -> 5 is +11 counts, not -4085."""
    half = COUNTS_PER_TURN // 2
    return (counts + half) % COUNTS_PER_TURN - half


@dataclass(frozen=True)
class LeaderConfig:
    name: str
    robot: str
    baud: int
    servos: dict[str, int]              # joint -> servo ID
    positive: dict[str, str]            # joint -> how to move it in the positive direction
    at_zero: dict[str, float]           # joint -> its angle in the calibration pose, rad
    links: tuple[float, float]
    scale: float

    @classmethod
    def load(cls, name: str = "puppet") -> LeaderConfig:
        cfg = load_yaml(LEADERS_DIR / f"{name}.yaml")
        joints = cfg["joints"]
        servos = {j: int(v["servo"]) for j, v in joints.items()}
        unknown = set(joints) - {*ARMS, *TABLE, TRIGGER}
        if unknown or len(set(servos.values())) != len(servos):
            raise ValueError(f"leader {name!r}: unknown joints {sorted(unknown)} or a servo ID used twice")
        if 0 < len(joints.keys() & set(TABLE)) < len(TABLE):
            raise ValueError(f"leader {name!r}: the table arm needs all of {', '.join(TABLE)}, or none")
        return cls(name, cfg["robot"], int(cfg.get("baud", 1_000_000)), servos,
                   {j: v["positive"] for j, v in joints.items()},
                   {j: math.radians(v.get("at_zero", 0.0)) for j, v in joints.items()},
                   tuple(cfg["table"]["links"]), float(cfg["table"]["scale"]))

    @property
    def provides(self) -> set[str]:
        """The channels this puppet can report; one that is only partly built has fewer."""
        joints = set(self.servos)
        out = joints & set(ARMS)
        if TRIGGER in joints:
            out.add(HAND[3])
        if RIGHT_ARM <= joints:
            out.update(HAND[:3])
        if joints.issuperset(TABLE):
            out.update(BASE)
        return out

    @property
    def calibration_file(self) -> Path:
        return LEADERS_DIR / f"{self.name}.calibration.json"


@dataclass(frozen=True)
class Calibration:
    """How the servos happen to be mounted: counts in the calibration pose, and the direction."""
    zero: dict[str, float]
    sign: dict[str, int]
    trigger_travel: float               # rad from released to squeezed

    def __post_init__(self) -> None:
        if self.zero.keys() != self.sign.keys() or any(s not in (-1, 1) for s in self.sign.values()):
            raise ValueError("invalid calibration directions; recalibrate the servos")
        if not all(math.isfinite(c) for c in self.zero.values()):
            raise ValueError("invalid calibration encoder positions; recalibrate the servos")
        if not math.isfinite(self.trigger_travel) or self.trigger_travel < 0:
            raise ValueError("invalid calibration trigger travel; recalibrate the servos")
        if (TRIGGER in self.zero or HAND[3] in self.zero) and self.trigger_travel == 0:
            raise ValueError("zero trigger or gripper travel; recalibrate the servos")

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, command: str = "robotcode.teach calibrate") -> Calibration:
        if not path.exists():
            raise ValueError(f"{path.name} is missing; run: python -m {command}")
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def _steady_counts(bus: FeetechBus, servos: dict[str, int], samples: int = 30) -> dict[str, float]:
    """Mean reading of every servo (averaged as differences, so a joint sitting at 4095/0 is fine)."""
    first: dict[int, int] = {}
    offsets: dict[int, list[float]] = {i: [] for i in servos.values()}
    for _ in range(samples):
        for i, c in bus.positions(servos.values()).items():
            offsets[i].append(turn_difference(c - first.setdefault(i, c)))
    silent = [f"{j} (ID {i})" for j, i in servos.items() if len(offsets[i]) < samples // 2]
    if silent:
        raise BusError(f"no steady answer from {', '.join(silent)}")
    return {j: first[i] + float(np.mean(offsets[i])) for j, i in servos.items()}


def calibrate(bus: FeetechBus, config: LeaderConfig, pose: Callable[[str | None], None]) -> Calibration:
    """`pose(None)` must bring the puppet into the calibration pose; `pose(joint)` must move that one
    joint in its positive direction and hold it. Finds zero points and mounting directions, and
    notices swapped servo IDs."""
    bus.torque(config.servos.values(), False)
    pose(None)
    zero = _steady_counts(bus, config.servos)
    before, sign, travel = zero, {}, 0.0
    for joint in config.servos:
        pose(joint)
        after = _steady_counts(bus, config.servos)
        moved = {j: turn_difference(after[j] - before[j]) for j in after}
        if joint in (TRIGGER, HAND[3]):
            moved[joint] = turn_difference(after[joint] - zero[joint])
        largest = max(moved, key=lambda j: abs(moved[j]))
        if abs(moved[joint]) < 150:                     # 13 degrees
            hint = f"; the servo that moved is {largest} (ID {config.servos[largest]})" if largest != joint else ""
            raise BusError(f"{joint} (ID {config.servos[joint]}) hardly moved{hint}. Check the IDs and repeat.")
        sign[joint] = 1 if moved[joint] > 0 else -1
        if joint in (TRIGGER, HAND[3]):
            travel = abs(moved[joint]) * RAD_PER_COUNT
        before = after
    return Calibration(zero, sign, travel)


@dataclass(frozen=True)
class Reading:
    channels: dict[str, float]
    age: float                          # s since every servo last answered; 0 = complete and current


class Leader:
    def __init__(self, bus: FeetechBus, config: LeaderConfig, calibration: Calibration):
        if config.servos.keys() != calibration.zero.keys():
            raise ValueError("the puppet has other joints than when it was calibrated; "
                             "run: python -m robotcode.teach calibrate")
        self.bus, self.config, self.calibration = bus, config, calibration
        self._provides = config.provides
        self._arm = ArmIK(*_kinematics(config.robot))
        self._counts: dict[str, float] = {}         # continuous: a joint may pass the 4095 -> 0 seam
        self._raw: dict[str, int] = {}
        self._seen: dict[str, float] = {}
        bus.torque(config.servos.values(), False)

    def poll(self, now: float) -> Reading | None:
        """Ask all servos once. None until every servo has answered at least once."""
        answers = self.bus.positions(self.config.servos.values())
        for joint, servo in self.config.servos.items():
            if servo not in answers:
                continue
            c = answers[servo]
            if joint in self._raw:
                self._counts[joint] += turn_difference(c - self._raw[joint])
            else:
                self._counts[joint] = turn_difference(c - self.calibration.zero[joint])
            self._raw[joint], self._seen[joint] = c, now
        if len(self._counts) < len(self.config.servos):
            return None
        return Reading(self.channels(self.angles()), now - min(self._seen.values()))

    def angles(self) -> dict[str, float]:
        return {j: self.config.at_zero[j] + self.calibration.sign[j] * c * RAD_PER_COUNT
                for j, c in self._counts.items()}

    def channels(self, angles: dict[str, float]) -> dict[str, float]:
        out = {j: angles[j] for j in ARMS if j in angles}
        if TRIGGER in angles:
            out["gripper"] = min(1.0, max(0.0, angles[TRIGGER] / self.calibration.trigger_travel))
        if HAND[0] in self._provides:
            out |= zip(HAND, self._arm.fist({j: angles.get(j, 0.0) for j in ARMS}, "R"))
        if BASE[0] in self._provides:
            out |= zip(BASE, table_pose(angles, self.config))
        return out


def _kinematics(robot: str) -> tuple[dict, HumanoidBody]:
    spec = load_robot(robot)
    return spec, HumanoidBody(spec)


def table_pose(angles: dict[str, float], config: LeaderConfig) -> tuple[float, float, float]:
    """Where the robot should stand, from the three table joints (forward kinematics)."""
    a = angles["table_1"]
    b = a + angles["table_2"]
    l1, l2 = config.links
    return (config.scale * (l1 * math.cos(a) + l2 * math.cos(b)),
            config.scale * (l1 * math.sin(a) + l2 * math.sin(b)), b + angles["table_3"])
