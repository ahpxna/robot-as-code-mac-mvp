"""Moves the joints of a real robot, and stops them when something is wrong.

A servo keeps pushing towards its last goal even when this program is gone. So goals only ever move in
small steps from where the joint is, every servo's strength is limited, all of them are watched, and
every way out of `powered()` releases the motors. None of this replaces a switch that cuts the power.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..config import ROOT, load_robot, load_yaml
from ..humanoid import joint_type
from ..teach.bus import (CENTRE, COUNTS_PER_TURN, GOAL_POSITION, MAX_ANGLE, MAX_TORQUE, MIN_ANGLE, OFF, ON,
                         OPERATING_MODE, TORQUE_ENABLE, TORQUE_LIMIT, BusError, FeetechBus, ServoState)
from ..teach.leader import ARMS, RAD_PER_COUNT, Calibration, calibrate
from ..teach.motion import RATE_HZ

FOLLOWERS_DIR = ROOT / "followers"
GRIPPER = "gripper"
DT = 1.0 / RATE_HZ
GENTLE = 0.6                            # rad/s, into the first pose and back to rest
CENTRED = 20                            # counts
OUTSIDE = math.radians(10)              # a joint this far outside its range has to be moved back by hand
BLOCKED = math.radians(25)              # behind its goal
SQUEEZE = math.radians(12)              # the gripper pushes on this far past what stopped it
PATIENCE = {"does not answer": 0.10, "reports": 0.10}   # s a problem may last; anything else:
DEFAULT_PATIENCE = 0.40


class Fault(RuntimeError):
    """The robot stopped itself."""


@dataclass(frozen=True)
class RobotConfig:
    name: str
    baud: int
    servos: dict[str, int]              # joint -> servo ID
    positive: dict[str, str]
    range: dict[str, tuple[float, float]]       # rad; gripper travel may also be limited by its calibration
    speed: dict[str, float]             # rad/s
    torque: dict[str, float]            # 0..1 of the stall torque
    max_temperature: float
    voltage: tuple[float, float]

    @classmethod
    def load(cls, name: str = "desk") -> RobotConfig:
        cfg = load_yaml(FOLLOWERS_DIR / f"{name}.yaml")
        joints, limits = cfg["joints"], load_robot(cfg["robot"])["base"]["joints"]
        servos = {j: int(v["servo"]) for j, v in joints.items()}
        unknown = set(joints) - {*ARMS, GRIPPER}
        if unknown or not joints or len(set(servos.values())) != len(servos):
            raise ValueError(f"robot {name!r}: no joints, unknown joints {sorted(unknown)} or a servo ID used twice")
        torque = {j: float(v.get("torque", cfg["torque"])) / 100 for j, v in joints.items()}
        speed = {j: math.radians(v.get("speed", cfg["speed"])) for j, v in joints.items()}
        if not all(0 < t <= 1 for t in torque.values()) or not all(0 < s < math.inf for s in speed.values()):
            raise ValueError(f"robot {name!r}: torque must be 1..100 %, speed above 0")
        travel = {}
        for j, spec in joints.items():
            model = (0, 180) if j == GRIPPER else limits[joint_type(j)]["range"]
            if j == GRIPPER and "range" not in spec:
                continue
            low, high = spec.get("range", model)
            if not model[0] <= low <= 0 <= high <= model[1] or low >= high:
                raise ValueError(f"{j}: range must contain zero and fit within {model}")
            travel[j] = math.radians(low), math.radians(high)
        return cls(name, int(cfg.get("baud", 1_000_000)), servos, {j: v["positive"] for j, v in joints.items()},
                   travel, speed, torque, float(cfg["max_temperature"]), tuple(cfg["voltage"]))

    @property
    def calibration_file(self) -> Path:
        return FOLLOWERS_DIR / f"{self.name}.calibration.json"


class Motors:
    """Joint angles (rad, gripper 0 open .. 1 closed) in, servo goals out."""

    def __init__(self, bus: FeetechBus, config: RobotConfig, calibration: Calibration, *,
                 clock: Callable[[], float] = time.monotonic):
        if config.servos.keys() != calibration.zero.keys():
            raise ValueError("the robot has other joints than at its setup; run: python -m robotcode.real setup")
        self.bus, self.config, self.calibration, self._clock = bus, config, calibration, clock
        self._range = dict(config.range)
        if GRIPPER in config.servos:
            travel = calibration.trigger_travel
            if not 0 < travel <= math.pi:
                raise ValueError("invalid gripper travel; run: python -m robotcode.real setup")
            self._range[GRIPPER] = (0.0, min(travel, self._range.get(GRIPPER, (0, travel))[1]))
        self.limits = {j: sorted(self._count(j, a) for a in self._range[j]) for j in config.servos}
        crossing = [j for j, (low, high) in self.limits.items() if low < 0 or high >= COUNTS_PER_TURN]
        if crossing:                    # the servo would take the long way round
            raise ValueError(f"{', '.join(crossing)}: the range crosses the encoder's 4095 -> 0 seam; "
                             "run: python -m robotcode.real setup")
        self.goal: dict[str, float] = {}        # rad, what the servos were told last
        self.measured: dict[str, float] = {}
        self.states: dict[str, ServoState] = {}
        self._problems: dict[str, float] = {}   # problem -> since when

    # ---- angles <-> counts --------------------------------------------------------------------
    def _count(self, joint: str, angle: float) -> int:
        return round(self.calibration.zero[joint] + self.calibration.sign[joint] * angle / RAD_PER_COUNT)

    def _angle(self, joint: str, counts: float) -> float:
        return self.calibration.sign[joint] * (counts - self.calibration.zero[joint]) * RAD_PER_COUNT

    def channel_range(self, joint: str) -> tuple[float, float]:
        """Limits in the units used by a taught motion."""
        return (0.0, 1.0) if joint == GRIPPER else self._range[joint]

    def to_joint(self, channels: dict[str, float]) -> dict[str, float]:
        """Taught channels -> angles of the joints this robot has, within their range."""
        targets = {}
        for j in self.config.servos:
            if j not in channels:
                continue
            value = channels[j]
            if not math.isfinite(value):
                raise Fault(f"{j}: non-finite target")
            low, high = self.channel_range(j)
            limited = min(max(value, low), high)
            targets[j] = limited * self._range[j][1] if j == GRIPPER else limited
        return targets

    # ---- power ------------------------------------------------------------------------------------
    @contextmanager
    def powered(self) -> Iterator[Motors]:
        """Motors on inside the block; released however it ends."""
        try:
            self._power_on()
            yield self
        except Fault as fault:
            try:
                switch_off(self.bus, self.config.servos.values())
            except Fault as worse:
                raise Fault(f"{fault}\n{worse}") from fault
            raise
        except BaseException:
            switch_off(self.bus, self.config.servos.values())
            raise
        switch_off(self.bus, self.config.servos.values())

    def _power_on(self) -> None:
        servos = self.config.servos
        switch_off(self.bus, servos.values())       # a crashed program may have left them on
        for joint, i in servos.items():
            if self.bus.read(i, *OPERATING_MODE) != 0:
                raise BusError(f"{joint} (ID {i}) is not in position mode (register 33 must be 0)")
            low, high = self.limits[joint]
            if (self.bus.read(i, *MIN_ANGLE), self.bus.read(i, *MAX_ANGLE)) != (low, high):
                raise BusError(f"{joint} (ID {i}) was not set up for this robot; run: python -m robotcode.real setup")
        for joint, i in servos.items():
            angle = self._angle(joint, self.bus.position(i))
            low, high = self._range[joint]
            if not low - OUTSIDE <= angle <= high + OUTSIDE:
                raise Fault(f"{joint} stands at {math.degrees(angle):.0f} deg, outside its range "
                            f"{math.degrees(low):.0f}..{math.degrees(high):.0f}; move it back by hand")
            self.goal[joint] = min(max(angle, low), high)
            self.bus.write(i, TORQUE_LIMIT[0], round(1000 * self.config.torque[joint]), 2)
        # The old goal may be anywhere: replace it before the motor can act on it.
        self._send()
        self.bus.sync_write(TORQUE_ENABLE, dict.fromkeys(servos.values(), ON))
        self._problems.clear()

    # ---- one control tick ---------------------------------------------------------------------------
    def step(self, wanted: dict[str, float] | None, speed: float = math.inf) -> None:
        """Check every servo, then move the goals towards `wanted` (from `to_joint`), at most `speed` and
        each joint's own limit. None: hold still. Always counts one tick of time, however late it comes."""
        wanted = wanted or {}
        if not speed > 0:
            raise Fault("control speed must be positive")
        for joint, target in wanted.items():
            if joint not in self._range or not math.isfinite(target):
                raise Fault(f"{joint}: unknown joint or non-finite target")
        self._watch()
        for joint, target in wanted.items():
            most = min(speed, self.config.speed[joint]) * DT
            low, high = self._range[joint]
            target = min(max(target, low), high)
            here = self.goal[joint]
            self.goal[joint] = here + min(max(target - here, -most), most)
        if GRIPPER in self.measured:            # it is meant to be stopped by things: do not wind up
            reach = max(0.0, self.measured[GRIPPER] + SQUEEZE)
            self.goal[GRIPPER] = min(self.goal[GRIPPER], reach)
        self._send()

    def error(self, wanted: dict[str, float], *, include_gripper: bool = False) -> float:
        """How far (rad) the goals still are from `wanted`."""
        errors = [abs(a - self.goal[j]) for j, a in wanted.items() if j != GRIPPER]
        if include_gripper and GRIPPER in wanted:
            target = min(wanted[GRIPPER], max(0.0, self.measured[GRIPPER] + SQUEEZE)
                         if GRIPPER in self.measured else wanted[GRIPPER])
            errors.append(abs(target - self.goal[GRIPPER]))
        return max(errors, default=0.0)

    def gentle_time(self, target: dict[str, float] | None = None) -> float:
        """Control time for a transition from the current goals, or across the full stroke."""
        distance = ({j: high - low for j, (low, high) in self._range.items()} if target is None
                    else {j: abs(a - self.goal[j]) for j, a in target.items()})
        return max((a / min(GENTLE, self.config.speed[j]) for j, a in distance.items()), default=0.0)

    def _send(self) -> None:
        goals = {i: min(max(self._count(j, self.goal[j]), self.limits[j][0]), self.limits[j][1])
                 for j, i in self.config.servos.items()}
        self.bus.sync_write(GOAL_POSITION, goals)

    def _watch(self) -> None:
        now = self.bus.states(self.config.servos.values())
        problems = set()
        for joint, i in self.config.servos.items():
            state = now.get(i)
            if state is None:
                problems.add(f"{joint} (ID {i}) does not answer")
                continue
            self.states[joint] = state
            self.measured[joint] = angle = self._angle(joint, state.counts)
            if state.faults:
                problems.add(f"{joint} (ID {i}) reports {', '.join(state.faults)}")
            if state.temperature > self.config.max_temperature:
                problems.add(f"{joint} (ID {i}) is too hot")
            if not self.config.voltage[0] <= state.voltage <= self.config.voltage[1]:
                problems.add(f"{joint} (ID {i}) gets a wrong voltage")
            if joint != GRIPPER and abs(angle - self.goal[joint]) > BLOCKED:
                problems.add(f"{joint} (ID {i}) is blocked or too weak")
        time_now = self._clock()
        self._problems = {p: self._problems.get(p, time_now) for p in problems}
        for problem, since in self._problems.items():
            patience = next((s for words, s in PATIENCE.items() if words in problem), DEFAULT_PATIENCE)
            if time_now - since > patience:
                joint = problem.split()[0]
                s = self.states.get(joint)
                seen = f" ({s.voltage:.1f} V, {s.temperature} C, load {100 * s.load:.0f} %)" if s else ""
                raise Fault(f"stopped: {problem}{seen}")


def switch_off(bus: FeetechBus, ids: Iterable[int]) -> None:
    """All motors off at once, then ask each servo whether it is."""
    ids = list(ids)
    unsure = []
    try:
        for _ in range(3):                  # nobody confirms a broadcast
            bus.torque(ids, False)
        for i in ids:
            try:
                if bus.read(i, *TORQUE_ENABLE) != OFF:
                    unsure.append(i)
            except BusError:                # silent, or answering with a fault
                unsure.append(i)
    except OSError as exc:
        raise Fault("lost the connection while the motors may still be on: CUT THE POWER NOW") from exc
    if unsure:
        raise Fault(f"cannot tell whether servo {', '.join(map(str, unsure))} is off: CUT THE POWER NOW")


def setup(bus: FeetechBus, config: RobotConfig, pose: Callable[[str | None], None]) -> Calibration:
    """Once after building, moved by hand with the motors off. Centres every encoder on the calibration pose,
    learns the mounting directions, and stores range and strength in the servos themselves."""
    ids = list(config.servos.values())

    def centred(joint: str | None) -> None:
        pose(joint)
        if joint is not None:
            return
        for i in ids:
            bus.write(i, TORQUE_ENABLE[0], CENTRE, 1)
        bus.torque(ids, False)
        off = {i: c for i, c in bus.positions(ids).items() if abs(c - COUNTS_PER_TURN // 2) > CENTRED}
        if off:
            raise BusError(f"these servos did not centre at {COUNTS_PER_TURN // 2}: {off}. Hold still and repeat.")

    try:
        switch_off(bus, ids)
        for i in ids:                       # forget the range of an earlier setup
            bus.configure(i, {MIN_ANGLE: 0, MAX_ANGLE: COUNTS_PER_TURN - 1})
        calibration = calibrate(bus, config, centred)
        motors = Motors(bus, config, calibration)
        for joint, i in config.servos.items():
            low, high = motors.limits[joint]
            bus.configure(i, {MIN_ANGLE: low, MAX_ANGLE: high, MAX_TORQUE: round(1000 * config.torque[joint])})
        return calibration
    finally:
        switch_off(bus, ids)
