"""Kicks for the humanoid: one leg strikes while the other one balances.

A kick is a long footstep. The balance controller shifts the weight onto the stance foot exactly as
for a step, and only then hands the other leg to a KickSwing, which moves the ankle through

    lift -> extend -> hold -> retract -> lower        (all relative to the floor-fixed stance frame)

The swing leaves early when the foot feels the opponent (retract) or when the robot is losing its
balance (lower at once). Onboard code only: it reads the robot's own sensors and estimates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .balance import BalanceController
from .humanoid import _SIGNS, LEG_JOINTS, hip_position, leg_geometry, leg_ik, rot_z

PHASES = ("lift", "extend", "hold", "retract", "lower")


def is_kick(move: dict) -> bool:
    return move.get("kind") == "kick"


def _within(value: float, low: float, high: float, soft: float = math.radians(5)) -> float:
    """Limit a joint angle without a kink: a hard stop in the plan would read as a huge acceleration,
    and the stance leg would brace against a push that never comes."""
    if value > high - soft:
        return high - soft + soft * math.tanh((value - high + soft) / soft)
    if value < low + soft:
        return low + soft + soft * math.tanh((value - low - soft) / soft)
    return value


def striking_leg_ik(spec: dict, side: str, ankle: np.ndarray, toes_up: float, hip_yaw: float | None = None) -> dict[str, float]:
    """Joint angles for a raised leg: ankle position (pelvis frame) and ankle flexion `toes_up` (rad).

    Unlike a standing leg there is no floor to be parallel to, so the foot simply follows the shank.
    With `hip_yaw` None the leg swings in the vertical plane through the hip and the ankle (valid up
    to and above a horizontal leg); a given hip yaw leaves the sideways part to the hip roll (low,
    wide swings). Targets beyond the leg's reach are met with an almost straight knee.
    """
    geo = leg_geometry(spec)
    a, b = geo["thigh"], geo["shank"]
    limits = {j: [math.radians(v) for v in spec["base"]["joints"][j]["range"]] for j in LEG_JOINTS}
    v = np.asarray(ankle, dtype=float) - hip_position(spec, side)
    sign = _SIGNS[side]["hip_yaw"]
    yaw = math.atan2(v[1], max(v[0], 0.05)) if hip_yaw is None else hip_yaw
    yaw = sign * _within(sign * yaw, *limits["hip_yaw"])
    v = rot_z(-yaw) @ v
    roll = 0.0 if hip_yaw is None else math.atan2(v[1], max(0.05, -v[2]))
    down = math.hypot(v[1], v[2]) * (1.0 if v[2] < 0 else -1.0) if hip_yaw is not None else -v[2]
    length = min(math.hypot(v[0], down), 0.985 * (a + b))
    knee = math.acos(min(1.0, max(-1.0, (length ** 2 - a * a - b * b) / (2 * a * b))))
    thigh = math.atan2(v[0], down) + math.atan2(b * math.sin(knee), a + b * math.cos(knee))   # forward of vertical
    textbook = {"hip_yaw": yaw, "hip_roll": roll, "hip_pitch": -thigh, "knee": knee, "ankle_pitch": -toes_up,
                "ankle_roll": 0.0}
    return {f"{side}_{j}": _within(_SIGNS[side][j] * textbook[j], *limits[j]) for j in LEG_JOINTS}


def _smooth(u: float) -> float:
    """Minimum-jerk 0 -> 1: no steps in speed or acceleration, so none in the load on the stance leg."""
    u = min(1.0, max(0.0, u))
    return u * u * u * (10 - 15 * u + 6 * u * u)


@dataclass
class KickPose:
    ankle: np.ndarray             # stance frame, m
    free: float                   # 0 = foot kept level like a step, 1 = foot follows the shank
    toes_up: float                # ankle flexion when free, rad
    hip_yaw: float | None         # None: leg plane through the ankle
    lean: float                   # torso pitch, rad (+ = forwards)
    rise: float                   # pelvis raised by this much, m


@dataclass
class KickSwing:
    """Path of the kicking foot. Times are on the balance controller's clock."""
    side: str
    cfg: dict
    heading: float                # of the stance, rad
    strike: np.ndarray            # ankle, stance frame
    chamber: np.ndarray | None = None
    phase: str = "wait"           # wait (weight shift), then PHASES, then done
    since: float = 0.0
    origin: KickPose | None = None
    current: KickPose | None = None
    home: np.ndarray | None = None
    aborted: bool = False
    landed: bool = False          # the foot felt the opponent
    log: list = field(default_factory=list)
    hip: np.ndarray | None = None  # of the kicking leg at lift-off, stance frame

    @property
    def duration(self) -> float:
        return sum(self.cfg[f"{p}_s"] for p in PHASES)

    @property
    def lowering(self) -> bool:
        return self.phase in ("lower", "done")

    def lift_off(self, now: float, ankle: np.ndarray, home: np.ndarray, hip: np.ndarray) -> None:
        """The foot leaves the floor at `ankle` and will come back to `home`."""
        self.home, self.hip = np.array(home, dtype=float), np.array(hip, dtype=float)
        forward, out, height = self.cfg["chamber"]
        # Folded in front of its own hip, wherever the weight shift has taken that.
        self.chamber = hip + rot_z(self.heading) @ np.array([forward, out if self.side == "L" else -out, 0.0])
        self.chamber[2] = height
        self.current = KickPose(np.array(ankle, dtype=float), 0.0, 0.0, None, 0.0, 0.0)
        self._enter("lift", now)
        self.aim(self.strike)

    def aim(self, strike: np.ndarray) -> None:
        """Strike point for the ankle (stance frame); it can move until the leg starts to extend. It is
        pulled in to what the leg reaches with the knee still bent: a straightening knee needs joint
        accelerations (and so a push on the stance leg) without limit."""
        if self.phase not in ("wait", "lift"):
            return
        self.strike = np.array(strike, dtype=float)
        if self.hip is None:
            return
        up = self.strike[2] - self.hip[2] - self.cfg.get("rise", 0.0)
        level = self.strike[:2] - self.hip[:2]
        room = math.sqrt(max(0.0, self.cfg["reach"] ** 2 - up ** 2))
        distance = float(np.linalg.norm(level))
        if distance > room:
            self.strike[:2] = self.hip[:2] + level * room / distance

    def retract(self, now: float) -> None:
        """The kick connected: pull the leg back."""
        if self.phase in ("extend", "hold"):
            self.landed = True
            self._enter("retract", now)

    def abort(self, now: float) -> None:
        """Losing balance: put the foot down now."""
        if self.phase in ("lift", "extend", "hold", "retract"):
            self.aborted = True
            self._enter("lower", now)

    def remaining(self, now: float) -> float:
        """Time until the foot is back on the floor if nothing else happens."""
        if self.phase == "done":
            return 0.0
        i = PHASES.index(self.phase)
        return max(0.0, self.cfg[f"{self.phase}_s"] - (now - self.since)) + sum(self.cfg[f"{p}_s"] for p in PHASES[i + 1:])

    def _enter(self, phase: str, now: float) -> None:
        self.phase, self.since, self.origin = phase, now, self.current
        self.log.append((round(now, 3), phase))

    def _goal(self, phase: str) -> KickPose:
        c = self.cfg
        lean, rise = -math.radians(c.get("lean_back_deg", 0.0)), c.get("rise", 0.0)
        side = 1.0 if self.side == "L" else -1.0
        yaw = {k: side * math.radians(c[k]) if k in c else None for k in ("chamber_hip_yaw", "strike_hip_yaw")}
        if phase in ("lift", "retract"):
            return KickPose(self.chamber, 1.0, math.radians(c.get("chamber_toes_up", 20)), yaw["chamber_hip_yaw"],
                            0.5 * lean, rise)
        if phase == "lower":
            return KickPose(self.home, 0.0, 0.0, None, 0.0, 0.0)
        return KickPose(self.strike, 1.0, math.radians(c.get("strike_toes_up", 0)), yaw["strike_hip_yaw"], lean, rise)

    def _locate(self, now: float) -> tuple[str, float, KickPose]:
        """Phase running at `now` (>= since), when it began and from which pose."""
        phase, since, origin = self.phase, self.since, self.origin
        while phase in PHASES and now - since >= self.cfg[f"{phase}_s"] - 1e-9:
            since += self.cfg[f"{phase}_s"]
            origin = self._goal(phase)
            i = PHASES.index(phase) + 1
            phase = PHASES[i] if i < len(PHASES) else "done"
        return phase, since, origin

    def at(self, now: float) -> KickPose:
        """Planned foot pose at `now` (looking ahead is fine; does not change the swing)."""
        phase, since, o = self._locate(now)
        if phase not in PHASES:
            return o
        g = self._goal(phase)
        u = min(1.0, max(0.0, (now - since) / max(1e-9, self.cfg[f"{phase}_s"])))
        s, across = _smooth(u), _smooth(u)
        free = o.free + s * (g.free - o.free)
        if phase == "lift":                                          # clear the floor before travelling
            across = _smooth((u - 0.15) / 0.85)
        elif phase == "lower":                                       # over its spot first, then down, foot level
            across = _smooth(u / 0.75)
            free = o.free * (1.0 - _smooth(u / 0.65))
        ankle = np.array([*(o.ankle[:2] + across * (g.ankle[:2] - o.ankle[:2])), o.ankle[2] + s * (g.ankle[2] - o.ankle[2])])
        yaw = None
        if o.hip_yaw is not None or g.hip_yaw is not None:
            a = o.hip_yaw if o.hip_yaw is not None else g.hip_yaw
            b = g.hip_yaw if g.hip_yaw is not None else o.hip_yaw
            yaw = a + s * (b - a)
        return KickPose(ankle, free, o.toes_up + s * (g.toes_up - o.toes_up), yaw,
                        o.lean + s * (g.lean - o.lean), o.rise + s * (g.rise - o.rise))

    def advance(self, now: float) -> KickPose:
        """Foot pose for this tick; moves on to the next phase when its time is up."""
        phase, since, origin = self._locate(now)
        if phase != self.phase:
            self.phase, self.since, self.origin = phase, since, origin
            self.log.append((round(since, 3), phase))
        self.current = self.at(now)
        return self.current

    def joints(self, spec: dict, pose: KickPose, ankle_p: np.ndarray, level_foot: np.ndarray) -> dict[str, float]:
        """Leg joints for the ankle at `ankle_p` (pelvis frame); `level_foot` is the orientation a
        stepping foot would have. The two solutions share the ankle position, so blending is smooth."""
        level, _ = leg_ik(spec, self.side, ankle_p, level_foot)
        if pose.free <= 0.0:
            return level
        raised = striking_leg_ik(spec, self.side, ankle_p, pose.toes_up, pose.hip_yaw)
        return {j: level[j] + pose.free * (raised[j] - level[j]) for j in level}


class KickExecutor:
    """Starts kicks, watches the balance while one leg is in the air and feels the impact."""

    def __init__(self, spec: dict, balance: BalanceController):
        self.spec, self.balance = spec, balance
        self.moves = {n: m for n, m in spec.get("moves", {}).items() if is_kick(m)}
        cfg = spec.get("boxing", {})
        self.contact_force = cfg.get("foot_contact", 25.0)           # N on the kicking sole
        self.abort_error = cfg.get("kick_abort_error", 0.07)         # m of capture-point error
        self.swing: KickSwing | None = None
        self.thrown: list[tuple[float, str]] = []
        self.aborted = 0

    @property
    def busy(self) -> bool:
        return self.swing is not None

    def leg_of(self, name: str) -> str:
        lead = self.balance.lead
        return lead if self.moves[name]["leg"] == "lead" else ("R" if lead == "L" else "L")

    def in_range(self, name: str, distance: float) -> bool:
        near, far = self.moves[name]["range"]
        return near <= distance <= far

    def start(self, name: str, target: np.ndarray, now: float) -> bool:
        """Kick at `target`, the opponent's torso centre in the stance frame. Refused until the weight is
        back between the feet: a kick out of the previous step's weight shift tends to be aborted."""
        bal = self.balance
        if self.busy or name not in self.moves or not bal.weight_centred or not bal.ready or bal.status is None:
            return False
        self.swing = KickSwing(self.leg_of(name), self.moves[name], bal.heading(), np.zeros(3))
        self.aim(target)
        bal.kick(self.swing)
        self.thrown.append((now, name))
        return True

    def aim(self, target: np.ndarray) -> None:
        """Follow a moving opponent (stance frame) until the leg extends."""
        sw = self.swing
        if sw is None:
            return
        side = sw.cfg.get("side", 0.0) * (1.0 if sw.side == "L" else -1.0)
        ankle = np.array([*target[:2], 0.0]) + rot_z(sw.heading) @ np.array([-sw.cfg["standoff"], side, 0.0])
        ankle[2] = sw.cfg["height"]
        sw.aim(ankle)

    def update(self, state) -> None:
        """Call once per tick, before BalanceController.update."""
        sw = self.swing
        if sw is None:
            return
        bal = self.balance
        if not any(st.kick is sw for st in bal.steps):               # landed, or given up during the weight shift
            self.swing = None
            return
        if sw.phase == "wait":
            return
        st = bal.status
        if float(np.linalg.norm(st.capture_point - st.capture_ref)) > self.abort_error and not sw.lowering:
            sw.abort(bal.clock)
            self.aborted += 1
        touch = state.touch.get(f"{sw.side}_heel_force", 0.0) + state.touch.get(f"{sw.side}_toe_force", 0.0)
        if touch > self.contact_force:
            sw.retract(bal.clock)
