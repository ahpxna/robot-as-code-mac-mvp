"""The boxing humanoid does what the puppet does: live, or from a taught motion.

The robot keeps its own balance: the arms follow the taught joint angles (within joint and speed
limits), and the taught path over the ground becomes footsteps. The puppet's legs are never copied:
a hand cannot feel when the robot is about to fall.
"""
from __future__ import annotations

import math

import numpy as np

from ..balance import BalanceController, quat_to_mat
from ..humanoid import UPPER_JOINTS, initial, joint_type, rot_z, yaw_of
from .leader import Leader
from .library import HUMANOID_LIMITS
from .motion import BASE, Motion

STEP_LIMIT = (0.14, 0.10, math.radians(18))     # forward, sideways, turn per step
DEADBAND = (0.03, math.radians(4))
STALE_S = 0.2                                   # no news from the puppet for this long: hold still
JOIN_SPEED, JOIN_ACCEL = 1.0, 3.0               # rad/s, rad/s^2: get in step with the puppet gently
JOINED = 0.05                                   # rad
MAX_LAG = 0.20                                  # m the feet may fall behind before a taught motion waits
STUCK_S = 10.0                                  # s it waits for them before giving up


def _wrap(a: float) -> float:
    return math.remainder(a, 2 * math.pi)


class HumanoidFollower:
    """Turns channels into joint targets and footsteps for one robot."""

    def __init__(self, spec: dict, balance: BalanceController):
        self.balance = balance
        joints = spec["base"]["joints"]
        self._range = {j: np.radians(joints[joint_type(j)]["range"]) for j in UPPER_JOINTS}
        self.upper = dict(balance.upper)
        self._speed = JOIN_SPEED
        self._drift = 0.0                       # heading of the odometry frame in the world, from the IMU
        self._offset = np.zeros(2)              # and its position
        self._first_yaw: float | None = None
        self._origin: tuple[np.ndarray, float] | None = None

    # ---- where am I ------------------------------------------------------------------
    def _locate(self, state) -> None:
        """Footstep odometry with the heading of the IMU: feet slip a little every time the robot turns."""
        st = self.balance.status
        if st is None:
            return
        yaw = yaw_of(quat_to_mat(state.orientation))
        if self._first_yaw is None:
            self._first_yaw = yaw - st.yaw
        change = 0.05 * _wrap(yaw - self._first_yaw - st.yaw - self._drift)
        here = rot_z(self._drift)[:2, :2] @ st.pelvis[:2]
        self._drift += change                   # the robot turned on the spot: its position stays
        self._offset += here - rot_z(self._drift)[:2, :2] @ st.pelvis[:2]

    def _stance(self) -> tuple[np.ndarray, float]:
        """Middle of the feet and heading of the stance in the world, once the queued steps are done."""
        feet = {s: f.copy() for s, f in self.balance.feet.items()}
        for step in self.balance.steps:
            feet[step.side] = step.goal
        centre = np.mean([f[:2] for f in feet.values()], axis=0)
        return self._offset + rot_z(self._drift)[:2, :2] @ centre, self.balance.heading(feet) + self._drift

    def base(self) -> tuple[float, float, float]:
        """Where the robot stands relative to where it started following (x, y, yaw)."""
        centre, heading = self._stance()
        origin, first = self._origin or (centre, heading)
        x, y = rot_z(-first)[:2, :2] @ (centre - origin)
        return float(x), float(y), _wrap(heading - first)

    def lag(self, goal: dict[str, float]) -> float:
        """Distance (m) between where the feet should be and where they are."""
        x, y, _ = self.base()
        return math.hypot(goal["base_x"] - x, goal["base_y"] - y) if BASE[0] in goal else 0.0

    def pose_error(self, goal: dict[str, float]) -> float:
        return max((abs(self.upper[j] - np.clip(goal[j], *self._range[j])) for j in UPPER_JOINTS if j in goal),
                   default=0.0)

    # ---- control -----------------------------------------------------------------------
    def update(self, goal: dict[str, float] | None, state, dt: float) -> dict[str, float]:
        """One control tick. `goal` None: stand still in the current pose."""
        self._locate(state)
        ready = self.balance.ready and self.balance.status is not None
        if ready and self._origin is None:
            self._origin = self._stance()
        if goal is None or not ready:
            self._speed = JOIN_SPEED
        else:
            # In step with the goal: no reason to hold back any longer.
            self._speed = math.inf if self.pose_error(goal) < JOINED else self._speed + JOIN_ACCEL * dt
            for j in UPPER_JOINTS:
                if j in goal:
                    most = min(self._speed, 1.1 * HUMANOID_LIMITS[j]) * dt
                    wanted = float(np.clip(goal[j], *self._range[j]))
                    self.upper[j] += min(max(wanted - self.upper[j], -most), most)
            if BASE[0] in goal and not self.balance.stepping:
                self._step_towards(goal)
        return self.balance.update(state, self.upper)

    def _step_towards(self, goal: dict[str, float]) -> None:
        x, y, yaw = self.base()
        ahead, left = rot_z(-yaw)[:2, :2] @ np.array([goal["base_x"] - x, goal["base_y"] - y])
        turn = _wrap(goal["base_yaw"] - yaw)
        if math.hypot(ahead, left) < DEADBAND[0] and abs(turn) < DEADBAND[1]:
            return
        size = math.sqrt(sum((e / m) ** 2 for e, m in zip((ahead, left, turn), STEP_LIMIT)))
        part = 1.0 / max(1.0, size)
        self.balance.move(part * ahead, part * left, part * turn)


# ---- what to follow ---------------------------------------------------------------------------
class Playback:
    """A taught motion. Its clock waits while the feet are too far behind."""

    def __init__(self, motion: Motion, dt: float):
        self.motion, self._dt = motion, dt
        self.t: float | None = None             # None: still moving into the first pose
        self._waited = 0.0

    @property
    def stuck(self) -> bool:
        return self._waited > STUCK_S

    def goal(self, now: float, follower: HumanoidFollower) -> dict[str, float]:
        if self.t is None:
            first = self.motion.at(0.0)
            if not follower.balance.ready or follower.pose_error(first) > 0.02:
                return first
            self.t = 0.0
        goal = self.motion.at(self.t)
        if follower.lag(goal) < MAX_LAG:
            self.t, self._waited = self.t + self._dt, 0.0
        else:
            self._waited += self._dt
        return goal

    def done(self, follower: HumanoidFollower) -> bool:
        if self.t is None or self.t < self.motion.duration:
            return False
        last = self.motion.at(self.motion.duration)
        return follower.balance.weight_centred and follower.pose_error(last) < 0.02 and follower.lag(last) < 0.05


class Live:
    """The puppet itself. Arms are copied as they are; the feet follow how far the puppet has moved."""

    stuck = False                               # the person sees it and decides

    def __init__(self, leader: Leader):
        self.leader = leader
        self.reading = None
        self._start: tuple[float, float, float] | None = None

    def goal(self, now: float, follower: HumanoidFollower) -> dict[str, float] | None:
        self.reading = self.leader.poll(now)
        if self.reading is None or self.reading.age > STALE_S or not follower.balance.ready:
            return None
        c = dict(self.reading.channels)
        if BASE[0] not in c:                    # a puppet without the table arm
            return c
        if self._start is None:
            self._start = tuple(c[k] for k in BASE)
        x0, y0, yaw0 = self._start
        x, y = rot_z(-yaw0)[:2, :2] @ np.array([c["base_x"] - x0, c["base_y"] - y0])
        return c | {"base_x": float(x), "base_y": float(y), "base_yaw": c["base_yaw"] - yaw0}

    def done(self, follower: HumanoidFollower) -> bool:
        return False


# ---- fighters for robotcode.match -------------------------------------------------------------------
class Pupil:
    """A fighter that follows a source (Playback, Live) instead of thinking for itself. Without a source
    it stands in its guard: a sparring dummy."""

    def __init__(self, corner, robot, source=None, *, rate_hz: float = 100.0, log=None):
        self.name, self.robot, self.source = corner.name, robot, source
        self.balance = BalanceController(corner.spec, rate_hz)
        self.balance.set_stance(*initial(corner.spec))
        self.follower = HumanoidFollower(corner.spec, self.balance)
        self.fallen = False
        self.thrown: list = []                  # punches and kicks of the boxing program: none
        self.moves = self.kicks = self
        self._dt = 1.0 / rate_hz
        self._log = log or (lambda msg: None)

    def signal(self, name: str, now: float) -> None:
        """Referee calls do not concern a robot that is being led."""

    @property
    def done(self) -> bool:
        return self.source is not None and self.source.done(self.follower)

    def tick(self, now: float) -> None:
        state = self.robot.read_state()
        if self.fallen:
            return
        goal = self.source.goal(now, self.follower) if self.source else None
        targets = self.follower.update(goal, state, self._dt)
        if self.balance.status.fallen:
            self.fallen = True
            self.robot.emergency_stop(True)
            self._log(f"{self.name} is down")
            return
        self.robot.command_joints(targets)
