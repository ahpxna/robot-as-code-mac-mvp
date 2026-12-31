"""The household robot learns from the puppet: picking things up with its arm, driving paths.

The robot's gripper copies how the puppet's hand moves (1 cm = 1 cm, starting wherever the gripper is).
What gets recorded is the path of the robot's own gripper together with the place of the object, so a
taught grasp can be moved to wherever the robot sees the object next time.
"""
from __future__ import annotations

import math

import numpy as np

from ..math_utils import clamp
from ..skills import SkillResult, grasp_point, look, target_belief
from .leader import HAND
from .motion import BASE, RATE_HZ, Motion, learn, shift

XYZ = HAND[:3]
PATIENCE = 6.0                          # s a taught grasp may wait for the arm and the fingers, all in all
STUCK_S = 5.0                           # s without getting closer to the path: something is in the way
LOOK_AHEAD = 0.15                       # m: the point in front of the wheels that is steered along a path


class ArmFollower:
    """Gripper position and opening -> joint setpoints, within the arm's speed limits."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.joints = ctx.arm.measured()
        self.goal = dict(self.joints)

    def follow(self, point: np.ndarray, closed: float) -> None:
        ctx = self.ctx
        self.goal, _ = ctx.kin.ik(point, self.joints)
        for j in ctx.arm.joints:
            step = ctx.arm.max_speed[j] * ctx.dt
            self.joints[j] += clamp(self.goal[j] - self.joints[j], -step, step)
        ctx.arm.setpoint = {j: self.joints[j] for j in ctx.arm.joints}
        ctx.hal.command_joints(ctx.arm.setpoint)
        ctx.hal.command_gripper(ctx.gripper.travel * closed)

    def lag(self) -> float:
        """How far the gripper is behind the nearest place it can reach (m)."""
        return float(np.linalg.norm(self.ctx.arm.gripper_position(self.goal) - self.ctx.arm.gripper_position()))


def stand_before(ctx, name: str):
    """Generator: drive to where the arm can reach the object, look at it, open the gripper.
    Returns the belief about the object, or None."""
    obj = target_belief(ctx, name)
    if obj is None:
        return None
    surface = ctx.prior.surfaces.get(obj.support) if obj.support else None
    shortest, longest = ctx.kin.limits["reach"]
    x0 = ctx.kin.site("grasp_site", {**ctx.kin.default_joints(), "reach": shortest})[0][0]
    poses = ctx.nav.manipulation_poses(obj.position[:2], surface, reach_min=x0 + 0.12, reach_max=x0 + longest - 0.03,
                                       ideal_reach=x0 + 0.15)
    yield from ctx.arm.stow()
    for pose in poses[:3]:
        if (yield from ctx.nav.approach(pose)).ok:
            break
    else:
        return None
    seen = yield from look(ctx, forget=False)
    yield from ctx.gripper.open()
    return next((o for o in seen if o.id == obj.id), None)


def copy_hand(ctx, source, object_name: str | None = None):
    """Generator: the gripper follows the puppet until `source.finished`. Returns the demonstration.

    `source.poll(now)` gives the puppet's Reading (or None)."""
    arm = ArmFollower(ctx)
    start = ctx.arm.gripper_position()
    obj = target_belief(ctx, object_name) if object_name else None
    where = grasp_point(ctx, obj) if obj else None
    first, samples = None, []
    while not source.finished:
        reading = source.poll(ctx.time)
        if reading is not None and reading.age < 0.2:
            hand = np.array([reading.channels[k] for k in XYZ])
            first = hand if first is None else first
            point, closed = start + hand - first, reading.channels["gripper"]
            arm.follow(point, closed)
            samples.append((*point, closed))
        elif samples:
            samples.append(samples[-1])
        yield
    # The robot runs at its own rate; motions are kept at RATE_HZ.
    if len(samples) < 2 or (len(samples) - 1) * ctx.dt < 1 / RATE_HZ:
        raise ValueError("the puppet did not provide enough readings for a grasp")
    data = np.array(samples)
    t = np.arange(len(data)) * ctx.dt
    grid = np.arange(int(t[-1] * RATE_HZ) + 1) / RATE_HZ
    channels = {k: np.interp(grid, t, data[:, i]) for i, k in enumerate(HAND)}
    return Motion("demo", channels, meta={"object": [float(v) for v in where]} if obj else {})


class HandLesson:
    """The real puppet as a source for `copy_hand`. The demonstration is over once the gripper is closed
    and the puppet is held still."""

    STILL_S, STILL_M = 1.2, 0.015

    def __init__(self, leader):
        self.leader, self.finished = leader, False
        self._at, self._since = None, 0.0

    def poll(self, now: float):
        reading = self.leader.poll(now)
        if reading is None or reading.age >= 0.2:
            self._at = None
        else:
            hand = np.array([reading.channels[k] for k in XYZ])
            if self._at is None or np.linalg.norm(hand - self._at) > self.STILL_M:
                self._at, self._since = hand, now
            self.finished = reading.channels["gripper"] > 0.5 and now - self._since > self.STILL_S
        return reading


def closing_time(m: Motion) -> float:
    closed = m.channels["gripper"] > 0.5
    if not closed.any() or closed[0]:
        raise ValueError(f"motion {m.name!r}: the gripper never closes, so this is not a grasp")
    return int(np.argmax(closed)) / RATE_HZ


def _move_to(m: Motion, place: np.ndarray) -> Motion:
    """The same grasp for an object at `place`."""
    ahead, left, up = (float(v) for v in place - np.array(m.meta["object"]))
    # Height and side are right from the start, so that nothing brushes the edge of a higher table.
    return shift(shift(m, {XYZ[1]: left, XYZ[2]: up}, by=0.0), {XYZ[0]: ahead}, by=closing_time(m))


def learn_grasp(name: str, demos: list[Motion]) -> Motion:
    """Average demonstrations although the object stood somewhere else each time."""
    middle = np.mean([d.meta["object"] for d in demos], axis=0)
    m = learn(name, [_move_to(d, middle) for d in demos])
    m.meta["object"] = [round(float(v), 4) for v in middle]
    return m


def pick_as_taught(ctx, motion: Motion, name: str):
    """Generator: take hold of an object the way it was taught, wherever the object stands now."""
    obj = yield from stand_before(ctx, name)
    if obj is None:
        return SkillResult(False, f"I cannot see or reach a {name}")
    m = _move_to(motion, grasp_point(ctx, obj))
    path = np.stack([m.channels[k] for k in XYZ], axis=1)
    # On the way there the arm may cut a corner it cannot reach; from the grasp on it has to be exact.
    misses = [ctx.kin.ik(p, ctx.state.joints)[1] for p in path[round(closing_time(m) * RATE_HZ)::25]]
    if max(misses) > 0.02:
        return SkillResult(False, f"the {obj.label} stands too far from where the grasp was taught")
    yield from ctx.arm.move_to(path[0], order=("lift", "side"))
    arm = ArmFollower(ctx)
    t, waited = 0.0, 0.0
    while t < m.duration:
        goal = m.at(t)
        point = np.array([goal[k] for k in XYZ])
        closing = goal["gripper"] > 0.5
        arm.follow(point, 1.0 if closing else goal["gripper"])
        yield
        # Real arms lag behind: wait for them instead of cutting the corner into the object.
        gripping = closing and not ctx.gripper.check().holding
        if arm.lag() > 0.015 or gripping:
            waited += ctx.dt
            if waited > PATIENCE:
                break
        else:
            t += ctx.dt
    if not ctx.gripper.check().holding:
        yield from ctx.gripper.open()
        yield from ctx.arm.stow()
        return SkillResult(False, f"the {obj.label} is not in the gripper")
    ctx.world.mark_held(obj.id)
    yield from ctx.arm.stow(holding=True)
    if not ctx.gripper.check().holding:
        ctx.world.mark_released([ctx.pose[0], ctx.pose[1], 0.0], None, ctx.time)
        return SkillResult(False, f"dropped the {obj.label} while pulling the arm in")
    return SkillResult(True, f"picked up the {obj.label} as taught", {"object": obj.id})


def drive_path(ctx, motion: Motion):
    """Generator: drive a taught ground path. The wheels cannot slide sideways, so the robot turns into
    the path instead of keeping the taught heading. It drives exactly where it was shown and does not go around things.
    Returns the largest distance from the path (m), or None if it bumped into something or got stuck."""
    x0, y0, yaw0 = ctx.pose
    c, s = math.cos(yaw0), math.sin(yaw0)
    # The steered point sits in front of the wheels: shift the path so that it starts there.
    px, py = motion.channels[BASE[0]] + LOOK_AHEAD, motion.channels[BASE[1]]
    path = np.stack([x0 + c * px - s * py, y0 + s * px + c * py], axis=1)
    worst, t, waited = 0.0, 0.0, 0.0
    bumps = ctx.safety.collisions
    while t < motion.duration + 0.5:
        i = min(round(t * RATE_HZ), len(path) - 1)
        x, y, yaw = ctx.pose
        point = np.array([x + LOOK_AHEAD * math.cos(yaw), y + LOOK_AHEAD * math.sin(yaw)])
        error = path[i] - point
        worst = max(worst, float(np.min(np.linalg.norm(path - point, axis=1))))
        speed = (path[min(i + 5, len(path) - 1)] - path[max(i - 5, 0)]) * RATE_HZ / 10
        ux, uy = speed + 2.0 * error
        ctx.drive.command(ux * math.cos(yaw) + uy * math.sin(yaw),
                          (-ux * math.sin(yaw) + uy * math.cos(yaw)) / LOOK_AHEAD, ctx.dt)
        if np.linalg.norm(error) < 0.10:
            t, waited = t + ctx.dt, 0.0
        else:
            waited += ctx.dt
        if waited > STUCK_S or ctx.safety.collisions > bumps:
            ctx.drive.command(0.0, 0.0, ctx.dt)
            return None
        yield
    return worst
