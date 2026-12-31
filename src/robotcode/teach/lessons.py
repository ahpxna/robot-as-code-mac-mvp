"""What the simulated person teaches in `robotcode.teach demo`: punches, walking a circle and a zigzag, and
picking up a bottle with the household robot."""
from __future__ import annotations

import math

import numpy as np

from ..boxing import ArmIK
from ..humanoid import ARM_JOINTS, posture
from ..math_utils import to_base
from ..skills import find_object, grasp_point, target_belief
from .bus import FeetechBus
from .leader import Leader, LeaderConfig, _kinematics, calibrate
from .motion import BASE, RATE_HZ, Motion, learn
from .person import SimulatedPerson, Waypoint
from .record import Recorder, channels_of
from .rover import XYZ, copy_hand, stand_before

REST = (1.6, {})                        # hold still: this is what separates two demonstrations
TABLE_START = {"base_x": -0.2, "base_y": 1.0, "base_yaw": 0.0}


def _strike(config: LeaderConfig, side: str, fist: tuple[float, float, float], waist_deg: float) -> dict[str, float]:
    """Arm and waist angles that put a glove at `fist` (pelvis frame)."""
    spec, body = _kinematics(config.robot)
    q = posture(spec, "guard") | {"waist_yaw": math.radians(waist_deg), f"{side}_elbow": math.radians(25)}
    return ArmIK(spec, body).solve(side, fist, q, [f"{side}_{j}" for j in ARM_JOINTS])[0]


def cross(config: LeaderConfig) -> list[Waypoint]:
    """A straight right to the head."""
    guard = posture(_kinematics(config.robot)[0], "guard")
    return [(0.30, _strike(config, "R", (0.62, 0.0, 0.52), 25)), (0.40, guard)]


def jab(config: LeaderConfig) -> list[Waypoint]:
    """A straight left to the head."""
    guard = posture(_kinematics(config.robot)[0], "guard")
    return [(0.25, _strike(config, "L", (0.62, 0.02, 0.52), -25)), (0.35, guard)]


def circle(config: LeaderConfig, radius: float = 0.40) -> list[Waypoint]:
    """Once around a circle, always facing the same way."""
    n = 32
    return [(0.17, {"base_x": TABLE_START["base_x"] + radius * math.sin(a),
                    "base_y": TABLE_START["base_y"] - radius * (1 - math.cos(a))})
            for a in (2 * math.pi * k / n for k in range(1, n + 1))]


def zigzag(config: LeaderConfig, legs: int = 4) -> list[Waypoint]:
    """Herringbone footwork: diagonally forward to the left, to the right, to the left ..."""
    x, y = TABLE_START["base_x"], TABLE_START["base_y"]
    out = []
    for k in range(legs):
        x += 0.22
        y += 0.22 if k % 2 == 0 else -0.22
        out += [(0.7, {"base_x": x, "base_y": y}), (0.15, {})]
    return out


LESSONS = {"cross": (cross, ["right", "waist"]), "jab": (jab, ["left", "waist"]),
           "circle": (circle, ["feet"]), "zigzag": (zigzag, ["feet"])}


class Classroom:
    """A simulated person at a simulated puppet, wired up like the real one down to the bytes on the bus."""

    def __init__(self, config: LeaderConfig, *, seed: int = 0, drop: float = 0.01, corrupt: float = 0.01):
        self.config = config
        self.person = SimulatedPerson(config, seed=seed)
        self.bus = FeetechBus(self.person.chain(drop=drop, corrupt=corrupt, seed=seed))
        calibration = calibrate(self.bus, config, self.person.obey)
        self.person.obey(None)
        self.leader = Leader(self.bus, config, calibration)

    def demonstrate(self, name: str, demos: int = 5) -> list[Motion]:
        """The person shows a lesson several times; the recorder cuts the stream into demonstrations."""
        script, parts = LESSONS[name]
        guard = posture(_kinematics(self.config.robot)[0], "guard")
        recorder = Recorder(name, channels_of(parts))
        while len(recorder.demos) < demos:
            back = [(1.0, guard | TABLE_START | {"gripper": 0.0}), REST]
            for _ in self.person.perform([*back, *script(self.config), REST]):
                recorder.add(self.person.clock, self.leader.poll(self.person.clock))
        return recorder.demos

    def teach(self, name: str, demos: int = 5) -> Motion:
        return learn(name, self.demonstrate(name, demos))

    def lead(self, name: str) -> Lead:
        """The person shows a lesson once, slowly enough for the robot to follow live."""
        return Lead(self, name)


class Lead:
    """Stands in for the Leader while the robot follows live: every poll lets the person move on."""

    def __init__(self, room: Classroom, name: str):
        self._room, self.finished = room, False
        script, parts = LESSONS[name]
        slow = 8.0 if parts == ["feet"] else 1.5
        guard = posture(_kinematics(room.config.robot)[0], "guard")
        for _ in room.person.perform([(1.0, guard | TABLE_START | {"gripper": 0.0})], slack=0.0):
            room.leader.poll(room.person.clock)
        self._moves = room.person.perform([(3.0, {}), *((slow * s, goal) for s, goal in script(room.config)), (4.0, {})])

    def poll(self, now: float):
        if next(self._moves, self) is self:
            self.finished = True
        return self._room.leader.poll(now)


# ---- picking up with the household robot --------------------------------------------------------
HAND_START = {"hand_x": 0.16, "hand_y": -0.20, "hand_z": 0.10, "gripper": 0.0}


class GraspLesson:
    """The person looks at the robot's gripper and at the object, and leads the gripper there."""

    def __init__(self, classroom: Classroom, sim, name: str):
        self.room, self.finished = classroom, False
        ctx = sim.stack
        obj = target_belief(ctx, name)
        truth = next(o for o in sim.scene.objects if o.color == obj.color and o.type == obj.type)
        # Where the object really is, seen from the robot: people look, they do not ask the robot's map.
        seen = to_base(sim.truth.robot_pose(), sim.truth.object_position(truth.name)[None, :2])[0]
        believed = to_base(ctx.pose, obj.position[None, :2])[0]
        way = grasp_point(ctx, obj) + [*(seen - believed), 0.0] - ctx.arm.gripper_position()
        for _ in classroom.person.perform([(1.0, HAND_START)], slack=0.0):
            classroom.leader.poll(classroom.person.clock)
        start = np.array([HAND_START[k] for k in XYZ])

        def at(*offset: float) -> dict[str, float]:
            return dict(zip(XYZ, map(float, start + way + offset)))

        self._moves = classroom.person.perform([
            (0.6, {}), (1.2, {"hand_z": at(0, 0, 0)["hand_z"]}), (1.0, at(-0.09, 0, 0)), (0.9, at(0, 0, 0)),
            (0.3, {"gripper": 1.0}), (0.5, {}), (0.8, at(0, 0, 0.08)), (0.9, at(-0.12, 0, 0.08)), (0.4, {})])
        self._steps = max(1, round(ctx.dt * RATE_HZ))

    def poll(self, now: float):
        for _ in range(self._steps):
            if next(self._moves, self) is self:
                self.finished = True
        return self.room.leader.poll(self.room.person.clock)


def teach_grasp(classroom: Classroom, sim, name: str) -> tuple[Motion, bool]:
    """One demonstration in a running simulation: (what the gripper did, whether it holds the object)."""
    ctx = sim.stack
    sim.idle(0.5)
    sim.run("find", find_object(ctx, name))
    if sim.run("approach", stand_before(ctx, name)) is None:
        raise RuntimeError(f"the robot could not get to the {name}")
    demo = sim.run("lesson", copy_hand(ctx, GraspLesson(classroom, sim, name), name))
    return demo, ctx.gripper.check().holding
