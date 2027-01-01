"""Grow physical coffee trees and measure harvesting outcomes in simulation."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Iterable

import mujoco
import numpy as np

from .description import el

RIPENESS = ("ripe", "turning", "green")

COLORS = {
    "ripe": (0.78, 0.05, 0.06, 1.0),
    "turning": (0.93, 0.55, 0.08, 1.0),
    "green": (0.55, 0.75, 0.20, 1.0),
    "leaf": (0.06, 0.26, 0.09, 1.0),
    "bark": (0.36, 0.25, 0.16, 1.0),
}

CHERRY_DENSITY = 1050.0
BRANCH_RADIUS = 0.004
BRANCH_MASS = 0.05
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
EQUALITY = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)


@dataclass
class Cherry:
    name: str
    tree: str
    ripeness: str
    position: np.ndarray
    strength: float
    radius: float

    @property
    def mass(self) -> float:
        return CHERRY_DENSITY * 4.0 / 3.0 * math.pi * self.radius ** 3


@dataclass
class Orchard:
    cherries: list[Cherry]
    bodies: list[ET.Element]
    equalities: list[ET.Element]
    config: dict


def _branch(name: str, origin: np.ndarray, azimuth: float, length: float, stiffness: float) -> ET.Element:
    body = ET.Element("body", name=name)
    body.set("pos", " ".join(f"{v:.8f}" for v in origin))
    body.set("euler", f"0 0 {azimuth:.8f}")
    body.set("gravcomp", "1")

    inertia = BRANCH_MASS * (length ** 2 / 3.0 + BRANCH_RADIUS ** 2 / 4.0)
    damping = 0.9 * 2.0 * math.sqrt(stiffness * inertia)

    el(body, "joint", name=f"{name}_yaw", type="hinge", axis=[0, 0, 1],
       stiffness=stiffness, damping=damping)
    el(body, "joint", name=f"{name}_pitch", type="hinge", axis=[0, 1, 0],
       stiffness=stiffness, damping=damping)
    el(body, "geom", name=f"{name}_geom", type="capsule",
       fromto=[0, 0, 0, length, 0, 0], size=[BRANCH_RADIUS],
       mass=BRANCH_MASS, rgba=COLORS["bark"], contype=0, conaffinity=2)
    return body


def _leaf(branch: ET.Element, r: float, rng: np.random.Generator) -> None:
    angle = rng.uniform(0, 2 * math.pi)
    distance = rng.uniform(0.02, 0.045)
    el(branch, "geom", type="ellipsoid",
       pos=[r, distance * math.cos(angle), distance * math.sin(angle)],
       size=[0.035, 0.016, 0.001],
       euler=rng.uniform(-math.pi, math.pi, 3).tolist(),
       rgba=COLORS["leaf"], mass=0, contype=0, conaffinity=0)


def _cherry_body(cherry: Cherry) -> ET.Element:
    body = ET.Element("body", name=cherry.name)
    body.set("pos", " ".join(f"{v:.8f}" for v in cherry.position))
    el(body, "freejoint", name=f"{cherry.name}_free")
    el(body, "geom", name=f"{cherry.name}_geom", type="sphere",
       size=[cherry.radius], mass=cherry.mass, rgba=COLORS[cherry.ripeness],
       contype=1, conaffinity=1, condim=6, friction="0.9 0.005 0.0003",
       # Contact stiffness scales with mass: at the defaults a 2 g cherry would be squeezed flat by 1 N.
       solref=[0.006, 1], solimp=[0.98, 0.995, 0.001], solmix=100)
    return body


def grow(world: dict, rng: np.random.Generator) -> Orchard:
    """Keep the generated geometry and stem strengths reproducible from the seed."""
    config = world["orchard"]
    orchard = Orchard([], [], [], config)
    equality = ET.Element("equality")
    probabilities = [config["ripeness"][kind] for kind in RIPENESS]
    accepted: list[np.ndarray] = []

    for tree, place in world["places"].items():
        if place.get("kind") != "tree":
            continue

        x, y = place["pose"][:2]
        heights = np.linspace(*config["heights"], config["branches"])
        phase = rng.uniform(0, 2 * math.pi)

        for i, height in enumerate(heights, 1):
            name = f"{tree}_b{i:02d}"
            origin = np.array([x, y, height + rng.uniform(-0.02, 0.02)])
            azimuth = phase + (i - 1) * GOLDEN_ANGLE + rng.uniform(-0.15, 0.15)
            length = float(rng.uniform(*config["branch_length"]))
            branch = _branch(name, origin, azimuth, length, config["branch_stiffness"])
            orchard.bodies.append(branch)

            c, s = math.cos(azimuth), math.sin(azimuth)
            along = np.array([c, s, 0.0])
            across = np.array([-s, c, 0.0])
            up = np.array([0.0, 0.0, 1.0])
            number = 0

            for r in np.arange(0.13, length - 0.02 + 1e-9, config["node_spacing"]):
                for _ in range(config["leaves_per_node"]):
                    _leaf(branch, float(r), rng)

                if rng.random() >= config["node_fill"]:
                    continue

                count = int(rng.integers(1, config["max_per_node"] + 1))
                slots = rng.choice(6, size=count, replace=False)
                offset = rng.uniform(0, 2 * math.pi)

                for slot in slots:
                    angle = offset + slot * math.pi / 3.0
                    position = origin + r * along + 0.0145 * (
                        math.cos(angle) * across + math.sin(angle) * up
                    )
                    if any(np.linalg.norm(position - other) < 0.0175 for other in accepted):
                        continue

                    ripeness = str(rng.choice(RIPENESS, p=probabilities))
                    mean, sd = config["stem_strength"][ripeness]
                    strength = max(0.4 * mean, float(rng.normal(mean, sd)))

                    radius = float(np.clip(rng.normal(*config["cherry_radius"]), 0.0062, 0.0088))
                    number += 1
                    cherry = Cherry(f"{name}_c{number:03d}", tree, ripeness, position, strength, radius)
                    orchard.cherries.append(cherry)
                    orchard.bodies.append(_cherry_body(cherry))
                    accepted.append(position)

                    el(equality, "weld", name=f"stem_{cherry.name}",
                       body1=name, body2=cherry.name, solref="0.01 1")

    orchard.equalities.extend(equality)
    return orchard


class Stems:
    """Break a stem once its pull exceeds its strength for three physics steps in a row (solver spikes last one)."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, orchard: Orchard):
        self.data = data
        self.detached: dict[str, float] = {}

        self._names = tuple(cherry.name for cherry in orchard.cherries)
        self._eq_ids = np.array([
            model.equality(f"stem_{name}").id for name in self._names
        ], dtype=np.intp)
        self._by_name = dict(zip(self._names, self._eq_ids))
        self._by_eq = np.full(model.neq, -1, dtype=np.intp)
        self._by_eq[self._eq_ids] = np.arange(len(self._names))

        self._strength_sq = np.square([cherry.strength for cherry in orchard.cherries])
        self._over = np.zeros(len(self._names), dtype=bool)
        self._runs = np.zeros(len(self._names), dtype=np.int32)
        self._xyz = np.arange(3, dtype=np.intp)

    def attached(self, name: str) -> bool:
        return bool(self.data.eq_active[self._by_name[name]])

    def after_step(self) -> None:
        data = self.data
        self._over.fill(False)

        rows = np.flatnonzero(data.efc_type[:data.nefc] == EQUALITY)
        if rows.size:
            ids = data.efc_id[rows]
            first = np.empty(ids.size, dtype=bool)
            first[0] = True
            first[1:] = ids[1:] != ids[:-1]

            rows = rows[first]
            ids = ids[first]
            indices = self._by_eq[ids]

            active = (indices >= 0) & (data.eq_active[ids] != 0)
            rows = rows[active]
            indices = indices[active]

            forces = data.efc_force[rows[:, None] + self._xyz]
            load_sq = np.einsum("ij,ij->i", forces, forces)
            self._over[indices] = load_sq > self._strength_sq[indices]

        self._runs += 1
        self._runs[~self._over] = 0

        broken = np.flatnonzero(self._runs == 3)
        if broken.size:
            data.eq_active[self._eq_ids[broken]] = 0
            now = float(data.time)
            for index in broken:
                self.detached[self._names[index]] = now


class HarvestReferee:
    """Measure physical outcomes independently of the robot's perception."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, orchard: Orchard, stems: Stems):
        self.model = model
        self.data = data
        self.orchard = orchard
        self.stems = stems

        self._bodies = np.array([
            model.body(cherry.name).id for cherry in orchard.cherries
        ], dtype=np.intp)
        self._by_geom = np.full(model.ngeom, -1, dtype=np.intp)
        for i, cherry in enumerate(orchard.cherries):
            self._by_geom[model.geom(f"{cherry.name}_geom").id] = i

        self._left = model.geom("finger_left_pad").id
        self._right = model.geom("finger_right_pad").id
        self._tray = model.site("tray_volume").id

        self._mass = np.array([cherry.mass for cherry in orchard.cherries])
        self._peak = np.zeros(len(orchard.cherries))
        self._force = np.zeros(6)
        self._ripeness = np.array([cherry.ripeness for cherry in orchard.cherries], dtype=str)

    def after_step(self) -> None:
        geoms = self.data.contact.geom[:self.data.ncon]
        finger = (geoms == self._left) | (geoms == self._right)

        for contact in np.flatnonzero(finger.any(axis=1)):
            other = int(geoms[contact, 1 if finger[contact, 0] else 0])
            if other < 0:
                continue

            index = self._by_geom[other]
            if index < 0:
                continue

            mujoco.mj_contactForce(self.model, self.data, int(contact), self._force)
            self._peak[index] = max(self._peak[index], self._force[0])

    def _inside_tray(self) -> np.ndarray:
        centre = self.data.site_xpos[self._tray]
        rotation = self.data.site_xmat[self._tray].reshape(3, 3)
        half = self.model.site_size[self._tray]
        local = (self.data.xpos[self._bodies] - centre) @ rotation
        return np.all(np.abs(local) <= half, axis=1)

    def summary(self, trees: Iterable[str] | None = None) -> dict:
        """Count detached cherries only when their centres lie inside the tray."""
        if trees is None:
            selected = np.ones(len(self.orchard.cherries), dtype=bool)
        else:
            wanted = {trees} if isinstance(trees, str) else set(trees)
            selected = np.array([
                cherry.tree in wanted for cherry in self.orchard.cherries
            ], dtype=bool)

        detached = selected & np.array([
            not self.stems.attached(cherry.name) for cherry in self.orchard.cherries
        ], dtype=bool)
        collected = detached & self._inside_tray()
        damaged = collected & (self._peak > self.orchard.config["bruise_force"])

        result = {}
        for ripeness in RIPENESS:
            mask = self._ripeness == ripeness
            result[ripeness] = {
                "total": int(np.count_nonzero(selected & mask)),
                "collected": int(np.count_nonzero(collected & mask)),
                "detached": int(np.count_nonzero(detached & mask)),
            }

        n_collected = int(np.count_nonzero(collected))
        n_detached = int(np.count_nonzero(detached))
        n_damaged = int(np.count_nonzero(damaged))
        ripe = result["ripe"]
        unripe = result["turning"]["collected"] + result["green"]["collected"]

        result.update(
            ripe_fraction=ripe["collected"] / ripe["total"] if ripe["total"] else 0.0,
            unripe_fraction=unripe / n_collected if n_collected else 0.0,
            collected_fraction=n_collected / n_detached if n_detached else 0.0,
            damaged_fraction=n_damaged / n_collected if n_collected else 0.0,
            dropped=n_detached - n_collected,
            grams=1000.0 * float(self._mass[collected].sum()),
        )
        return result
