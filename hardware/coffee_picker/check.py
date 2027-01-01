"""Check solid integrity, assembly clearance, motion envelopes and fastening geometry."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import cadquery as cq
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder
from OCP.TopLoc import TopLoc_Location
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from .assembly import build
from .common import GROUPS, Part

VOLUME_LIMIT = 1.0
CLEARANCE = 5.0
CONTACT_GAP = 0.2
AXIS_TOLERANCE = 0.25
ANGLE_TOLERANCE = 1e-4
HOLE_MIN = 2.5
HOLE_MAX = 12.0
EDGE_FACTOR = 1.0
EPS = 1e-6

TRAVEL = {
    "lift": (400.0, 1010.0, 1620.0),
    "side": (-360.0, 0.0, 360.0),
    "reach": (0.0, 275.0, 550.0),
    "roll": (-100.0, -50.0, 0.0, 50.0, 100.0),
}


@dataclass(frozen=True)
class Hole:
    """Retain the cylindrical axis and openings needed to verify mating holes."""

    axis: tuple[float, float, float]
    point: tuple[float, float, float]
    radius: float
    openings: tuple[tuple[float, float, float], ...]


@dataclass
class Prepared:
    """Cache topology and bounds because every motion pose reuses the same pieces."""

    part: Part
    shape: object
    bounds: tuple[float, float, float, float, float, float]
    holes: tuple[Hole, ...]


def _point(point: object) -> tuple[float, float, float]:
    return (float(point.X()), float(point.Y()), float(point.Z()))


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _sub(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return tuple(x - y for x, y in zip(a, b))


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(_dot(a, a))


def _bounds(shape: object) -> tuple[float, float, float, float, float, float]:
    box = cq.Shape.cast(shape).BoundingBox()
    return (box.xmin, box.xmax, box.ymin, box.ymax, box.zmin, box.zmax)


def _box_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum(
        max(a[2 * i] - b[2 * i + 1], b[2 * i] - a[2 * i + 1], 0.0) ** 2
        for i in range(3)
    ))


def _box_overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(
        min(a[2 * i + 1], b[2 * i + 1]) > max(a[2 * i], b[2 * i])
        for i in range(3)
    )


def _allowed(a: Part, b: Part) -> bool:
    return (
        any(b.id.startswith(prefix) for prefix in a.touches)
        or any(a.id.startswith(prefix) for prefix in b.touches)
    )


def _volume(shape: object) -> float:
    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, properties)
    return float(properties.Mass())


def _intersection_volume(a: object, b: object) -> float:
    operation = BRepAlgoAPI_Common(a, b)
    operation.Build()
    if not operation.IsDone():
        raise RuntimeError("boolean intersection failed")
    result = operation.Shape()
    if result.IsNull():
        return 0.0
    return _volume(result)


def _distance(a: object, b: object) -> float:
    operation = BRepExtrema_DistShapeShape(a, b)
    operation.Perform()
    if not operation.IsDone():
        raise RuntimeError("exact distance calculation failed")
    return float(operation.Value())


def _translate(x: float, y: float, z: float) -> gp_Trsf:
    transform = gp_Trsf()
    transform.SetTranslation(gp_Vec(x, y, z))
    return transform


def _rotation(degrees: float) -> gp_Trsf:
    transform = gp_Trsf()
    transform.SetRotation(
        gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)),
        math.radians(degrees),
    )
    return transform


def _pose_transform(group: str, pose: tuple[float, float, float, float]) -> gp_Trsf:
    lift, side, reach, roll = pose
    transform = gp_Trsf()
    if group == "base":
        return transform
    if group == "lift":
        return _translate(0, 0, lift)
    if group == "side":
        return _translate(0, side, lift)
    if group == "reach":
        return _translate(reach, side, lift)
    transform = _translate(reach, side, lift)
    transform.Multiply(_rotation(roll))
    return transform


def _transform_shape(shape: object, transform: gp_Trsf) -> object:
    return shape.Moved(TopLoc_Location(transform))


def _transform_bounds(
    bounds: Sequence[float], transform: gp_Trsf
) -> tuple[float, float, float, float, float, float]:
    corners = itertools.product(
        bounds[0:2], bounds[2:4], bounds[4:6]
    )
    points = [
        _point(gp_Pnt(*corner).Transformed(transform))
        for corner in corners
    ]
    return tuple(
        value
        for i in range(3)
        for value in (min(p[i] for p in points), max(p[i] for p in points))
    )


def _axis_key(direction: Sequence[float]) -> tuple[float, float, float] | None:
    index = max(range(3), key=lambda i: abs(direction[i]))
    if abs(abs(direction[index]) - 1.0) > ANGLE_TOLERANCE:
        return None
    if any(abs(direction[i]) > ANGLE_TOLERANCE for i in range(3) if i != index):
        return None
    return tuple(1.0 if i == index else 0.0 for i in range(3))


def _axis_offset(a: Hole, b: Hole) -> float:
    if abs(abs(_dot(a.axis, b.axis)) - 1.0) > ANGLE_TOLERANCE:
        return math.inf
    difference = _sub(a.point, b.point)
    projection = _dot(difference, a.axis)
    return _norm(tuple(
        difference[i] - projection * a.axis[i] for i in range(3)
    ))


def _hole_openings(
    shape: object, point: Sequence[float], axis: Sequence[float], radius: float
) -> tuple[tuple[float, float, float], ...]:
    openings: list[tuple[float, float, float]] = []
    for edge in cq.Shape.cast(shape).Edges():
        curve = BRepAdaptor_Curve(edge.wrapped)
        if curve.GetType() == GeomAbs_Circle:
            circle = curve.Circle()
            direction = _point(circle.Axis().Direction())
            centre = _point(circle.Location())
            difference = _sub(centre, point)
            offset = _norm(tuple(
                difference[i] - _dot(difference, axis) * axis[i]
                for i in range(3)
            ))
            if (
                abs(circle.Radius() - radius) <= 0.05
                and abs(abs(_dot(direction, axis)) - 1.0) <= ANGLE_TOLERANCE
                and offset <= AXIS_TOLERANCE
                and not any(_norm(_sub(centre, old)) < 0.05 for old in openings)
            ):
                openings.append(centre)
    return tuple(openings)


def _holes(shape: object) -> tuple[Hole, ...]:
    found: list[Hole] = []
    for face in cq.Shape.cast(shape).Faces():
        surface = BRepAdaptor_Surface(face.wrapped)
        if surface.GetType() == GeomAbs_Cylinder:
            cylinder = surface.Cylinder()
            radius = float(cylinder.Radius())
            axis = _axis_key(_point(cylinder.Axis().Direction()))
            if axis is not None and HOLE_MIN / 2 <= radius <= HOLE_MAX / 2:
                point = _point(cylinder.Location())
                if not any(
                    abs(h.radius - radius) < 0.05
                    and _axis_offset(h, Hole(axis, point, radius, ())) < AXIS_TOLERANCE
                    for h in found
                ):
                    openings = _hole_openings(shape, point, axis, radius)
                    if openings:
                        found.append(Hole(axis, point, radius, openings))
    return tuple(found)


def _prepare(parts: list[Part], problems: list[str]) -> list[Prepared]:
    prepared: list[Prepared] = []
    seen: set[str] = set()
    for part in parts:
        if part.id in seen:
            problems.append(f"{part.id}: duplicate part id")
        seen.add(part.id)
        try:
            shape = part.solid.val()
            if shape is None or shape.wrapped.IsNull():
                raise ValueError("null shape")
            if not shape.isValid():
                problems.append(f"{part.id}: invalid solid")
            solids = part.solid.solids().vals()
            if len(solids) != 1:
                problems.append(f"{part.id}: expected one solid body, found {len(solids)}")
                continue
            shape = solids[0].wrapped
            volume = _volume(shape)
            if volume <= 0:
                problems.append(f"{part.id}: nonpositive volume ({volume:.3f} mm3)")
                continue
            prepared.append(Prepared(part, shape, _bounds(shape), _holes(shape)))
        except Exception as exc:
            problems.append(f"{part.id}: geometry inspection failed: {exc}")
    return prepared


def _static_checks(prepared: list[Prepared], problems: list[str]) -> None:
    for a, b in itertools.combinations(prepared, 2):
        if a.part.group != b.part.group or not _box_overlap(a.bounds, b.bounds):
            continue
        try:
            volume = _intersection_volume(a.shape, b.shape)
            if volume > VOLUME_LIMIT and not _allowed(a.part, b.part):
                suffix = " (same weldment)" if a.part.weldment and a.part.weldment == b.part.weldment else ""
                problems.append(
                    f"static {a.part.id}/{b.part.id}: overlap {volume:.3f} mm3{suffix}"
                )
        except Exception as exc:
            problems.append(f"static {a.part.id}/{b.part.id}: {exc}")


def _pose_label(pose: tuple[float, float, float, float]) -> str:
    lift, side, reach, roll = pose
    return f"L={lift:g}, side={side:g}, reach={reach:g}, roll={roll:g}deg"


def _relative_key(
    a: str, b: str, pose: tuple[float, float, float, float]
) -> tuple[float, ...]:
    indices = {group: i for i, group in enumerate(GROUPS)}
    first, second = indices[a], indices[b]
    lift, side, reach, roll = pose
    values = (lift, side, reach, roll)
    return tuple(
        values[i]
        for i in range(first, second)
        if i < 4
    )


def _sweep_checks(prepared: list[Prepared], problems: list[str]) -> None:
    pairs = [
        (a, b)
        for a, b in itertools.combinations(prepared, 2)
        if a.part.group != b.part.group and not _allowed(a.part, b.part)
    ]
    cache: dict[tuple[int, int, tuple[float, ...]], tuple[str, float] | None] = {}
    poses = itertools.product(
        TRAVEL["lift"], TRAVEL["side"], TRAVEL["reach"], TRAVEL["roll"]
    )

    for pose in poses:
        transforms = {group: _pose_transform(group, pose) for group in GROUPS}
        boxes = {
            id(item): _transform_bounds(item.bounds, transforms[item.part.group])
            for item in prepared
        }
        shapes: dict[int, object] = {}

        for a, b in pairs:
            if _box_distance(boxes[id(a)], boxes[id(b)]) >= CLEARANCE:
                continue

            key = (id(a), id(b), _relative_key(a.part.group, b.part.group, pose))
            if key not in cache:
                try:
                    if id(a) not in shapes:
                        shapes[id(a)] = _transform_shape(a.shape, transforms[a.part.group])
                    if id(b) not in shapes:
                        shapes[id(b)] = _transform_shape(b.shape, transforms[b.part.group])

                    first, second = shapes[id(a)], shapes[id(b)]
                    overlap = 0.0
                    if _box_overlap(boxes[id(a)], boxes[id(b)]):
                        overlap = _intersection_volume(first, second)
                    if overlap > VOLUME_LIMIT:
                        cache[key] = ("overlap", overlap)
                    else:
                        distance = _distance(first, second)
                        cache[key] = ("clearance", distance) if distance < CLEARANCE else None
                except Exception as exc:
                    cache[key] = ("error", str(exc))

            result = cache[key]
            if result is None:
                continue
            kind, value = result
            prefix = f"sweep [{_pose_label(pose)}] {a.part.id}/{b.part.id}"
            if kind == "overlap":
                problems.append(f"{prefix}: overlap {value:.3f} mm3")
            elif kind == "clearance":
                problems.append(f"{prefix}: clearance {value:.3f} mm < {CLEARANCE:g} mm")
            else:
                problems.append(f"{prefix}: exact test failed: {value}")


def _slot_centre(hole: Hole, profile: Prepared) -> bool:
    """Recognize a profile slot centre only when its actual geometry supports it."""
    axis = hole.axis
    for opening in hole.openings:
        probe = cq.Solid.makeCylinder(
            0.05, 0.4,
            cq.Vector(*(opening[i] - axis[i] * 0.2 for i in range(3))),
            cq.Vector(*axis),
        )
        try:
            if _distance(probe.wrapped, profile.shape) < CONTACT_GAP:
                return True
        except Exception:
            continue
    return False


def _hole_mates(a: Hole, b: Hole) -> bool:
    return _axis_offset(a, b) <= AXIS_TOLERANCE


def _opening_contacts(
    opening: Sequence[float], axis: Sequence[float], shape: object
) -> bool:
    for sign in (-1.0, 1.0):
        start = tuple(opening[i] + sign * axis[i] * 0.01 for i in range(3))
        probe = cq.Solid.makeCylinder(
            0.05, 0.2, cq.Vector(*start),
            cq.Vector(*(sign * component for component in axis)),
        )
        if _distance(probe.wrapped, shape) < CONTACT_GAP:
            return True
    return False


def _hole_checks(prepared: list[Prepared], problems: list[str]) -> None:
    for a, b in itertools.combinations(prepared, 2):
        if a.part.group != b.part.group:
            continue
        if _box_distance(a.bounds, b.bounds) >= CONTACT_GAP:
            continue

        try:
            if _distance(a.shape, b.shape) >= CONTACT_GAP:
                continue
            for source, target in ((a, b), (b, a)):
                for hole in source.holes:
                    if not any(
                        _opening_contacts(opening, hole.axis, target.shape)
                        for opening in hole.openings
                    ):
                        continue
                    if any(_hole_mates(hole, other) for other in target.holes):
                        continue
                    if target.part.process == "profile" and _slot_centre(hole, target):
                        continue
                    diameter = 2 * hole.radius
                    problems.append(
                        f"holes {source.part.id}/{target.part.id}: "
                        f"diameter {diameter:.2f} mm hole at "
                        f"{tuple(round(x, 2) for x in hole.point)} ends against mating part"
                    )
        except Exception as exc:
            problems.append(f"holes {a.part.id}/{b.part.id}: inspection failed: {exc}")


def _edge_checks(prepared: list[Prepared], problems: list[str]) -> None:
    """Measure plate edge margins in the plane normal to each through-hole."""
    for item in prepared:
        if item.part.process not in ("laser", "sheet"):
            continue

        bounds = item.bounds
        dimensions = [bounds[2 * i + 1] - bounds[2 * i] for i in range(3)]
        thickness_axis = min(range(3), key=lambda i: dimensions[i])

        for hole in item.holes:
            axis_index = max(range(3), key=lambda i: abs(hole.axis[i]))
            if axis_index != thickness_axis:
                continue

            diameter = 2 * hole.radius
            transverse = [i for i in range(3) if i != axis_index]
            margin = min(
                min(
                    hole.point[i] - bounds[2 * i],
                    bounds[2 * i + 1] - hole.point[i],
                ) - hole.radius
                for i in transverse
            )
            required = EDGE_FACTOR * diameter
            if margin + EPS < required:
                problems.append(
                    f"edge {item.part.id}: diameter {diameter:.2f} mm hole at "
                    f"{tuple(round(x, 2) for x in hole.point)} has "
                    f"{margin:.2f} mm margin < {required:.2f} mm"
                )


def run(parts: list[Part]) -> list[str]:
    """Return every detected assembly defect so fabrication can be blocked."""
    problems: list[str] = []
    prepared = _prepare(parts, problems)
    _static_checks(prepared, problems)
    _sweep_checks(prepared, problems)
    _hole_checks(prepared, problems)
    _edge_checks(prepared, problems)
    return problems


def main() -> None:
    """Check the whole robot and fail the command when defects remain."""
    parts = build()
    problems = run(parts)
    print("\n".join(problems))
    print(f"{len(parts)} parts, {len(problems)} problem(s)")
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
