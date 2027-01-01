"""Shared vocabulary of the coffee picker CAD: the part record, stock shapes and purchased envelopes (millimetres)."""

from dataclasses import dataclass, field

import cadquery as cq

GROUPS = ("body", "lower_arm", "upper_arm", "housing", "steer", "wheel", "slider", "shock")
DENSITY = {"steel": 7.85e-6, "aluminium": 2.70e-6, "hdpe": 0.96e-6, "petg": 1.27e-6, "tpu": 1.21e-6}
PROFILE_KG_PER_MM = {40.0: 1.6e-3, 80.0: 3.0e-3}
PROCESSES = ("tube", "laser", "sheet", "profile", "machined", "print", "bought")


@dataclass(frozen=True)
class Part:
    """One physical piece, drawn in place; `group` says which axis carries it."""
    id: str
    name: str
    group: str
    solid: cq.Workplane
    process: str
    material: str = "steel"
    thickness: float | None = None
    length: float | None = None
    mass: float | None = None
    weldment: str | None = None
    note: str = ""
    touches: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if self.group not in GROUPS or self.process not in PROCESSES:
            raise ValueError(f"{self.id}: unknown group or process")
        if self.process in ("bought", "profile") and self.mass is None:
            raise ValueError(f"{self.id}: a {self.process} part needs its catalogue mass")

    @property
    def kg(self) -> float:
        """Catalogue mass when there is one; the drawn T-slot is simplified, so profiles must bring theirs."""
        return self.mass if self.mass is not None else self.solid.val().Volume() * DENSITY[self.material]


def box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> cq.Workplane:
    """Box from its limits, so that code reads like the spec."""
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def cylinder(axis: str, centre: tuple[float, float, float], diameter: float, length: float) -> cq.Workplane:
    """Cylinder centred on `centre`, along "x", "y" or "z"."""
    direction = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
    start = [c - d * length / 2 for c, d in zip(centre, direction)]
    return cq.Workplane(obj=cq.Solid.makeCylinder(diameter / 2, length, cq.Vector(*start), cq.Vector(*direction)))


def drill(solid: cq.Workplane, axis: str, points: list[tuple[float, float, float]], diameter: float,
          depth: float = 200.0) -> cq.Workplane:
    """Cut one straight hole per point, `depth` long and centred on the point."""
    for point in points:
        solid = solid.cut(cylinder(axis, point, diameter, depth))
    return solid


def square_tube(axis: str, start: tuple[float, float, float], length: float, size: float = 30.0,
                wall: float = 2.0) -> cq.Workplane:
    """Square tube whose centre line starts at `start` and runs `length` along +axis."""
    plane = {"x": "YZ", "y": "XZ", "z": "XY"}[axis]
    distance = -length if axis == "y" else length
    return (cq.Workplane(plane).rect(size, size).rect(size - 2 * wall, size - 2 * wall).extrude(distance)
            .translate(start))


def slot_profile(axis: str, start: tuple[float, float, float], length: float, width: float = 40.0,
                 height: float = 40.0) -> cq.Workplane:
    """T-slot profile of 40 mm modules (outer shape, 8 mm slots, 6.8 mm end cores). width: y for x/z runs, x for y runs."""
    plane, distance = {"x": ("YZ", length), "y": ("XZ", -length), "z": ("XY", length)}[axis]
    solid = cq.Workplane(plane).rect(width, height).extrude(distance)
    columns = [(i - (width / 40 - 1) / 2) * 40 for i in range(round(width / 40))]
    rows = [(i - (height / 40 - 1) / 2) * 40 for i in range(round(height / 40))]
    slots = [(u, side * height / 2, 8.2, 25.0) for u in columns for side in (-1, 1)]
    slots += [(side * width / 2, v, 25.0, 8.2) for v in rows for side in (-1, 1)]
    for u, v, du, dv in slots:
        solid = solid.cut(cq.Workplane(plane).center(u, v).rect(du, dv).extrude(distance))
    cores = cq.Workplane(plane).pushPoints([(u, v) for u in columns for v in rows]).circle(3.4).extrude(distance)
    return solid.cut(cores).translate(start)


def mirror_y(solid: cq.Workplane) -> cq.Workplane:
    return solid.mirror("XZ")


def both_sides(part: Part) -> list[Part]:
    """The part drawn on the left (+y) and its mirror image on the right."""
    return [Part(**{**part.__dict__, "id": f"{part.id}_{side}", "solid": solid})
            for side, solid in (("L", part.solid), ("R", mirror_y(part.solid)))]
