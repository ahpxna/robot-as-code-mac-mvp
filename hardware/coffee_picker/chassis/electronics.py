"""Electronics bay and frame-end safety controls, in BODY coordinates (mm)."""

from __future__ import annotations

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube


BAY_X = (-290.0, -135.0)
BAY_Y = (-120.0, 120.0)
BAY_Z = (-185.0, -40.0)

WALL = 1.5
MATERIAL = "aluminium"

CASE_X = (-288.0, -137.0)
CASE_Y = (-118.0, 118.0)
CASE_Z = (-183.0, -43.0)

LID_THICKNESS = 2.0
GASKET_THICKNESS = 2.0

FRAME_END_X = 290.0
SAFETY_Z_MAX = 230.0

# The specification defines the electronics-bay envelope but does not
# allocate an additional volume for the frame-end safety equipment.
# Safety equipment is therefore modelled separately and checked against
# the tunnel, battery, pivot-tower and steering keep-out envelopes.

STEERING_KEEP_OUT_RADIUS = 225.0
STEERING_AXIS_X_RANGE = (370.0, 440.0)

# Simplified purchased equipment envelopes and indicative catalogue masses.
# Dimensions are packaging allowances, not manufacturer-certified drawings.
EQUIPMENT = (
    ("jetson", "Jetson Orin NX carrier", (-272, -192, -100, -35, -167, -145), 0.22),
    ("stm32", "STM32 controller", (-268, -205, 20, 75, -167, -151), 0.08),
    ("drive_fl", "Front-left drive controller", (-187, -149, -102, -52, -169, -137), 0.30),
    ("drive_fr", "Front-right drive controller", (-187, -149, -45, 5, -169, -137), 0.30),
    ("drive_rl", "Rear-left drive controller", (-187, -149, 12, 62, -169, -137), 0.30),
    ("drive_rr", "Rear-right drive controller", (-187, -149, 69, 107, -169, -137), 0.30),
    ("actuator_fl", "Front-left actuator driver", (-275, -232, -105, -65, -127, -103), 0.14),
    ("actuator_fr", "Front-right actuator driver", (-275, -232, -58, -18, -127, -103), 0.14),
    ("actuator_rl", "Rear-left actuator driver", (-275, -232, 15, 55, -127, -103), 0.14),
    ("actuator_rr", "Rear-right actuator driver", (-275, -232, 62, 102, -127, -103), 0.14),
    ("dcdc_48_12", "48-to-12 V converter", (-224, -182, -100, -48, -125, -98), 0.28),
    ("dcdc_12_5", "12-to-5 V converter", (-224, -182, 15, 65, -125, -102), 0.15),
    ("contactor", "Main contactor", (-171, -148, -104, -64, -122, -87), 0.32),
    ("fuses", "Fuse distribution block", (-171, -148, 20, 104, -121, -99), 0.24),
)

GLAND_DIAMETER = 12.0
GLAND_X = (-255.0, -225.0, -195.0, -165.0)

EPS = 1e-5


def _part(
    suffix: str,
    name: str,
    solid: cq.Workplane,
    process: str,
    *,
    material: str = MATERIAL,
    thickness: float | None = None,
    mass: float | None = None,
    note: str = "",
    touches: tuple[str, ...] = (),
) -> Part:
    return Part(
        id=f"electronics_{suffix}",
        name=name,
        group="body",
        solid=solid,
        process=process,
        material=material,
        thickness=thickness,
        mass=mass,
        note=note,
        touches=touches,
    )


def _shell() -> cq.Workplane:
    """Open-top folded sheet enclosure with a continuous bottom."""
    x0, x1 = CASE_X
    y0, y1 = CASE_Y
    z0, z1 = CASE_Z

    outer = box(x0, x1, y0, y1, z0, z1)

    cavity = box(
        x0 + WALL,
        x1 - WALL,
        y0 + WALL,
        y1 - WALL,
        z0 + WALL,
        z1 + 1.0,
    )

    shell = outer.cut(cavity)

    # Four bottom cable entries, placed in the service margin.
    shell = drill(
        shell,
        "z",
        [(x, 0.0, z0) for x in GLAND_X],
        GLAND_DIAMETER,
        depth=8.0,
    )

    return shell


def _lid() -> cq.Workplane:
    x0, x1 = CASE_X
    y0, y1 = CASE_Y
    z1 = CASE_Z[1]

    return box(
        x0,
        x1,
        y0,
        y1,
        z1 + GASKET_THICKNESS,
        z1 + GASKET_THICKNESS + LID_THICKNESS,
    )


def _gasket() -> cq.Workplane:
    """Continuous rectangular elastomer sealing ring."""
    x0, x1 = CASE_X
    y0, y1 = CASE_Y
    z1 = CASE_Z[1]

    outer = box(
        x0 + 0.5,
        x1 - 0.5,
        y0 + 0.5,
        y1 - 0.5,
        z1,
        z1 + GASKET_THICKNESS,
    )

    inner = box(
        x0 + 5.0,
        x1 - 5.0,
        y0 + 5.0,
        y1 - 5.0,
        z1 - 1.0,
        z1 + GASKET_THICKNESS + 1.0,
    )

    return outer.cut(inner)


def _gland(x: float) -> cq.Workplane:
    """Simplified sealed cable gland occupying the bottom-wall opening."""
    return cylinder(
        "z",
        (x, 0.0, CASE_Z[0]),
        11.0,
        12.0,
    )


def _safety_bracket(x: float) -> cq.Workplane:
    """Short frame-end bracket carrying an emergency-stop button."""
    if x < 0:
        return box(-296.0, -284.0, -12.0, 12.0, 165.0, 190.0)
    return box(284.0, 296.0, -12.0, 12.0, 165.0, 190.0)


def _emergency_stop(x: float) -> cq.Workplane:
    """Purchased mushroom-head emergency-stop envelope."""
    return cylinder("z", (x, 0.0, 202.0), 30.0, 24.0)


def _beacon_bracket() -> cq.Workplane:
    return box(276.0, 290.0, 35.0, 55.0, 165.0, 191.0)


def _beacon() -> cq.Workplane:
    return cylinder("z", (283.0, 45.0, 210.0), 22.0, 38.0)


def parts() -> list[Part]:
    result: list[Part] = [
        _part(
            "enclosure",
            "IP65 electronics enclosure, folded 1.5 mm aluminium",
            _shell(),
            "sheet",
            thickness=WALL,
            note=(
                "Continuous welded or sealed corner seams; "
                "bottom cable entries require IP65-rated glands."
            ),
        ),
        _part(
            "lid",
            "Removable sealed enclosure lid",
            _lid(),
            "sheet",
            thickness=LID_THICKNESS,
            note="Captive fasteners and controlled gasket compression required.",
        ),
        _part(
            "lid_gasket",
            "Continuous lid perimeter seal",
            _gasket(),
            "bought",
            material="tpu",
            mass=0.025,
            note="Closed-cell elastomer; final seal specification to be verified.",
        ),
    ]

    for name, description, bounds, mass in EQUIPMENT:
        result.append(
            _part(
                name,
                description,
                box(*bounds),
                "bought",
                mass=mass,
                note=(
                    "Simplified equipment packaging envelope; "
                    "mounting, connector clearance and thermal design "
                    "require supplier drawings."
                ),
            )
        )

    for index, x in enumerate(GLAND_X, start=1):
        result.append(
            _part(
                f"gland_{index}",
                f"IP65 cable gland {index}",
                _gland(x),
                "bought",
                mass=0.018,
                note="Sealed cable exit through enclosure bottom.",
            )
        )

    for suffix, x in (("rear", -290.0), ("front", 290.0)):
        result.append(
            _part(
                f"estop_bracket_{suffix}",
                f"{suffix.title()} emergency-stop bracket",
                _safety_bracket(x),
                "laser",
                thickness=3.0,
                note="Simplified bracket envelope; frame attachment to be detailed.",
            )
        )
        result.append(
            _part(
                f"estop_{suffix}",
                f"{suffix.title()} emergency-stop button",
                _emergency_stop(x),
                "bought",
                mass=0.11,
                note=(
                    "Normally-closed dual-channel safety contact assembly; "
                    "electrical safety circuit is outside CAD scope."
                ),
            )
        )

    result.extend(
        [
            _part(
                "beacon_bracket",
                "Beacon support bracket",
                _beacon_bracket(),
                "laser",
                thickness=3.0,
                note="Short frame-end bracket.",
            ),
            _part(
                "beacon",
                "Safety status beacon",
                _beacon(),
                "bought",
                mass=0.09,
                note="Low-profile beacon; top remains below BODY z=230.",
            ),
        ]
    )

    return result


def _bounds(part: Part) -> tuple[float, float, float, float, float, float]:
    bb = part.solid.val().BoundingBox()
    return (
        bb.xmin,
        bb.xmax,
        bb.ymin,
        bb.ymax,
        bb.zmin,
        bb.zmax,
    )


def _inside(
    bounds: tuple[float, float, float, float, float, float],
    limits: tuple[float, float, float, float, float, float],
) -> bool:
    return all(
        (
            bounds[0] >= limits[0] - EPS,
            bounds[1] <= limits[1] + EPS,
            bounds[2] >= limits[2] - EPS,
            bounds[3] <= limits[3] + EPS,
            bounds[4] >= limits[4] - EPS,
            bounds[5] <= limits[5] + EPS,
        )
    )


def _overlap(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
) -> bool:
    return (
        min(a[1], b[1]) - max(a[0], b[0]) > EPS
        and min(a[3], b[3]) - max(a[2], b[2]) > EPS
        and min(a[5], b[5]) - max(a[4], b[4]) > EPS
    )


def _self_check(items: list[Part]) -> None:
    bay_limits = (
        BAY_X[0], BAY_X[1],
        BAY_Y[0], BAY_Y[1],
        BAY_Z[0], BAY_Z[1],
    )

    battery_left = (-150.0, 150.0, 155.0, 280.0, -194.0, -25.0)
    battery_right = (-150.0, 150.0, -280.0, -155.0, -194.0, -25.0)

    pivot_left = (-75.0, 75.0, 150.0, 395.0, -30.0, 150.0)
    pivot_right = (-75.0, 75.0, -395.0, -150.0, -30.0, 150.0)

    # The electronics enclosure is intentionally inside the tunnel
    # frame's overall envelope. Its mounting space must be reserved
    # by the tunnel-frame design; an overall envelope alone cannot
    # establish clearance from individual frame tubes or spring lanes.
    neighbours = {
        "left battery pod": battery_left,
        "right battery pod": battery_right,
        "left pivot tower": pivot_left,
        "right pivot tower": pivot_right,
    }

    safety_ids = {
        "electronics_estop_bracket_rear",
        "electronics_estop_bracket_front",
        "electronics_estop_rear",
        "electronics_estop_front",
        "electronics_beacon_bracket",
        "electronics_beacon",
    }

    ids: set[str] = set()

    for part in items:
        assert part.id.startswith("electronics_"), part.id
        assert part.id not in ids, f"Duplicate part ID: {part.id}"
        ids.add(part.id)

        solids = part.solid.solids().vals()
        assert len(solids) == 1, (
            f"{part.id}: expected one solid, found {len(solids)}"
        )

        solid = solids[0]
        assert solid.isValid(), f"{part.id}: invalid solid"
        assert solid.Volume() > 0.0, f"{part.id}: zero volume"
        assert part.kg > 0.0, f"{part.id}: invalid mass"

        bounds = _bounds(part)

        if part.id in safety_ids:
            assert bounds[5] <= SAFETY_Z_MAX + EPS, (
                f"{part.id}: exceeds safety equipment height limit"
            )
            assert bounds[4] >= 165.0 - EPS, (
                f"{part.id}: safety equipment extends below frame top"
            )
            assert (
                bounds[1] <= -276.0 + EPS
                or bounds[0] >= 276.0 - EPS
            ), f"{part.id}: not at a frame end"
        else:
            assert _inside(bounds, bay_limits), (
                f"{part.id}: outside electronics bay {bounds}"
            )

        for neighbour, envelope in neighbours.items():
            assert not _overlap(bounds, envelope), (
                f"{part.id}: intersects {neighbour} envelope"
            )

        # The nearest steering axis lies at x >= 370.
        # Every electronics component is farther than the specified
        # keep-out radius from every such axis in the horizontal plane.
        nearest_axis_x = STEERING_AXIS_X_RANGE[0]
        if bounds[1] < nearest_axis_x:
            assert nearest_axis_x - bounds[1] >= (
                STEERING_KEEP_OUT_RADIUS - EPS
            ), f"{part.id}: steering keep-out violation"

        print(
            f"{part.id:38s} "
            f"{part.kg:7.3f} kg  "
            f"x=[{bounds[0]:7.1f},{bounds[1]:7.1f}] "
            f"y=[{bounds[2]:7.1f},{bounds[3]:7.1f}] "
            f"z=[{bounds[4]:7.1f},{bounds[5]:7.1f}]"
        )

    # Purchased component envelopes must not intersect one another.
    purchased = [
        p for p in items
        if p.process == "bought"
        and p.id not in safety_ids
        and not p.id.startswith("electronics_gland_")
        and p.id != "electronics_lid_gasket"
    ]

    for i, first in enumerate(purchased):
        for second in purchased[i + 1:]:
            assert not _overlap(_bounds(first), _bounds(second)), (
                f"Equipment collision: {first.id} / {second.id}"
            )

    # Confirm the main enclosure and its lid stay inside the allocated bay.
    for identifier in ("electronics_enclosure", "electronics_lid"):
        part = next(p for p in items if p.id == identifier)
        assert _inside(_bounds(part), bay_limits), identifier

    print(f"\nParts: {len(items)}")
    print(f"Total indicative mass: {sum(p.kg for p in items):.3f} kg")
    print(
        "Envelope checks passed. Detailed tunnel-member, spring-lane, "
        "mounting and IP65 validation require the mating assemblies."
    )


if __name__ == "__main__":
    _self_check(parts())
