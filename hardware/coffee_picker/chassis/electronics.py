"""Electronics bay and safety controls in BODY coordinates (mm)."""

from __future__ import annotations

import cadquery as cq

from .common import Part, box, cylinder, drill


BAY_X = (-290.0, -135.0)
BAY_Y = (-108.0, 108.0)
BAY_Z = (-185.0, -40.0)

WALL = 1.5
MATERIAL = "aluminium"

CASE_X = (-288.0, -137.0)
CASE_Y = (-108.0, 108.0)
CASE_Z = (-183.0, -46.0)

LID_THICKNESS = 2.0
GASKET_THICKNESS = 2.0

FRAME_X_LIMIT = 300.0
SAFETY_Z_MAX = 230.0

ESTOP_X = (-270.0, 270.0)
ESTOP_Y = 0.0

STEERING_KEEP_OUT_RADIUS = 225.0
STEERING_AXIS_X = (-440.0, 440.0)
STEERING_AXIS_Y = (-340.0, 340.0)

GLAND_Y = (-80.0, -35.0, 35.0, 80.0)
GLAND_Z = -160.0

EPS = 1e-5

EQUIPMENT = (
    ("jetson", "Jetson Orin NX carrier",
     (-272, -192, -101, -36, -167, -145), 0.22),
    ("stm32", "STM32 controller",
     (-268, -205, 19, 74, -167, -151), 0.08),
    ("drive_fl", "Front-left drive controller",
     (-187, -149, -103, -53, -169, -137), 0.30),
    ("drive_fr", "Front-right drive controller",
     (-187, -149, -46, 4, -169, -137), 0.30),
    ("drive_rl", "Rear-left drive controller",
     (-187, -149, 11, 61, -169, -137), 0.30),
    ("drive_rr", "Rear-right drive controller",
     (-187, -149, 68, 106, -169, -137), 0.30),
    ("actuator_fl", "Front-left actuator driver",
     (-275, -232, -106, -66, -127, -103), 0.14),
    ("actuator_fr", "Front-right actuator driver",
     (-275, -232, -59, -19, -127, -103), 0.14),
    ("actuator_rl", "Rear-left actuator driver",
     (-275, -232, 14, 54, -127, -103), 0.14),
    ("actuator_rr", "Rear-right actuator driver",
     (-275, -232, 61, 101, -127, -103), 0.14),
    ("dcdc_48_12", "48-to-12 V converter",
     (-224, -182, -101, -49, -125, -98), 0.28),
    ("dcdc_12_5", "12-to-5 V converter",
     (-224, -182, 14, 64, -125, -102), 0.15),
    ("contactor", "Main contactor",
     (-171, -148, -105, -65, -122, -87), 0.32),
    ("fuses", "Fuse distribution block",
     (-171, -148, 19, 103, -121, -99), 0.24),
)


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
    """Open-top enclosure with continuous bottom and side cable entries."""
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

    return drill(
        shell,
        "x",
        [
            (x0 + WALL / 2, y, GLAND_Z)
            for y in GLAND_Y
        ],
        12.0,
        depth=8.0,
    )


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


def _gland(y: float) -> cq.Workplane:
    return cylinder(
        "x",
        (CASE_X[0] + 4.0, y, GLAND_Z),
        11.0,
        8.0,
    )


def _safety_bracket(x: float) -> cq.Workplane:
    """Three-millimetre plate at the payload deck longitudinal edge."""
    plate = box(
        x - 6.0,
        x + 6.0,
        ESTOP_Y - 12.0,
        ESTOP_Y + 12.0,
        165.0,
        190.0,
    )

    return drill(
        plate,
        "z",
        [(x, ESTOP_Y, 177.5)],
        6.5,
        depth=30.0,
    )


def _emergency_stop(x: float) -> cq.Workplane:
    return cylinder(
        "z",
        (x, ESTOP_Y, 202.0),
        18.0,
        24.0,
    )


def _beacon_bracket() -> cq.Workplane:
    return box(
        276.0,
        290.0,
        35.0,
        55.0,
        165.0,
        191.0,
    )


def _beacon() -> cq.Workplane:
    return cylinder(
        "z",
        (283.0, 45.0, 210.0),
        22.0,
        38.0,
    )


def parts() -> list[Part]:
    result: list[Part] = [
        _part(
            "enclosure",
            "IP65 electronics enclosure, folded 1.5 mm aluminium",
            _shell(),
            "sheet",
            thickness=WALL,
            note=(
                "Open-top folded enclosure with sealed corner seams. "
                "Side-entry cable glands require IP65-rated fittings."
            ),
        ),
        _part(
            "lid",
            "Removable sealed electronics enclosure lid",
            _lid(),
            "sheet",
            thickness=LID_THICKNESS,
            note=(
                "Lid upper face must remain below BODY z=-40. "
                "Captive fasteners and controlled gasket compression required."
            ),
        ),
        _part(
            "lid_gasket",
            "Continuous enclosure lid perimeter gasket",
            _gasket(),
            "bought",
            material="tpu",
            mass=0.025,
            note="Closed-cell elastomer sealing ring.",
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
                    "Simplified purchased equipment envelope. "
                    "Actual mounting, connector clearance and thermal "
                    "management require manufacturer drawings."
                ),
            )
        )

    for index, y in enumerate(GLAND_Y, start=1):
        result.append(
            _part(
                f"gland_{index}",
                f"IP65 cable gland {index}",
                _gland(y),
                "bought",
                mass=0.018,
                note="Sealed cable entry through rear enclosure wall.",
            )
        )

    for suffix, x in (
        ("rear", ESTOP_X[0]),
        ("front", ESTOP_X[1]),
    ):
        result.append(
            _part(
                f"estop_bracket_{suffix}",
                f"{suffix.title()} emergency-stop mounting bracket",
                _safety_bracket(x),
                "laser",
                thickness=3.0,
                note=(
                    "Payload deck edge mounting at "
                    f"BODY x={x:.0f}, y=0."
                ),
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
                    "Normally-closed dual-channel safety button. "
                    "Safety relay and electrical circuit are outside "
                    "this mechanical CAD module."
                ),
            )
        )

    result.extend(
        [
            _part(
                "beacon_bracket",
                "Safety beacon support bracket",
                _beacon_bracket(),
                "laser",
                thickness=3.0,
                note="Short elevated support at the front frame end.",
            ),
            _part(
                "beacon",
                "Safety status beacon",
                _beacon(),
                "bought",
                mass=0.09,
                note="Purchased beacon envelope below BODY z=230.",
            ),
        ]
    )

    return result


def _bounds(
    part: Part,
) -> tuple[float, float, float, float, float, float]:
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
    return (
        bounds[0] >= limits[0] - EPS
        and bounds[1] <= limits[1] + EPS
        and bounds[2] >= limits[2] - EPS
        and bounds[3] <= limits[3] + EPS
        and bounds[4] >= limits[4] - EPS
        and bounds[5] <= limits[5] + EPS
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


def _distance_to_axis(
    bounds: tuple[float, float, float, float, float, float],
    axis_x: float,
    axis_y: float,
) -> float:
    """Minimum horizontal distance from a part's XY envelope to an axis."""
    dx = max(
        bounds[0] - axis_x,
        0.0,
        axis_x - bounds[1],
    )
    dy = max(
        bounds[2] - axis_y,
        0.0,
        axis_y - bounds[3],
    )

    return (dx * dx + dy * dy) ** 0.5


def _check_steering_clearance(
    part: Part,
    bounds: tuple[float, float, float, float, float, float],
) -> None:
    """Check radial clearance to all four steering-axis locations."""
    for axis_x in STEERING_AXIS_X:
        for axis_y in STEERING_AXIS_Y:
            distance = _distance_to_axis(
                bounds,
                axis_x,
                axis_y,
            )

            assert distance >= STEERING_KEEP_OUT_RADIUS - EPS, (
                f"{part.id}: steering keep-out violation; "
                f"minimum radial clearance {distance:.2f} mm "
                f"to axis ({axis_x}, {axis_y}), "
                f"required {STEERING_KEEP_OUT_RADIUS:.2f} mm"
            )


def _self_check(items: list[Part]) -> None:
    bay_limits = (
        BAY_X[0],
        BAY_X[1],
        BAY_Y[0],
        BAY_Y[1],
        BAY_Z[0],
        BAY_Z[1],
    )

    battery_left = (
        -150.0, 150.0, 155.0, 280.0, -194.0, -35.0
    )
    battery_right = (
        -150.0, 150.0, -280.0, -155.0, -194.0, -35.0
    )

    pivot_left = (
        -75.0, 75.0, 150.0, 402.0, -30.0, 150.0
    )
    pivot_right = (
        -75.0, 75.0, -402.0, -150.0, -30.0, 150.0
    )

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
            assert bounds[0] >= -FRAME_X_LIMIT - EPS, (
                f"{part.id}: extends beyond rear x=-300"
            )
            assert bounds[1] <= FRAME_X_LIMIT + EPS, (
                f"{part.id}: extends beyond front x=300"
            )
            assert bounds[2] >= -150.0 - EPS, (
                f"{part.id}: extends outside central frame width"
            )
            assert bounds[3] <= 150.0 + EPS, (
                f"{part.id}: extends outside central frame width"
            )
            assert bounds[4] >= 165.0 - EPS, (
                f"{part.id}: extends below frame top"
            )
            assert bounds[5] <= SAFETY_Z_MAX + EPS, (
                f"{part.id}: exceeds z=230 safety equipment limit"
            )

            if part.id.startswith("electronics_estop"):
                expected_x = (
                    ESTOP_X[0]
                    if part.id.endswith("rear")
                    else ESTOP_X[1]
                )

                assert abs(
                    (bounds[0] + bounds[1]) / 2 - expected_x
                ) <= EPS, (
                    f"{part.id}: must be centered at "
                    f"x={expected_x}, y=0"
                )

                assert abs(
                    (bounds[2] + bounds[3]) / 2 - ESTOP_Y
                ) <= EPS, (
                    f"{part.id}: must be centered at y=0"
                )
        else:
            assert _inside(bounds, bay_limits), (
                f"{part.id}: outside electronics bay: {bounds}"
            )

        for neighbour, envelope in neighbours.items():
            assert not _overlap(bounds, envelope), (
                f"{part.id}: intersects {neighbour}"
            )

        _check_steering_clearance(part, bounds)

        print(
            f"{part.id:38s} "
            f"{part.kg:7.3f} kg  "
            f"x=[{bounds[0]:7.1f},{bounds[1]:7.1f}] "
            f"y=[{bounds[2]:7.1f},{bounds[3]:7.1f}] "
            f"z=[{bounds[4]:7.1f},{bounds[5]:7.1f}]"
        )

    # Every enclosure component must remain within the revised bay.
    for part in items:
        if part.id not in safety_ids:
            assert _inside(_bounds(part), bay_limits), (
                f"{part.id}: electronics bay boundary violation"
            )

    lid = next(
        part for part in items
        if part.id == "electronics_lid"
    )

    assert _bounds(lid)[5] <= -40.0 + EPS, (
        "electronics_lid: exceeds frozen upper boundary z=-40"
    )

    # Purchased equipment envelopes must not collide.
    purchased = [
        part for part in items
        if part.process == "bought"
        and part.id not in safety_ids
        and not part.id.startswith("electronics_gland_")
        and part.id != "electronics_lid_gasket"
    ]

    for index, first in enumerate(purchased):
        for second in purchased[index + 1:]:
            assert not _overlap(
                _bounds(first),
                _bounds(second),
            ), (
                f"Equipment collision: {first.id} / {second.id}"
            )

    # Cable glands must remain inside the revised electronics bay.
    for part in items:
        if part.id.startswith("electronics_gland_"):
            bounds = _bounds(part)

            assert _inside(bounds, bay_limits), (
                f"{part.id}: outside electronics bay"
            )

            assert bounds[0] >= BAY_X[0] - EPS
            assert bounds[1] <= BAY_X[1] + EPS

    # Safety controls must remain inside the overall chassis x limits.
    for part in items:
        if part.id in safety_ids:
            bounds = _bounds(part)

            assert bounds[0] >= -FRAME_X_LIMIT - EPS
            assert bounds[1] <= FRAME_X_LIMIT + EPS

    # Emergency-stop buttons and brackets must not intersect.
    for suffix in ("rear", "front"):
        button = next(
            part for part in items
            if part.id == f"electronics_estop_{suffix}"
        )
        bracket = next(
            part for part in items
            if part.id == f"electronics_estop_bracket_{suffix}"
        )

        assert not _overlap(
            _bounds(button),
            _bounds(bracket),
        ), f"Emergency-stop assembly collision: {suffix}"

    beacon = next(
        part for part in items
        if part.id == "electronics_beacon"
    )
    beacon_bracket = next(
        part for part in items
        if part.id == "electronics_beacon_bracket"
    )

    assert not _overlap(
        _bounds(beacon),
        _bounds(beacon_bracket),
    ), "Beacon assembly collision"

    print(f"\nParts: {len(items)}")
    print(f"Total indicative mass: {sum(p.kg for p in items):.3f} kg")


if __name__ == "__main__":
    _self_check(parts())
