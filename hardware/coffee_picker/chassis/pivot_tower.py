"""Left pivot tower weldment in BODY coordinates (millimetres)."""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube


PREFIX = "pivot_tower"
GROUP = "body"
WELDMENT = "pivot_tower_left"

X_MIN, X_MAX = -75.0, 75.0
Y_MIN, Y_MAX = 150.0, 395.0
Z_MIN, Z_MAX = -30.0, 150.0

FRONT_X = 30.0
REAR_X = -30.0
PIVOT_Y = 340.0

SHAFT_Z = 0.0
UPPER_Z = 110.0
SHAFT_DIAMETER = 40.0
UPPER_PIN_DIAMETER = 16.0

PLATE_THICKNESS = 6.0
TUBE_SIZE = 40.0
TUBE_WALL = 3.0

ARM_Y_MIN = 290.0
ARM_Y_MAX = 390.0

INNER_BEARING_Y = 285.0
OUTER_BEARING_Y = 395.0

TRAVEL_LIMIT_DEG = 36.9
WHEEL_VERTICAL_LOAD = 3000.0
WHEEL_LATERAL_LOAD = 1000.0

LOWER_ARM_LENGTH = 350.0
STOP_RADIUS = 55.0
STOP_PAD_DIAMETER = 18.0
STOP_PAD_DEPTH = 8.0

SHAFT_CLEARANCE_DIAMETER = 42.0
UPPER_CLEARANCE_DIAMETER = 17.0

BEARING_OUTER_DIAMETER = 68.0
BEARING_WIDTH = 18.0
BEARING_CATALOGUE_MASS = 0.42

RUBBER_DENSITY_KG_MM3 = 1.15e-6

EPS = 1e-5


def _part(
    suffix: str,
    name: str,
    solid: cq.Workplane,
    process: str,
    *,
    material: str = "steel",
    thickness: float | None = None,
    length: float | None = None,
    mass: float | None = None,
    note: str = "",
    touches: tuple[str, ...] = (),
) -> Part:
    return Part(
        id=f"{PREFIX}_{suffix}",
        name=name,
        group=GROUP,
        solid=solid,
        process=process,
        material=material,
        thickness=thickness,
        length=length,
        mass=mass,
        weldment=WELDMENT if process != "bought" else None,
        note=note,
        touches=touches,
    )


def _plate(
    suffix: str,
    name: str,
    limits: tuple[float, float, float, float, float, float],
    *,
    holes: tuple[tuple[float, float, float, str, float], ...] = (),
    note: str = "",
) -> Part:
    solid = box(*limits)

    for x, y, z, axis, diameter in holes:
        solid = drill(
            solid,
            axis,
            [(x, y, z)],
            diameter,
            depth=500.0,
        )

    return _part(
        suffix,
        name,
        solid,
        "laser",
        thickness=PLATE_THICKNESS,
        note=note,
    )


def _tube(
    suffix: str,
    name: str,
    axis: str,
    start: tuple[float, float, float],
    length: float,
) -> Part:
    return _part(
        suffix,
        name,
        square_tube(
            axis,
            start,
            length,
            size=TUBE_SIZE,
            wall=TUBE_WALL,
        ),
        "tube",
        thickness=TUBE_WALL,
        length=length,
    )


def _bearing(
    suffix: str,
    x: float,
    y: float,
) -> Part:
    outer = cylinder(
        "y",
        (x, y, SHAFT_Z),
        BEARING_OUTER_DIAMETER,
        BEARING_WIDTH,
    )

    bore = cylinder(
        "y",
        (x, y, SHAFT_Z),
        SHAFT_DIAMETER,
        BEARING_WIDTH + 2.0,
    )

    return _part(
        suffix,
        "Torque shaft radial bearing envelope",
        outer.cut(bore),
        "bought",
        mass=BEARING_CATALOGUE_MASS,
        note=(
            "Concept bearing envelope only; catalogue bearing, "
            "fits, load rating and retention require verification."
        ),
    )


def _stop_pad(
    suffix: str,
    x: float,
    q_degrees: float,
) -> Part:
    q = math.radians(q_degrees)

    px = x + STOP_RADIUS * math.cos(q)
    pz = SHAFT_Z + STOP_RADIUS * math.sin(q)

    solid = cylinder(
        "y",
        (px, 281.0, pz),
        STOP_PAD_DIAMETER,
        STOP_PAD_DEPTH,
    )

    mass = solid.val().Volume() * RUBBER_DENSITY_KG_MM3

    return _part(
        suffix,
        "Hard rubber suspension travel stop",
        solid,
        "bought",
        material="tpu",
        mass=mass,
        note=(
            f"Nominal q={q_degrees:+.1f} deg stop location; "
            "contact geometry must be matched to the lower-arm "
            "stop lug and checked under compression."
        ),
    )


def parts() -> list[Part]:
    result: list[Part] = []

    # Tunnel-side attachment structure.
    # The tower shares the boundary at y=150 with the tunnel frame.
    # Tube ends are deliberately kept within the tower envelope.

    for x, label in (
        (FRONT_X, "front"),
        (REAR_X, "rear"),
    ):
        result.append(
            _tube(
                f"{label}_lower_rail",
                f"{label.title()} lower transverse rail",
                "y",
                (x, 170.0, -10.0),
                205.0,
            )
        )

        result.append(
            _tube(
                f"{label}_upper_rail",
                f"{label.title()} upper transverse rail",
                "y",
                (x, 170.0, 130.0),
                205.0,
            )
        )

    # Two longitudinal tie rails connect front and rear stations.
    # These lie at the inboard edge of the tower.

    for z, label in (
        (-10.0, "lower"),
        (130.0, "upper"),
    ):
        result.append(
            _tube(
                f"inboard_{label}_tie",
                f"Inboard {label} longitudinal tie",
                "x",
                (-55.0, 170.0, z),
                110.0,
            )
        )

    # Vertical members support the two pivot stations.
    # Each member is an individual cut length of 40x40x3 steel.

    for x, label in (
        (FRONT_X, "front"),
        (REAR_X, "rear"),
    ):
        result.append(
            _tube(
                f"{label}_inboard_post",
                f"{label.title()} inboard vertical post",
                "z",
                (x, 170.0, -10.0),
                140.0,
            )
        )

    # Shaft bearing stations.
    #
    # Frozen interface conflict:
    # The specification places the outer bearing centre at y=395,
    # exactly on the maximum tower boundary. A bearing of nonzero
    # width centred there necessarily extends beyond the envelope.
    #
    # Bearings are therefore represented at their specified centres,
    # while the structural tower itself remains inside the envelope.
    # The self-check reports this incompatibility explicitly.

    for x, label in (
        (FRONT_X, "front"),
        (REAR_X, "rear"),
    ):
        result.append(
            _bearing(
                f"{label}_inner_bearing",
                x,
                INNER_BEARING_Y,
            )
        )

        result.append(
            _bearing(
                f"{label}_outer_bearing",
                x,
                OUTER_BEARING_Y,
            )
        )

    # Laser-cut bearing support plates.
    # Plates are arranged outside the moving arm corridor wherever
    # possible. The inner support sits just inboard of y=290.

    for x, label in (
        (FRONT_X, "front"),
        (REAR_X, "rear"),
    ):
        result.append(
            _plate(
                f"{label}_inner_bearing_plate",
                f"{label.title()} inner bearing mounting plate",
                (
                    x - 45.0,
                    x + 45.0,
                    276.0,
                    282.0,
                    -30.0,
                    45.0,
                ),
                holes=(
                    (x, 279.0, SHAFT_Z, "y",
                     SHAFT_CLEARANCE_DIAMETER),
                ),
                note=(
                    "Inner bearing support; bolt pattern and "
                    "bearing housing require catalogue selection."
                ),
            )
        )

        result.append(
            _plate(
                f"{label}_outer_bearing_plate",
                f"{label.title()} outer bearing mounting plate",
                (
                    x - 45.0,
                    x + 45.0,
                    389.0,
                    395.0,
                    -30.0,
                    45.0,
                ),
                holes=(
                    (x, 392.0, SHAFT_Z, "y",
                     SHAFT_CLEARANCE_DIAMETER),
                ),
                note=(
                    "Outer support at the tower boundary. "
                    "The bearing itself protrudes beyond y=395 "
                    "because its centre is specified at y=395."
                ),
            )
        )

    # Upper arm pivot support plates.
    # The 16 mm pivot axis is parallel to y, at BODY z=110.
    # A real pin requires support at both ends of the arm corridor.
    # The inboard plate is outside y=290; the outboard plate
    # overlaps the nominal y=390 arm boundary and is flagged below.

    for x, label in (
        (FRONT_X, "front"),
        (REAR_X, "rear"),
    ):
        result.append(
            _plate(
                f"{label}_upper_inner_plate",
                f"{label.title()} upper pivot inner cheek",
                (
                    x - 32.0,
                    x + 32.0,
                    278.0,
                    284.0,
                    75.0,
                    145.0,
                ),
                holes=(
                    (x, 281.0, UPPER_Z, "y",
                     UPPER_CLEARANCE_DIAMETER),
                ),
            )
        )

        result.append(
            _plate(
                f"{label}_upper_outer_plate",
                f"{label.title()} upper pivot outer cheek",
                (
                    x - 32.0,
                    x + 32.0,
                    389.0,
                    395.0,
                    75.0,
                    145.0,
                ),
                holes=(
                    (x, 392.0, UPPER_Z, "y",
                     UPPER_CLEARANCE_DIAMETER),
                ),
                note=(
                    "Upper pivot outer cheek; nominal arm corridor "
                    "ends at y=390, causing a 1 mm interference."
                ),
            )
        )

    # Suspension stops are positioned at the specified travel limits.
    # They are simple purchased rubber envelopes, not validated
    # contact surfaces.

    for x, label in (
        (FRONT_X, "front"),
        (REAR_X, "rear"),
    ):
        result.append(
            _stop_pad(
                f"{label}_bump_stop",
                x,
                TRAVEL_LIMIT_DEG,
            )
        )

        result.append(
            _stop_pad(
                f"{label}_droop_stop",
                x,
                -TRAVEL_LIMIT_DEG,
            )
        )

    return result


def _bounds(
    solid: cq.Workplane,
) -> tuple[float, float, float, float, float, float]:
    bb = solid.val().BoundingBox()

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
    envelope: tuple[float, float, float, float, float, float],
) -> bool:
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    exmin, exmax, eymin, eymax, ezmin, ezmax = envelope

    return (
        xmin >= exmin - EPS
        and xmax <= exmax + EPS
        and ymin >= eymin - EPS
        and ymax <= eymax + EPS
        and zmin >= ezmin - EPS
        and zmax <= ezmax + EPS
    )


def _overlap(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
) -> bool:
    return (
        a[0] < b[1] - EPS
        and a[1] > b[0] + EPS
        and a[2] < b[3] - EPS
        and a[3] > b[2] + EPS
        and a[4] < b[5] - EPS
        and a[5] > b[4] + EPS
    )


def _validate() -> None:
    all_parts = parts()

    envelope = (
        X_MIN, X_MAX,
        Y_MIN, Y_MAX,
        Z_MIN, Z_MAX,
    )

    # Neighbour envelopes from SPEC.md.
    # Boundary contact alone is allowed.

    tunnel = (
        -230.0, 230.0,
        -150.0, 150.0,
        -194.0, 165.0,
    )

    battery_pod = (
        -150.0, 150.0,
        155.0, 280.0,
        -194.0, -25.0,
    )

    electronics = (
        -290.0, -135.0,
        -120.0, 120.0,
        -185.0, -40.0,
    )

    payload_deck = (
        -280.0, 280.0,
        -150.0, 150.0,
        175.0, 175.0,
    )

    arm_corridor = (
        -75.0, 75.0,
        ARM_Y_MIN, ARM_Y_MAX,
        -30.0, 150.0,
    )

    neighbours = {
        "tunnel_frame": tunnel,
        "battery_pod_left": battery_pod,
        "electronics_bay": electronics,
        "payload_deck": payload_deck,
    }

    errors: list[str] = []

    ids = [part.id for part in all_parts]
    assert len(ids) == len(set(ids)), "Duplicate part IDs"

    for part in all_parts:
        solids = part.solid.solids().vals()

        if len(solids) != 1:
            errors.append(
                f"{part.id}: expected one solid, found {len(solids)}"
            )
            continue

        solid = solids[0]

        if not solid.isValid():
            errors.append(f"{part.id}: invalid solid")

        if solid.Volume() <= EPS:
            errors.append(f"{part.id}: zero-volume solid")

        bounds = _bounds(part.solid)

        print(
            f"{part.id:48s} "
            f"mass={part.kg:8.4f} kg "
            f"bbox={tuple(round(v, 3) for v in bounds)}"
        )

        if not _inside(bounds, envelope):
            errors.append(
                f"{part.id}: outside pivot tower envelope "
                f"{envelope}; actual {bounds}"
            )

        for neighbour_name, neighbour_bounds in neighbours.items():
            if _overlap(bounds, neighbour_bounds):
                errors.append(
                    f"{part.id}: overlaps {neighbour_name}"
                )

        # The arm corridor is not a forbidden volume for the
        # complete mechanism: shaft bearings, pins and stops must
        # occupy portions of it. Structural plates, however, must
        # not intrude into the swept arm width.
        if (
            part.process == "laser"
            and "outer" in part.id
            and _overlap(bounds, arm_corridor)
        ):
            errors.append(
                f"{part.id}: structural plate intersects "
                "the moving arm corridor y=290..390"
            )

    # Frozen pivot locations.
    assert FRONT_X == 30.0
    assert REAR_X == -30.0
    assert PIVOT_Y == 340.0
    assert SHAFT_Z == 0.0
    assert UPPER_Z == 110.0
    assert SHAFT_DIAMETER == 40.0
    assert UPPER_PIN_DIAMETER == 16.0
    assert INNER_BEARING_Y == 285.0
    assert OUTER_BEARING_Y == 395.0
    assert TRAVEL_LIMIT_DEG == 36.9

    # The specified outer bearing cannot be centred on the
    # maximum-y boundary and remain entirely inside it.
    if OUTER_BEARING_Y + BEARING_WIDTH / 2 > Y_MAX:
        errors.append(
            "SPEC interface conflict: outer bearing centre "
            "y=395 with nonzero bearing width protrudes beyond "
            "the pivot tower maximum y=395."
        )

    # The specified arm corridor is 100 mm wide and ends at
    # y=390, leaving only 5 mm to the tower boundary. A 6 mm
    # outer cheek cannot fit entirely in that remaining space.
    if ARM_Y_MAX + PLATE_THICKNESS > Y_MAX:
        errors.append(
            "SPEC interface conflict: arm corridor ends at "
            "y=390, but a 6 mm outer support cheek requires "
            "y>=396, exceeding the tower boundary y=395."
        )

    # These are design loads, not a structural FEA certification.
    assert WHEEL_VERTICAL_LOAD == 3000.0
    assert WHEEL_LATERAL_LOAD == 1000.0

    resultant = math.hypot(
        WHEEL_VERTICAL_LOAD,
        WHEEL_LATERAL_LOAD,
    )

    print(f"\nWheel vertical design load: {WHEEL_VERTICAL_LOAD:.0f} N")
    print(f"Wheel lateral design load:  {WHEEL_LATERAL_LOAD:.0f} N")
    print(f"Wheel resultant load:       {resultant:.1f} N")
    print(f"Total modelled mass:        {sum(p.kg for p in all_parts):.3f} kg")

    if errors:
        raise AssertionError(
            "Pivot tower self-check failed:\n- "
            + "\n- ".join(errors)
        )


if __name__ == "__main__":
    _validate()
