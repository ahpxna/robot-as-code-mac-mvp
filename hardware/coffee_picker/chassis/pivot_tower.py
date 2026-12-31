"""Left pivot tower weldment in BODY coordinates (millimetres)."""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube


PREFIX = "pivot_tower"
GROUP = "body"
WELDMENT = "pivot_tower_left"

X_MIN, X_MAX = -75.0, 75.0
Y_MIN, Y_MAX = 150.0, 402.0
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
OUTER_BEARING_Y = 399.0

BEARING_OUTER_DIAMETER = 60.0
BEARING_WIDTH = 6.0
BEARING_CATALOGUE_MASS = 0.20

SHAFT_CLEARANCE_DIAMETER = 62.0
UPPER_CLEARANCE_DIAMETER = 17.0

TRAVEL_LIMIT_DEG = 36.9
WHEEL_VERTICAL_LOAD = 3000.0
WHEEL_LATERAL_LOAD = 1000.0

STOP_RADIUS = 34.9
STOP_PAD_DIAMETER = 18.0
STOP_PAD_DEPTH = 8.0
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
    holes: tuple[
        tuple[float, float, float, str, float], ...
    ] = (),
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
            "Concept bearing envelope, 60 mm outside diameter, "
            "40 mm bore and 6 mm width. Final bearing selection, "
            "load rating, fits, lubrication and retention "
            "require catalogue verification."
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
        (px, 278.0, pz),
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
            f"Nominal q={q_degrees:+.1f} degree stop position. "
            "Contact geometry and compression require "
            "verification against the lower arm stop lug."
        ),
    )


def parts() -> list[Part]:
    result: list[Part] = []

    # Inner tower structure.

    for x, label in (
        (FRONT_X, "front"),
        (REAR_X, "rear"),
    ):
        result.append(
            _tube(
                f"{label}_lower_rail",
                f"{label.title()} lower transverse rail",
                "y",
                (x, 150.0, -10.0),
                132.0,
            )
        )

        result.append(
            _tube(
                f"{label}_upper_rail",
                f"{label.title()} upper transverse rail",
                "y",
                (x, 150.0, 130.0),
                132.0,
            )
        )

    # Longitudinal ties connect the front and rear stations.

    for z, label in (
        (-10.0, "lower"),
        (130.0, "upper"),
    ):
        result.append(
            _tube(
                f"inboard_{label}_tie",
                f"Inboard {label} longitudinal tie",
                "x",
                (-50.0, 170.0, z),
                100.0,
            )
        )

    # Vertical posts at the two pivot stations.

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

    # Lower torque shaft bearing supports.
    # Inner cheek: y=282..288.
    # Outer cheek: y=396..402.

    for x, label in (
        (FRONT_X, "front"),
        (REAR_X, "rear"),
    ):
        result.append(
            _plate(
                f"{label}_inner_bearing_plate",
                f"{label.title()} inner shaft bearing cheek",
                (
                    x - 45.0,
                    x + 45.0,
                    282.0,
                    288.0,
                    -30.0,
                    45.0,
                ),
                holes=(
                    (
                        x,
                        INNER_BEARING_Y,
                        SHAFT_Z,
                        "y",
                        SHAFT_CLEARANCE_DIAMETER,
                    ),
                ),
            )
        )

        result.append(
            _plate(
                f"{label}_outer_bearing_plate",
                f"{label.title()} outer shaft bearing cheek",
                (
                    x - 45.0,
                    x + 45.0,
                    396.0,
                    402.0,
                    -30.0,
                    45.0,
                ),
                holes=(
                    (
                        x,
                        OUTER_BEARING_Y,
                        SHAFT_Z,
                        "y",
                        SHAFT_CLEARANCE_DIAMETER,
                    ),
                ),
            )
        )

    # Upper arm pivot supports.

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
                    282.0,
                    288.0,
                    75.0,
                    145.0,
                ),
                holes=(
                    (
                        x,
                        285.0,
                        UPPER_Z,
                        "y",
                        UPPER_CLEARANCE_DIAMETER,
                    ),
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
                    396.0,
                    402.0,
                    75.0,
                    145.0,
                ),
                holes=(
                    (
                        x,
                        399.0,
                        UPPER_Z,
                        "y",
                        UPPER_CLEARANCE_DIAMETER,
                    ),
                ),
            )
        )

    # Torque shaft bearing envelopes.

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

    # Mechanical travel stops.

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
    return all(
        bounds[index] >= envelope[index] - EPS
        and bounds[index + 1] <= envelope[index + 1] + EPS
        for index in (0, 2, 4)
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
    model = parts()

    envelope = (
        X_MIN,
        X_MAX,
        Y_MIN,
        Y_MAX,
        Z_MIN,
        Z_MAX,
    )

    tunnel = (
        -230.0,
        230.0,
        -150.0,
        150.0,
        -194.0,
        165.0,
    )

    battery_pod = (
        -150.0,
        150.0,
        155.0,
        280.0,
        -194.0,
        -35.0,
    )

    electronics = (
        -290.0,
        -135.0,
        -120.0,
        120.0,
        -185.0,
        -40.0,
    )

    payload_deck = (
        -280.0,
        280.0,
        -150.0,
        150.0,
        175.0,
        175.0,
    )

    neighbours = {
        "tunnel_frame": tunnel,
        "battery_pod_left": battery_pod,
        "electronics_bay": electronics,
        "payload_deck": payload_deck,
    }

    arm_corridor = (
        X_MIN,
        X_MAX,
        ARM_Y_MIN,
        ARM_Y_MAX,
        Z_MIN,
        Z_MAX,
    )

    errors: list[str] = []

    ids = [part.id for part in model]
    assert len(ids) == len(set(ids)), "Duplicate part IDs"

    for part in model:
        solids = part.solid.solids().vals()

        if len(solids) != 1:
            errors.append(
                f"{part.id}: expected one solid, "
                f"found {len(solids)}"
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
                f"{part.id}: outside pivot tower envelope; "
                f"actual={bounds}, required={envelope}"
            )

        for name, neighbour in neighbours.items():
            if _overlap(bounds, neighbour):
                errors.append(
                    f"{part.id}: overlaps {name}"
                )

        if (
            part.process in ("laser", "tube")
            and _overlap(bounds, arm_corridor)
        ):
            errors.append(
                f"{part.id}: structural member intersects "
                "the moving arm corridor y=290..390"
            )

    # Frozen interfaces.

    assert FRONT_X == 30.0
    assert REAR_X == -30.0
    assert PIVOT_Y == 340.0
    assert SHAFT_Z == 0.0
    assert UPPER_Z == 110.0

    assert SHAFT_DIAMETER == 40.0
    assert UPPER_PIN_DIAMETER == 16.0

    assert ARM_Y_MIN == 290.0
    assert ARM_Y_MAX == 390.0

    assert INNER_BEARING_Y == 285.0
    assert OUTER_BEARING_Y == 399.0

    assert PLATE_THICKNESS == 6.0
    assert Y_MAX == 402.0

    # Verify the specified outer cheek separation.

    outer_cheek_start = 396.0
    outer_cheek_end = 402.0

    assert outer_cheek_start - ARM_Y_MAX == 6.0
    assert outer_cheek_end == Y_MAX
    assert outer_cheek_end - outer_cheek_start == PLATE_THICKNESS

    # Verify bearing positions and support widths.

    assert INNER_BEARING_Y - BEARING_WIDTH / 2 >= 282.0
    assert INNER_BEARING_Y + BEARING_WIDTH / 2 <= 288.0
    assert OUTER_BEARING_Y - BEARING_WIDTH / 2 >= outer_cheek_start
    assert OUTER_BEARING_Y + BEARING_WIDTH / 2 <= outer_cheek_end

    # Bearing radial envelope must fit the tower vertically.

    assert BEARING_OUTER_DIAMETER <= 2.0 * min(
        SHAFT_Z - Z_MIN,
        Z_MAX - SHAFT_Z,
    ), "Bearing outside diameter exceeds available tower height"

    assert BEARING_OUTER_DIAMETER > SHAFT_DIAMETER
    assert SHAFT_CLEARANCE_DIAMETER > BEARING_OUTER_DIAMETER
    assert BEARING_WIDTH == PLATE_THICKNESS

    assert TRAVEL_LIMIT_DEG == 36.9

    # Account for the finite pad radius at maximum droop.

    pad_radius = STOP_PAD_DIAMETER / 2
    droop_centre_z = -STOP_RADIUS * math.sin(
        math.radians(TRAVEL_LIMIT_DEG)
    )
    droop_lowest_z = droop_centre_z - pad_radius

    assert droop_lowest_z >= Z_MIN, (
        f"Droop stop extends below tower: centre z="
        f"{droop_centre_z:.6f}, pad radius={pad_radius:.6f}, "
        f"lowest z={droop_lowest_z:.6f}, tower minimum z={Z_MIN:.6f}"
    )

    for part in model:
        if "stop" in part.id:
            assert _inside(_bounds(part.solid), envelope), (
                f"{part.id}: stop exceeds tower envelope"
            )

    # Design load inputs; this is not a structural FEA certification.

    assert WHEEL_VERTICAL_LOAD == 3000.0
    assert WHEEL_LATERAL_LOAD == 1000.0

    resultant = math.hypot(
        WHEEL_VERTICAL_LOAD,
        WHEEL_LATERAL_LOAD,
    )

    print()
    print(f"Wheel vertical design load: {WHEEL_VERTICAL_LOAD:.0f} N")
    print(f"Wheel lateral design load:  {WHEEL_LATERAL_LOAD:.0f} N")
    print(f"Wheel resultant load:       {resultant:.1f} N")
    print(f"Total modelled mass:        {sum(p.kg for p in model):.3f} kg")

    if errors:
        raise AssertionError(
            "Pivot tower self-check failed:\n- "
            + "\n- ".join(errors)
        )


if __name__ == "__main__":
    _validate()
