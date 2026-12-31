"""Steering housing, kingpin, bearings, motor, encoder and pivot clevises.

Frame: HOUSING, front-left corner, millimetres.

The housing is fixed to the parallelogram arms. The kingpin and its
steering flange rotate with the fork about (60, 0, z).

Interfaces:
    Lower outer pivot: (0, 0, 0), pin axis Y, diameter 16.
    Upper outer pivot: (0, 0, 110), pin axis Y, diameter 16.
    Pivot bushing span: 90.
    Steering axis: (60, 0), vertical.
    Wheel centre: (60, 0, -265).
    Kingpin: diameter 40.
    Bearings: two 32008 tapered roller bearings.
    Steering range: +/-45 degrees.
    Mechanical stops: +/-47 degrees.

The purchased steering drive is represented by an envelope. Its
internal gearing, brake and bearing preload require supplier drawings.
"""

from __future__ import annotations

import math

import cadquery as cq

try:
    from .common import Part, box, cylinder, drill, square_tube
except ImportError:
    from common import Part, box, cylinder, drill, square_tube


PREFIX = "steer_housing"
GROUP = "housing"

# Frozen interfaces
LOWER_PIVOT_Z = 0.0
UPPER_PIVOT_Z = 110.0
PIVOT_X = 0.0
PIVOT_Y = 0.0
PIVOT_PIN_D = 16.0
PIVOT_SPAN = 90.0

STEER_X = 60.0
STEER_Y = 0.0
WHEEL_Z = -265.0

KINGPIN_D = 40.0
KINGPIN_R = KINGPIN_D / 2.0

BEARING_TYPE = "32008"
BEARING_BORE = 40.0
BEARING_OD = 68.0
BEARING_WIDTH = 19.0
BEARING_Z = (-25.0, 95.0)

HOUSING_Z_MIN = -30.0
HOUSING_Z_MAX = 130.0

STEER_LIMIT = 45.0
HARD_STOP_LIMIT = 47.0

MOTOR_TORQUE_NM = 60.0
MOTOR_D = 80.0
MOTOR_LENGTH = 140.0
MOTOR_MASS = 3.8

# The specified motor envelope cannot fit wholly inside z=-30..130.
# It is mounted above the welded housing on the steering axis.
MOTOR_Z0 = 135.0
MOTOR_Z1 = MOTOR_Z0 + MOTOR_LENGTH

# Welded structure
PLATE_T = 6.0
SIDE_T = 5.0
EAR_T = 8.0

BOX_X0 = 28.0
BOX_X1 = 100.0
BOX_Y0 = -45.0
BOX_Y1 = 45.0
BOX_Z0 = -30.0
BOX_Z1 = 130.0

BEARING_SEAT_D = 68.0
BEARING_CLEARANCE_D = 68.2

# The 32008 bearing envelope is simplified to its catalogue dimensions.
BEARING_MASS = 0.31

# Pivot clevises: inner faces separated by 90 mm.
EAR_INNER_Y = 45.0
EAR_OUTER_Y = EAR_INNER_Y + EAR_T

EAR_X0 = -23.0
EAR_X1 = 24.0
EAR_HALF_HEIGHT = 22.0

BUSHING_OD = 24.0
BUSHING_ID = 16.0
BUSHING_LENGTH = 90.0

# Kingpin and steering flange
KINGPIN_Z0 = -51.0
KINGPIN_Z1 = 121.0
FLANGE_D = 76.0
FLANGE_T = 10.0
FLANGE_Z0 = -51.0
FLANGE_BOLT_PCD = 60.0
FLANGE_BOLT_D = 8.5
FLANGE_BOLT_COUNT = 6

LOCKNUT_D = 55.0
LOCKNUT_HEIGHT = 10.0
LOCKNUT_Z0 = 115.0

# Steering motor mounting
MOTOR_MOUNT_T = 5.0
MOTOR_MOUNT_D = 90.0
MOTOR_BOLT_PCD = 72.0
MOTOR_BOLT_D = 6.6

# Encoder
ENCODER_D = 36.0
ENCODER_HEIGHT = 16.0
ENCODER_MASS = 0.09
ENCODER_Z0 = MOTOR_Z1 + 2.0

# Mechanical stops, represented as fixed stop blocks and a rotating lug.
STOP_RADIUS = 34.0
STOP_BLOCK_D = 8.0
STOP_BLOCK_HEIGHT = 10.0
STOP_Z = -43.0

# Conservative packaging checks.
PIVOT_TOWER_X_LIMIT = 75.0
PIVOT_TOWER_Y_MIN = 150.0
PIVOT_TOWER_Y_MAX = 395.0
PIVOT_TOWER_Z_MIN = -30.0
PIVOT_TOWER_Z_MAX = 150.0

KEEP_FREE_RADIUS = 225.0
KEEP_FREE_Z_MAX = -45.0

EPS = 1e-5


def _part(
    suffix: str,
    name: str,
    solid: cq.Workplane,
    process: str,
    *,
    material: str = "steel",
    thickness: float | None = None,
    mass: float | None = None,
    weldment: str | None = None,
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
        mass=mass,
        weldment=weldment,
        note=note,
        touches=touches,
    )


def _ring(
    axis: str,
    centre: tuple[float, float, float],
    outside: float,
    inside: float,
    length: float,
) -> cq.Workplane:
    return cylinder(axis, centre, outside, length).cut(
        cylinder(axis, centre, inside, length + 2.0)
    )


def _bolt_circle(
    cx: float,
    cy: float,
    z: float,
    pcd: float,
    count: int,
) -> list[tuple[float, float, float]]:
    return [
        (
            cx + 0.5 * pcd * math.cos(2.0 * math.pi * i / count),
            cy + 0.5 * pcd * math.sin(2.0 * math.pi * i / count),
            z,
        )
        for i in range(count)
    ]


def _housing_weldment() -> list[Part]:
    result: list[Part] = []
    weldment = "steering_housing_weldment"

    # Two vertical walls form the main welded enclosure.
    # Bearing openings are bored through the top and bottom plates.
    left_wall = box(
        BOX_X0, BOX_X1,
        BOX_Y0, BOX_Y0 + SIDE_T,
        BOX_Z0 + PLATE_T, BOX_Z1 - PLATE_T,
    )

    right_wall = box(
        BOX_X0, BOX_X1,
        BOX_Y1 - SIDE_T, BOX_Y1,
        BOX_Z0 + PLATE_T, BOX_Z1 - PLATE_T,
    )

    result.append(
        _part(
            "wall_left",
            "Housing left wall",
            left_wall,
            "laser",
            thickness=SIDE_T,
            weldment=weldment,
        )
    )
    result.append(
        _part(
            "wall_right",
            "Housing right wall",
            right_wall,
            "laser",
            thickness=SIDE_T,
            weldment=weldment,
        )
    )

    # End walls close the rectangular box.
    front_wall = box(
        BOX_X1 - SIDE_T, BOX_X1,
        BOX_Y0 + SIDE_T, BOX_Y1 - SIDE_T,
        BOX_Z0 + PLATE_T, BOX_Z1 - PLATE_T,
    )

    rear_wall = box(
        BOX_X0, BOX_X0 + SIDE_T,
        BOX_Y0 + SIDE_T, BOX_Y1 - SIDE_T,
        BOX_Z0 + PLATE_T, BOX_Z1 - PLATE_T,
    )

    result.append(
        _part(
            "wall_front",
            "Housing front wall",
            front_wall,
            "laser",
            thickness=SIDE_T,
            weldment=weldment,
        )
    )
    result.append(
        _part(
            "wall_rear",
            "Housing rear wall",
            rear_wall,
            "laser",
            thickness=SIDE_T,
            weldment=weldment,
        )
    )

    bottom = box(
        BOX_X0, BOX_X1,
        BOX_Y0, BOX_Y1,
        BOX_Z0, BOX_Z0 + PLATE_T,
    )
    bottom = drill(
        bottom,
        "z",
        [(STEER_X, STEER_Y, BOX_Z0 + PLATE_T / 2)],
        KINGPIN_D + 2.0,
        PLATE_T + 2.0,
    )

    top = box(
        BOX_X0, BOX_X1,
        BOX_Y0, BOX_Y1,
        BOX_Z1 - PLATE_T, BOX_Z1,
    )
    top = drill(
        top,
        "z",
        [(STEER_X, STEER_Y, BOX_Z1 - PLATE_T / 2)],
        KINGPIN_D + 2.0,
        PLATE_T + 2.0,
    )

    result.append(
        _part(
            "bottom_plate",
            "Housing bottom plate",
            bottom,
            "laser",
            thickness=PLATE_T,
            weldment=weldment,
        )
    )
    result.append(
        _part(
            "top_plate",
            "Housing top plate",
            top,
            "laser",
            thickness=PLATE_T,
            weldment=weldment,
        )
    )

    # Bearing seats are separate machined steel carriers welded into
    # the enclosure. The catalogue bearings remain separate parts.
    for index, z in enumerate(BEARING_Z):
        seat = _ring(
            "z",
            (STEER_X, STEER_Y, z),
            80.0,
            BEARING_CLEARANCE_D,
            BEARING_WIDTH + 4.0,
        )

        result.append(
            _part(
                f"bearing_seat_{index}",
                f"32008 bearing seat {index + 1}",
                seat,
                "machined",
                weldment=weldment,
                note=(
                    "Final bearing fit, shoulder geometry and preload "
                    "must follow the selected bearing manufacturer's drawing."
                ),
            )
        )

    return result


def _clevis_parts() -> list[Part]:
    result: list[Part] = []
    weldment = "steering_housing_weldment"

    for level, z in (
        ("lower", LOWER_PIVOT_Z),
        ("upper", UPPER_PIVOT_Z),
    ):
        for side, y0, y1 in (
            ("left", -EAR_OUTER_Y, -EAR_INNER_Y),
            ("right", EAR_INNER_Y, EAR_OUTER_Y),
        ):
            ear = box(
                EAR_X0,
                EAR_X1,
                y0,
                y1,
                z - EAR_HALF_HEIGHT,
                z + EAR_HALF_HEIGHT,
            )
            ear = drill(
                ear,
                "y",
                [(PIVOT_X, (y0 + y1) / 2.0, z)],
                PIVOT_PIN_D,
                EAR_T + 2.0,
            )

            result.append(
                _part(
                    f"{level}_ear_{side}",
                    f"{level.title()} pivot {side} clevis ear",
                    ear,
                    "laser",
                    thickness=EAR_T,
                    weldment=weldment,
                    note="16 mm pivot pin axis parallel to Y.",
                )
            )

        # The bushing is a purchased sleeve spanning the inner faces.
        # It is an envelope for the mating arm-eye assembly, not a
        # welded member of the housing.
        bush = _ring(
            "y",
            (PIVOT_X, PIVOT_Y, z),
            BUSHING_OD,
            BUSHING_ID,
            BUSHING_LENGTH,
        )

        result.append(
            _part(
                f"{level}_bushing",
                f"{level.title()} outer pivot bushing envelope",
                bush,
                "bought",
                mass=0.20,
                note=(
                    "Mating arm-eye bushing envelope; assembly ownership "
                    "must avoid duplicating it in the arm module."
                ),
            )
        )

        # Pin is modelled separately for assembly inspection.
        pin_length = 2.0 * EAR_OUTER_Y + 4.0
        pin = cylinder(
            "y",
            (PIVOT_X, PIVOT_Y, z),
            PIVOT_PIN_D,
            pin_length,
        )

        result.append(
            _part(
                f"{level}_pin",
                f"{level.title()} 16 mm pivot pin",
                pin,
                "machined",
                note="Retaining hardware is not included in this envelope.",
            )
        )

    # Horizontal welded bridges connect the clevis structure to the
    # steering box without changing the pivot coordinates.
    for level, z in (
        ("lower", LOWER_PIVOT_Z),
        ("upper", UPPER_PIVOT_Z),
    ):
        bridge = box(
            EAR_X1,
            BOX_X0,
            -EAR_INNER_Y,
            EAR_INNER_Y,
            z - 12.0,
            z + 12.0,
        )

        result.append(
            _part(
                f"{level}_bridge",
                f"{level.title()} pivot bridge",
                bridge,
                "machined",
                weldment=weldment,
            )
        )

    return result


def _steering_parts() -> list[Part]:
    result: list[Part] = []

    # A single solid kingpin carries the steering flange.
    kingpin = cylinder(
        "z",
        (STEER_X, STEER_Y, (KINGPIN_Z0 + KINGPIN_Z1) / 2),
        KINGPIN_D,
        KINGPIN_Z1 - KINGPIN_Z0,
    )

    flange = cylinder(
        "z",
        (STEER_X, STEER_Y, FLANGE_Z0 + FLANGE_T / 2),
        FLANGE_D,
        FLANGE_T,
    )

    flange = drill(
        flange,
        "z",
        _bolt_circle(
            STEER_X,
            STEER_Y,
            FLANGE_Z0 + FLANGE_T / 2,
            FLANGE_BOLT_PCD,
            FLANGE_BOLT_COUNT,
        ),
        FLANGE_BOLT_D,
        FLANGE_T + 2.0,
    )

    kingpin = kingpin.union(flange)

    result.append(
        _part(
            "kingpin",
            "40 mm kingpin with steering flange",
            kingpin,
            "machined",
            note=(
                "Rotating steering component. Flange mates with fork; "
                "bearing journals and retention require final machining."
            ),
            touches=("fork",),
        )
    )

    for index, z in enumerate(BEARING_Z):
        bearing = _ring(
            "z",
            (STEER_X, STEER_Y, z),
            BEARING_OD,
            BEARING_BORE,
            BEARING_WIDTH,
        )

        result.append(
            _part(
                f"bearing_32008_{index}",
                f"32008 tapered roller bearing {index + 1}",
                bearing,
                "bought",
                mass=BEARING_MASS,
                note=(
                    "Simplified bearing envelope, 40 x 68 x 19 mm. "
                    "Opposed bearing orientation and preload to be "
                    "defined from supplier data."
                ),
            )
        )

    locknut = _ring(
        "z",
        (
            STEER_X,
            STEER_Y,
            LOCKNUT_Z0 + LOCKNUT_HEIGHT / 2,
        ),
        LOCKNUT_D,
        KINGPIN_D,
        LOCKNUT_HEIGHT,
    )

    result.append(
        _part(
            "locknut",
            "Kingpin bearing locknut envelope",
            locknut,
            "bought",
            mass=0.14,
            note="Simplified locknut; thread and locking method TBD.",
        )
    )

    return result


def _motor_parts() -> list[Part]:
    result: list[Part] = []

    mount = cylinder(
        "z",
        (STEER_X, STEER_Y, MOTOR_Z0 - MOTOR_MOUNT_T / 2),
        MOTOR_MOUNT_D,
        MOTOR_MOUNT_T,
    )

    mount = drill(
        mount,
        "z",
        _bolt_circle(
            STEER_X,
            STEER_Y,
            MOTOR_Z0 - MOTOR_MOUNT_T / 2,
            MOTOR_BOLT_PCD,
            4,
        ),
        MOTOR_BOLT_D,
        MOTOR_MOUNT_T + 2.0,
    )

    result.append(
        _part(
            "motor_mount",
            "Steering drive motor mounting plate",
            mount,
            "machined",
            thickness=MOTOR_MOUNT_T,
        )
    )

    motor = cylinder(
        "z",
        (STEER_X, STEER_Y, (MOTOR_Z0 + MOTOR_Z1) / 2),
        MOTOR_D,
        MOTOR_LENGTH,
    )

    result.append(
        _part(
            "steering_motor",
            "60 Nm steering gearmotor envelope",
            motor,
            "bought",
            mass=MOTOR_MASS,
            note=(
                "80 mm diameter x 140 mm axial envelope. "
                "Assumes integrated reduction and fail-safe brake; "
                "supplier must confirm 60 Nm output, holding torque "
                "and packaging."
            ),
        )
    )

    encoder = cylinder(
        "z",
        (
            STEER_X,
            STEER_Y,
            ENCODER_Z0 + ENCODER_HEIGHT / 2,
        ),
        ENCODER_D,
        ENCODER_HEIGHT,
    )

    result.append(
        _part(
            "absolute_encoder",
            "Absolute steering encoder envelope",
            encoder,
            "bought",
            mass=ENCODER_MASS,
            note=(
                "Absolute output-angle feedback. Mechanical coupling "
                "and cable routing require supplier selection."
            ),
        )
    )

    return result


def _stop_parts() -> list[Part]:
    result: list[Part] = []

    # Stops are arranged around the kingpin below the bearing housing.
    # The fixed blocks are separated by twice the stop angle.
    # Their exact contact geometry requires a matching rotating lug.
    for side, angle in (
        ("negative", -HARD_STOP_LIMIT),
        ("positive", HARD_STOP_LIMIT),
    ):
        radians = math.radians(angle)
        x = STEER_X + STOP_RADIUS * math.cos(radians)
        y = STEER_Y + STOP_RADIUS * math.sin(radians)

        stop = cylinder(
            "z",
            (x, y, STOP_Z),
            STOP_BLOCK_D,
            STOP_BLOCK_HEIGHT,
        )

        result.append(
            _part(
                f"stop_{side}",
                f"Steering hard stop {side}",
                stop,
                "machined",
                note=(
                    "Nominal +/-47 degree stop location. "
                    "Contact faces must be verified against the "
                    "rotating fork lug through the complete sweep."
                ),
            )
        )

    lug = box(
        STEER_X + KINGPIN_R - 1.0,
        STEER_X + STOP_RADIUS,
        -4.0,
        4.0,
        STOP_Z - STOP_BLOCK_HEIGHT / 2,
        STOP_Z + STOP_BLOCK_HEIGHT / 2,
    )

    result.append(
        _part(
            "rotating_stop_lug",
            "Kingpin rotating stop lug",
            lug,
            "machined",
            note="Rotates with the kingpin; nominal stop contact geometry.",
            touches=("fork",),
        )
    )

    return result


def parts() -> list[Part]:
    """Return the steering housing assembly in HOUSING coordinates."""
    return (
        _housing_weldment()
        + _clevis_parts()
        + _steering_parts()
        + _motor_parts()
        + _stop_parts()
    )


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


def _assert_valid(parts_list: list[Part]) -> None:
    ids: set[str] = set()

    for part in parts_list:
        assert part.id.startswith(PREFIX + "_"), part.id
        assert part.id not in ids, f"Duplicate part ID: {part.id}"
        ids.add(part.id)

        assert part.group == GROUP, part.id

        solids = part.solid.solids().vals()
        assert len(solids) == 1, (
            f"{part.id}: expected one solid, got {len(solids)}"
        )

        solid = solids[0]
        assert solid.isValid(), f"{part.id}: invalid solid"
        assert solid.Volume() > EPS, f"{part.id}: zero volume"
        assert math.isfinite(part.kg), f"{part.id}: invalid mass"
        assert part.kg > 0.0, f"{part.id}: nonpositive mass"

        bounds = _bounds(part)
        assert all(math.isfinite(v) for v in bounds), part.id


def _assert_interfaces(parts_list: list[Part]) -> None:
    by_id = {p.id: p for p in parts_list}

    assert UPPER_PIVOT_Z - LOWER_PIVOT_Z == 110.0
    assert STEER_X - PIVOT_X == 60.0
    assert WHEEL_Z == -265.0
    assert PIVOT_PIN_D == 16.0
    assert BUSHING_LENGTH == 90.0
    assert KINGPIN_D == 40.0
    assert BEARING_TYPE == "32008"
    assert BEARING_Z == (-25.0, 95.0)
    assert STEER_LIMIT == 45.0
    assert HARD_STOP_LIMIT == 47.0

    for level, z in (
        ("lower", LOWER_PIVOT_Z),
        ("upper", UPPER_PIVOT_Z),
    ):
        bush = by_id[f"{PREFIX}_{level}_bushing"]
        bb = bush.solid.val().BoundingBox()

        assert abs(bb.ymin + 45.0) < EPS
        assert abs(bb.ymax - 45.0) < EPS
        assert abs((bb.zmin + bb.zmax) / 2.0 - z) < EPS

        pin = by_id[f"{PREFIX}_{level}_pin"]
        pb = pin.solid.val().BoundingBox()

        assert abs((pb.xmin + pb.xmax) / 2.0) < EPS
        assert abs((pb.zmin + pb.zmax) / 2.0 - z) < EPS

    for index, z in enumerate(BEARING_Z):
        bearing = by_id[f"{PREFIX}_bearing_32008_{index}"]
        bb = bearing.solid.val().BoundingBox()

        assert abs(bb.xmin - (STEER_X - BEARING_OD / 2)) < EPS
        assert abs(bb.xmax - (STEER_X + BEARING_OD / 2)) < EPS
        assert abs((bb.zmin + bb.zmax) / 2.0 - z) < EPS


def _assert_envelopes(parts_list: list[Part]) -> None:
    """Check housing limits and known neighbouring BODY envelopes.

    The pivot-tower comparison is performed at the arm's q=0 pose,
    where HOUSING origin is BODY (380, 340, 0). The body tower
    is therefore well behind the steering housing.

    These checks are packaging checks, not full motion collision
    analysis.
    """
    by_id = {p.id: p for p in parts_list}

    structural_suffixes = (
        "wall_left",
        "wall_right",
        "wall_front",
        "wall_rear",
        "bottom_plate",
        "top_plate",
        "bearing_seat_0",
        "bearing_seat_1",
    )

    for suffix in structural_suffixes:
        bb = by_id[f"{PREFIX}_{suffix}"].solid.val().BoundingBox()
        assert bb.zmin >= HOUSING_Z_MIN - EPS, suffix
        assert bb.zmax <= HOUSING_Z_MAX + EPS, suffix
        assert bb.xmin >= BOX_X0 - EPS, suffix
        assert bb.xmax <= BOX_X1 + EPS, suffix
        assert bb.ymin >= BOX_Y0 - EPS, suffix
        assert bb.ymax <= BOX_Y1 + EPS, suffix

    motor = by_id[f"{PREFIX}_steering_motor"]
    mb = motor.solid.val().BoundingBox()

    assert abs(mb.xlen - MOTOR_D) < EPS
    assert abs(mb.ylen - MOTOR_D) < EPS
    assert abs(mb.zlen - MOTOR_LENGTH) < EPS
    assert abs(mb.zmin - MOTOR_Z0) < EPS
    assert abs(mb.zmax - MOTOR_Z1) < EPS

    # The motor is above the housing, not within its -30..130 box.
    assert mb.zmin >= HOUSING_Z_MAX

    # Check clearance to the pivot tower at q=0.
    # HOUSING origin = BODY (30+350, 340, 0).
    housing_body_x = 380.0

    for part in parts_list:
        bb = part.solid.val().BoundingBox()

        body_xmin = bb.xmin + housing_body_x

        assert body_xmin > PIVOT_TOWER_X_LIMIT, (
            f"{part.id}: intersects pivot-tower X envelope at q=0"
        )

    # The low steering keep-free cylinder is centred on the steering
    # axis. No fixed housing component may intrude below z=-45.
    # Rotating kingpin/flange and stop lug are intentional exceptions.
    allowed_low = {
        f"{PREFIX}_kingpin",
        f"{PREFIX}_rotating_stop_lug",
    }

    for part in parts_list:
        bb = part.solid.val().BoundingBox()

        if bb.zmin >= KEEP_FREE_Z_MAX - EPS:
            continue

        assert part.id in allowed_low, (
            f"{part.id}: fixed component enters low steering clearance"
        )

    # Ensure the two bearing centres remain inside the housing height.
    for z in BEARING_Z:
        assert z - BEARING_WIDTH / 2 >= HOUSING_Z_MIN
        assert z + BEARING_WIDTH / 2 <= HOUSING_Z_MAX


if __name__ == "__main__":
    assembly = parts()

    _assert_valid(assembly)
    _assert_interfaces(assembly)
    _assert_envelopes(assembly)

    total_mass = 0.0

    for part in assembly:
        bb = part.solid.val().BoundingBox()
        total_mass += part.kg

        print(
            f"{part.id:48s} "
            f"{part.kg:7.3f} kg  "
            f"X[{bb.xmin:8.2f},{bb.xmax:8.2f}] "
            f"Y[{bb.ymin:8.2f},{bb.ymax:8.2f}] "
            f"Z[{bb.zmin:8.2f},{bb.zmax:8.2f}]"
        )

    print()
    print(f"Parts: {len(assembly)}")
    print(f"Total nominal mass: {total_mass:.3f} kg")
    print("Geometry and nominal interface checks passed.")
    print(
        "Packaging conflicts requiring integration review: "
        "the 140 mm steering motor extends above the housing "
        "z=130 limit; rotating parts need the STEER group; "
        "bearing preload, motor coupling and hard-stop contact "
        "require detailed design."
    )
