"""Lower control arm, torque shaft and spring lever.

Frame: LOWER_ARM, origin at P1.
Axes: x forward along the arm, y left, z up.

The front-left module is modelled. The rear module uses lever_up=True.

Frozen interfaces:
    Arm pivot separation: 350 mm
    Arm width: 100 mm, y = -50..50
    Main members: 30x30x2 mm welded steel tubes
    Outer pin: 16 mm
    Torque shaft: 40x4 mm steel tube
    Torque shaft BODY y: 20..390
    Lever radius: 120 mm
    Lever plane BODY y: 40
    Lever plates: 8 mm steel
    Coilover pin: M10
"""

from __future__ import annotations

import math

import cadquery as cq

try:
    from .common import Part, box, cylinder, drill, square_tube
except ImportError:
    from common import Part, box, cylinder, drill, square_tube


ARM_LENGTH = 350.0
ARM_HALF_WIDTH = 50.0

SIDE_SIZE = 30.0
SIDE_WALL = 2.0
SIDE_Y = (-35.0, 35.0)

CROSS_SIZE = 20.0
CROSS_WALL = 2.0
CROSS_X = (85.0, 265.0)

BOTTOM_PLATE_THICKNESS = 3.0
BOTTOM_PLATE_X = (55.0, 145.0)
BOTTOM_PLATE_Y = (-48.0, 48.0)

OUTER_PIN_DIAMETER = 16.0
OUTER_EYE_OD = 28.0
OUTER_EYE_LENGTH = 30.0
OUTER_EYE_X = ARM_LENGTH

BUSHING_OD = 20.0
BUSHING_ID = 16.0
BUSHING_LENGTH = 28.0
BRONZE_DENSITY = 8.8e-6

SHAFT_OD = 40.0
SHAFT_WALL = 4.0
SHAFT_ID = SHAFT_OD - 2.0 * SHAFT_WALL

PIVOT_BODY_Y = 340.0
SHAFT_BODY_Y_MIN = 20.0
SHAFT_BODY_Y_MAX = 390.0

SHAFT_Y_MIN = SHAFT_BODY_Y_MIN - PIVOT_BODY_Y
SHAFT_Y_MAX = SHAFT_BODY_Y_MAX - PIVOT_BODY_Y
SHAFT_LENGTH = SHAFT_Y_MAX - SHAFT_Y_MIN

LEVER_BODY_Y = 40.0
LEVER_Y = LEVER_BODY_Y - PIVOT_BODY_Y
LEVER_RADIUS = 120.0
LEVER_PLATE_THICKNESS = 8.0
LEVER_PLATE_Y = (LEVER_Y - 13.0, LEVER_Y + 5.0)
LEVER_WIDTH = 32.0

LEVER_PIN_DIAMETER = 10.0
LEVER_PIN_CLEARANCE = 10.5
LEVER_END_RADIUS = 16.0
LEVER_ROOT_RADIUS = 24.0

SHAFT_KEY_WIDTH = 12.0
SHAFT_KEY_DEPTH = 3.0
SHAFT_KEY_LENGTH = 42.0

CLAMP_X = 0.0
CLAMP_Y = (-35.0, 35.0)
CLAMP_OD = 58.0
CLAMP_LENGTH = 24.0
CLAMP_BOLT_DIAMETER = 8.5

ARM_ENVELOPE_X = (-30.0, 365.0)
ARM_ENVELOPE_Y = (-50.0, 50.0)
ARM_ENVELOPE_Z = (-30.0, 30.0)

UNDERBODY_X_THRESHOLD = 150.0
UNDERBODY_Z_MIN = -20.0

TOL = 1e-5


def _tube_y(
    x: float,
    y0: float,
    y1: float,
    z: float,
    outside: float,
    wall: float,
) -> cq.Workplane:
    """Hollow square tube parallel to y."""
    outer = box(
        x - outside / 2,
        x + outside / 2,
        y0,
        y1,
        z - outside / 2,
        z + outside / 2,
    )
    inner = box(
        x - outside / 2 + wall,
        x + outside / 2 - wall,
        y0 - 1,
        y1 + 1,
        z - outside / 2 + wall,
        z + outside / 2 - wall,
    )
    return outer.cut(inner)


def _round_tube_y(
    x: float,
    y: float,
    z: float,
    od: float,
    bore: float,
    length: float,
) -> cq.Workplane:
    return cylinder("y", (x, y, z), od, length).cut(
        cylinder("y", (x, y, z), bore, length + 2.0)
    )


def _lever_plate(
    y: float,
    lever_up: bool,
) -> cq.Workplane:
    """One profiled lever plate in the x-z plane."""
    direction = 1.0 if lever_up else -1.0

    root = cylinder(
        "y",
        (0.0, y, 0.0),
        2.0 * LEVER_ROOT_RADIUS,
        LEVER_PLATE_THICKNESS,
    )

    web = box(
        -LEVER_WIDTH / 2,
        LEVER_WIDTH / 2,
        y - LEVER_PLATE_THICKNESS / 2,
        y + LEVER_PLATE_THICKNESS / 2,
        min(0.0, direction * LEVER_RADIUS),
        max(0.0, direction * LEVER_RADIUS),
    )

    end = cylinder(
        "y",
        (0.0, y, direction * LEVER_RADIUS),
        2.0 * LEVER_END_RADIUS,
        LEVER_PLATE_THICKNESS,
    )

    plate = root.union(web).union(end)

    plate = plate.cut(
        cylinder(
            "y",
            (0.0, y, 0.0),
            SHAFT_OD,
            LEVER_PLATE_THICKNESS + 2.0,
        )
    )

    plate = plate.cut(
        cylinder(
            "y",
            (0.0, y, direction * LEVER_RADIUS),
            LEVER_PIN_CLEARANCE,
            LEVER_PLATE_THICKNESS + 2.0,
        )
    )

    return plate


def _part(
    identifier: str,
    name: str,
    solid: cq.Workplane,
    process: str,
    *,
    material: str = "steel",
    thickness: float | None = None,
    length: float | None = None,
    mass: float | None = None,
    weldment: str | None = None,
    note: str = "",
    touches: tuple[str, ...] = (),
) -> Part:
    return Part(
        id=f"lower_arm_{identifier}",
        name=name,
        group="lower_arm",
        solid=solid,
        process=process,
        material=material,
        thickness=thickness,
        length=length,
        mass=mass,
        weldment=weldment,
        note=note,
        touches=touches,
    )


def parts(lever_up: bool = False) -> list[Part]:
    """Return the front-left lower-arm assembly in LOWER_ARM coordinates.

    lever_up=False: front spring lever, pointing down at q=0.
    lever_up=True: rear spring lever, pointing up at q=0.

    The torque shaft and lever rotate with the lower arm.
    """
    result: list[Part] = []
    weldment = "lower_arm_weldment"

    # Main side members: two longitudinal 30x30x2 steel tubes.
    for index, y in enumerate(SIDE_Y):
        member = square_tube(
            "x",
            (30.0, y, 0.0),
            290.0,
            SIDE_SIZE,
            SIDE_WALL,
        )

        result.append(
            _part(
                f"side_tube_{index + 1}",
                f"Lower arm longitudinal tube {index + 1}",
                member,
                "tube",
                thickness=SIDE_WALL,
                length=290.0,
                weldment=weldment,
                touches=(
                    "lower_arm_cross_tube_1",
                    "lower_arm_cross_tube_2",
                ),
            )
        )

    # Cross tubes span the space between the two side members.
    for index, x in enumerate(CROSS_X):
        member = _tube_y(
            x,
            -20.0,
            20.0,
            0.0,
            CROSS_SIZE,
            CROSS_WALL,
        )

        result.append(
            _part(
                f"cross_tube_{index + 1}",
                f"Lower arm transverse tube {index + 1}",
                member,
                "tube",
                thickness=CROSS_WALL,
                length=40.0,
                weldment=weldment,
                touches=(
                    "lower_arm_side_tube_1",
                    "lower_arm_side_tube_2",
                ),
            )
        )

    # Bottom sheet is confined to the inner section of the arm.
    # It must not violate the z >= -20 requirement for x > 150.
    bottom = box(
        BOTTOM_PLATE_X[0],
        BOTTOM_PLATE_X[1],
        BOTTOM_PLATE_Y[0],
        BOTTOM_PLATE_Y[1],
        -18.0,
        -18.0 + BOTTOM_PLATE_THICKNESS,
    )

    result.append(
        _part(
            "bottom_plate",
            "Lower arm bottom reinforcement plate",
            bottom,
            "laser",
            thickness=BOTTOM_PLATE_THICKNESS,
            weldment=weldment,
            touches=(
                "lower_arm_side_tube_1",
                "lower_arm_side_tube_2",
            ),
        )
    )

    # Outer pivot eyes are coaxial with the y-axis at x=350.
    for index, y in enumerate(SIDE_Y):
        eye = _round_tube_y(
            OUTER_EYE_X,
            y,
            0.0,
            OUTER_EYE_OD,
            BUSHING_OD,
            OUTER_EYE_LENGTH,
        )

        result.append(
            _part(
                f"outer_eye_{index + 1}",
                f"Outer pivot eye {index + 1}",
                eye,
                "machined",
                length=OUTER_EYE_LENGTH,
                weldment=weldment,
                touches=(f"lower_arm_bushing_{index + 1}",),
            )
        )

        bushing = _round_tube_y(
            OUTER_EYE_X,
            y,
            0.0,
            BUSHING_OD,
            BUSHING_ID,
            BUSHING_LENGTH,
        )

        bushing_mass = bushing.val().Volume() * BRONZE_DENSITY

        result.append(
            _part(
                f"bushing_{index + 1}",
                f"Bronze outer pivot bushing {index + 1}",
                bushing,
                "bought",
                material="steel",
                length=BUSHING_LENGTH,
                mass=bushing_mass,
                note=(
                    "Bronze plain bushing, 20 mm OD, "
                    "16 mm ID, 28 mm long."
                ),
                touches=(f"lower_arm_outer_eye_{index + 1}",),
            )
        )

    # The 40x4 shaft occupies BODY y=20..390.
    # In LOWER_ARM coordinates that is y=-320..50.
    shaft = _round_tube_y(
        0.0,
        (SHAFT_Y_MIN + SHAFT_Y_MAX) / 2.0,
        0.0,
        SHAFT_OD,
        SHAFT_ID,
        SHAFT_LENGTH,
    )

    result.append(
        _part(
            "torque_shaft",
            "40x4 steel torque shaft",
            shaft,
            "tube",
            thickness=SHAFT_WALL,
            length=SHAFT_LENGTH,
            note=(
                "Coaxial with P1; runs from BODY y=20 to y=390. "
                "Keyed connections require detailed shaft/hub design."
            ),
            touches=(
                "lower_arm_inner_clamp_1",
                "lower_arm_inner_clamp_2",
                "lower_arm_lever_plate_1",
                "lower_arm_lever_plate_2",
            ),
        )
    )

    # Clamp collars at the two longitudinal arm roots.
    for index, y in enumerate(CLAMP_Y):
        clamp = _round_tube_y(
            CLAMP_X,
            y,
            0.0,
            CLAMP_OD,
            SHAFT_OD,
            CLAMP_LENGTH,
        )

        # Radial clamp bolt holes, aligned with x.
        clamp = drill(
            clamp,
            "x",
            [(0.0, y, 0.0)],
            CLAMP_BOLT_DIAMETER,
            CLAMP_OD + 2.0,
        )

        result.append(
            _part(
                f"inner_clamp_{index + 1}",
                f"Inner torque-shaft clamp {index + 1}",
                clamp,
                "machined",
                length=CLAMP_LENGTH,
                weldment=weldment,
                note=(
                    "Split-clamp concept. Positive torque transfer "
                    "requires a manufactured key and clamp fasteners."
                ),
                touches=(
                    "lower_arm_torque_shaft",
                    f"lower_arm_side_tube_{index + 1}",
                ),
            )
        )

    # Twin 8 mm spring-lever plates.
    for index, y in enumerate(LEVER_PLATE_Y):
        plate = _lever_plate(y, lever_up)

        result.append(
            _part(
                f"lever_plate_{index + 1}",
                f"Spring lever side plate {index + 1}",
                plate,
                "laser",
                thickness=LEVER_PLATE_THICKNESS,
                weldment="lower_arm_spring_lever",
                note=(
                    f"120 mm lever radius; "
                    f"{'rear/up' if lever_up else 'front/down'} orientation."
                ),
                touches=("lower_arm_torque_shaft",),
            )
        )

    # M10 eye pin joins the two lever plates.
    lever_end_z = LEVER_RADIUS if lever_up else -LEVER_RADIUS

    pin = cylinder(
        "y",
        (0.0, LEVER_Y, lever_end_z),
        LEVER_PIN_DIAMETER,
        34.0,
    )

    result.append(
        _part(
            "lever_eye_pin",
            "M10 spring lever eye pin envelope",
            pin,
            "bought",
            mass=0.025,
            note=(
                "Simplified M10 pin envelope. "
                "Coilover eye is centred on BODY y=40."
            ),
            touches=(
                "lower_arm_lever_plate_1",
                "lower_arm_lever_plate_2",
                "coilover",
            ),
        )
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


def _valid_single_solid(part: Part) -> None:
    shape = part.solid.val()
    solids = part.solid.solids().vals()

    assert shape.isValid(), f"{part.id}: invalid geometry"
    assert len(solids) == 1, (
        f"{part.id}: expected one solid, found {len(solids)}"
    )
    assert shape.Volume() > 0.0, f"{part.id}: zero volume"
    assert math.isfinite(part.kg) and part.kg > 0.0, (
        f"{part.id}: invalid mass"
    )


def _assert_arm_envelope(items: list[Part]) -> None:
    """Check arm-only components against the frozen 100 mm envelope."""
    for part in items:
        if part.id in {
            "lower_arm_torque_shaft",
            "lower_arm_lever_plate_1",
            "lower_arm_lever_plate_2",
            "lower_arm_lever_eye_pin",
        }:
            continue

        xmin, xmax, ymin, ymax, zmin, zmax = _bounds(part)

        assert xmin >= ARM_ENVELOPE_X[0] - TOL, part.id
        assert xmax <= ARM_ENVELOPE_X[1] + TOL, part.id
        assert ymin >= ARM_ENVELOPE_Y[0] - TOL, part.id
        assert ymax <= ARM_ENVELOPE_Y[1] + TOL, part.id
        assert zmin >= ARM_ENVELOPE_Z[0] - TOL, part.id
        assert zmax <= ARM_ENVELOPE_Z[1] + TOL, part.id

        if xmax > UNDERBODY_X_THRESHOLD:
            assert zmin >= UNDERBODY_Z_MIN - TOL, (
                f"{part.id}: underside below z=-20 at x>150"
            )


def _assert_interfaces(items: list[Part], lever_up: bool) -> None:
    by_id = {part.id: part for part in items}

    shaft = by_id["lower_arm_torque_shaft"]
    xmin, xmax, ymin, ymax, zmin, zmax = _bounds(shaft)

    assert abs(ymin - SHAFT_Y_MIN) < TOL
    assert abs(ymax - SHAFT_Y_MAX) < TOL
    assert abs(xmin + SHAFT_OD / 2) < TOL
    assert abs(xmax - SHAFT_OD / 2) < TOL

    assert abs(ymin + PIVOT_BODY_Y - SHAFT_BODY_Y_MIN) < TOL
    assert abs(ymax + PIVOT_BODY_Y - SHAFT_BODY_Y_MAX) < TOL

    pin = by_id["lower_arm_lever_eye_pin"]
    pb = pin.solid.val().Center()

    expected_z = LEVER_RADIUS if lever_up else -LEVER_RADIUS

    assert abs(pb.x) < TOL
    assert abs(pb.y - LEVER_Y) < TOL
    assert abs(pb.z - expected_z) < TOL
    assert abs(pb.y + PIVOT_BODY_Y - LEVER_BODY_Y) < TOL

    for index in (1, 2):
        eye = by_id[f"lower_arm_outer_eye_{index}"]
        centre = eye.solid.val().Center()

        assert abs(centre.x - ARM_LENGTH) < TOL
        assert abs(centre.z) < TOL
        assert abs(centre.y - SIDE_Y[index - 1]) < TOL


def _assert_neighbour_clearances(items: list[Part]) -> None:
    """Check nominal q=0 placement against named BODY envelopes.

    Rotated travel clearance and structural adequacy require separate
    assembly-level validation.
    """
    by_id = {part.id: part for part in items}

    # The arm runs outward from the pivot tower. Its x>150 region
    # must remain above z=-20, preserving the specified underside.
    for part in items:
        if part.id.startswith((
            "lower_arm_side_tube",
            "lower_arm_cross_tube",
            "lower_arm_outer_eye",
            "lower_arm_bushing",
        )):
            xmin, xmax, _, _, zmin, _ = _bounds(part)
            if xmax > 150.0:
                assert zmin >= -20.0 - TOL, part.id

    # The shaft must not enter the battery-pod envelope:
    # BODY |x|<=150, y=155..280, z=-194..-25.
    shaft = by_id["lower_arm_torque_shaft"]
    _, _, _, _, shaft_zmin, _ = _bounds(shaft)
    assert shaft_zmin > -25.0, (
        "Torque shaft overlaps the battery-pod vertical envelope"
    )

    # The spring lever belongs to the central tunnel lane,
    # at BODY y=40, rather than the battery-pod lanes.
    for index in (1, 2):
        plate = by_id[f"lower_arm_lever_plate_{index}"]
        _, _, ymin, ymax, _, _ = _bounds(plate)

        body_ymin = ymin + PIVOT_BODY_Y
        body_ymax = ymax + PIVOT_BODY_Y

        assert body_ymin > -150.0
        assert body_ymax < 150.0
        assert body_ymax < 155.0

    # Steering free-space begins at BODY x=370.
    # At q=0 the arm's outer eye is at BODY x=380,
    # but remains well above the protected lower cylinder.
    for index in (1, 2):
        eye = by_id[f"lower_arm_outer_eye_{index}"]
        _, _, _, _, zmin, _ = _bounds(eye)
        assert zmin > -45.0, (
            f"{eye.id}: intrudes into lower steering keep-free region"
        )


def _self_check() -> None:
    for lever_up in (False, True):
        configuration = "rear" if lever_up else "front"
        items = parts(lever_up=lever_up)

        print(f"\nLOWER ARM — {configuration.upper()}")
        print("-" * 100)

        identifiers = [part.id for part in items]
        assert len(identifiers) == len(set(identifiers)), (
            "Duplicate part identifiers"
        )

        for part in items:
            _valid_single_solid(part)

            xmin, xmax, ymin, ymax, zmin, zmax = _bounds(part)

            print(
                f"{part.id:35s} "
                f"{part.kg:8.4f} kg  "
                f"x=[{xmin:8.2f},{xmax:8.2f}]  "
                f"y=[{ymin:8.2f},{ymax:8.2f}]  "
                f"z=[{zmin:8.2f},{zmax:8.2f}]"
            )

        _assert_arm_envelope(items)
        _assert_interfaces(items, lever_up)
        _assert_neighbour_clearances(items)

        total_mass = sum(part.kg for part in items)
        print(f"\nTotal mass ({configuration}): {total_mass:.3f} kg")
        print("Nominal interface and envelope checks passed.")


if __name__ == "__main__":
    _self_check()
