"""Payload deck, support profiles and rubber isolation mounts in BODY frame.

All dimensions are millimetres.
"""

import math

import cadquery as cq

from .common import Part, box, cylinder, drill

PREFIX = "payload_deck"
GROUP = "body"

# Payload deck interface
DECK_LENGTH = 560.0
DECK_WIDTH = 300.0
DECK_TOP = 175.0
PLATE_THICKNESS = 5.0
DECK_BOTTOM = DECK_TOP - PLATE_THICKNESS

# Aluminium support profiles
PROFILE_SIZE = 40.0
PROFILE_MASS_PER_MM = 1.6e-3
PROFILE_BOTTOM = 125.0
PROFILE_TOP = 165.0
PROFILE_LONGITUDINAL_Y = (-105.0, 105.0)
PROFILE_CROSS_X = (-200.0, 200.0)
PROFILE_CROSS_LENGTH = 250.0

# M8 mounting grid
GRID_PITCH = 80.0
GRID_HOLE_DIAMETER = 8.5
GRID_X = (-240.0, -160.0, -80.0, 0.0, 80.0, 160.0, 240.0)
GRID_Y = (-120.0, -40.0, 40.0, 120.0)

# Future arm mast mounting interface
MAST_BOLT_CIRCLE_DIAMETER = 200.0
MAST_HOLE_DIAMETER = 8.5
MAST_BOLT_COUNT = 8

# Six rubber isolation mounts
MOUNT_X = (-220.0, 0.0, 220.0)
MOUNT_Y = (-105.0, 105.0)
MOUNT_DIAMETER = 20.0
MOUNT_HEIGHT = 5.0
MOUNT_BOTTOM = 165.0
MOUNT_MASS = 0.055

# Frozen neighbouring envelopes
TUNNEL_X_LIMIT = 300.0
TUNNEL_Z_MIN = -194.0
TUNNEL_Z_MAX = 165.0

TOWER_X_LIMIT = 75.0
TOWER_Y_INNER = 150.0
TOWER_Y_OUTER = 402.0
TOWER_Z_MIN = -30.0
TOWER_Z_MAX = 150.0

BATTERY_X_LIMIT = 150.0
BATTERY_Y_INNER = 155.0
BATTERY_Y_OUTER = 280.0
BATTERY_Z_MIN = -194.0
BATTERY_Z_MAX = -35.0

ELECTRONICS_X_MIN = -290.0
ELECTRONICS_X_MAX = -135.0
ELECTRONICS_Y_LIMIT = 120.0
ELECTRONICS_Z_MIN = -185.0
ELECTRONICS_Z_MAX = -40.0

STEERING_AXIS_X = (-370.0, 370.0)
STEERING_AXIS_Y = (-340.0, 340.0)
STEERING_KEEP_OUT_RADIUS = 225.0
STEERING_KEEP_OUT_Z_TOP = -45.0

TOL = 1e-5


def _part(
    suffix: str,
    name: str,
    solid: cq.Workplane,
    process: str,
    material: str = "aluminium",
    **kwargs,
) -> Part:
    return Part(
        id=f"{PREFIX}_{suffix}",
        name=name,
        group=GROUP,
        solid=solid,
        process=process,
        material=material,
        **kwargs,
    )


def _plate() -> cq.Workplane:
    """5 mm aluminium plate with the complete M8 and mast hole patterns."""
    solid = box(
        -DECK_LENGTH / 2.0,
        DECK_LENGTH / 2.0,
        -DECK_WIDTH / 2.0,
        DECK_WIDTH / 2.0,
        DECK_BOTTOM,
        DECK_TOP,
    )

    grid_points = [
        (x, y, (DECK_BOTTOM + DECK_TOP) / 2.0)
        for x in GRID_X
        for y in GRID_Y
    ]

    solid = drill(
        solid,
        "z",
        grid_points,
        GRID_HOLE_DIAMETER,
        PLATE_THICKNESS + 2.0,
    )

    radius = MAST_BOLT_CIRCLE_DIAMETER / 2.0

    mast_points = [
        (
            radius * math.cos(2.0 * math.pi * i / MAST_BOLT_COUNT),
            radius * math.sin(2.0 * math.pi * i / MAST_BOLT_COUNT),
            (DECK_BOTTOM + DECK_TOP) / 2.0,
        )
        for i in range(MAST_BOLT_COUNT)
    ]

    solid = drill(
        solid,
        "z",
        mast_points,
        MAST_HOLE_DIAMETER,
        PLATE_THICKNESS + 2.0,
    )

    return solid


def _longitudinal_profile(y: float) -> cq.Workplane:
    """Full-length 40 x 40 aluminium support extrusion."""
    return box(
        -DECK_LENGTH / 2.0,
        DECK_LENGTH / 2.0,
        y - PROFILE_SIZE / 2.0,
        y + PROFILE_SIZE / 2.0,
        PROFILE_BOTTOM,
        PROFILE_TOP,
    )


def _cross_profile(x: float) -> cq.Workplane:
    """Transverse 40 x 40 aluminium support extrusion."""
    return box(
        x - PROFILE_SIZE / 2.0,
        x + PROFILE_SIZE / 2.0,
        -PROFILE_CROSS_LENGTH / 2.0,
        PROFILE_CROSS_LENGTH / 2.0,
        PROFILE_BOTTOM,
        PROFILE_TOP,
    )


def _rubber_mount(x: float, y: float) -> cq.Workplane:
    """Cylindrical rubber isolation mount between profile and deck."""
    return cylinder(
        "z",
        (x, y, MOUNT_BOTTOM + MOUNT_HEIGHT / 2.0),
        MOUNT_DIAMETER,
        MOUNT_HEIGHT,
    )


def parts() -> list[Part]:
    result = [
        _part(
            "plate",
            "Payload deck, 5 mm aluminium plate",
            _plate(),
            "laser",
            thickness=PLATE_THICKNESS,
            note=(
                "560 x 300 mm; top z=175 mm. "
                "M8 clearance grid at 80 mm pitch. "
                "Eight M8 clearance holes on 200 mm mast bolt circle. "
                "Fruit storage is excluded and designed separately."
            ),
        )
    ]

    for i, y in enumerate(PROFILE_LONGITUDINAL_Y, start=1):
        result.append(
            _part(
                f"long_profile_{i}",
                "40 x 40 aluminium longitudinal support profile",
                _longitudinal_profile(y),
                "profile",
                length=DECK_LENGTH,
                mass=DECK_LENGTH * PROFILE_MASS_PER_MM,
                note=(
                    "Simplified extrusion envelope with catalogue mass. "
                    "Runs longitudinally beneath the payload plate."
                ),
            )
        )

    for i, x in enumerate(PROFILE_CROSS_X, start=1):
        result.append(
            _part(
                f"cross_profile_{i}",
                "40 x 40 aluminium transverse support profile",
                _cross_profile(x),
                "profile",
                length=PROFILE_CROSS_LENGTH,
                mass=PROFILE_CROSS_LENGTH * PROFILE_MASS_PER_MM,
                note=(
                    "Simplified extrusion envelope with catalogue mass. "
                    "Located within the central tunnel envelope."
                ),
            )
        )

    for i, x in enumerate(MOUNT_X, start=1):
        for j, y in enumerate(MOUNT_Y, start=1):
            result.append(
                _part(
                    f"rubber_mount_{i}_{j}",
                    "Rubber deck isolation mount",
                    _rubber_mount(x, y),
                    "bought",
                    material="tpu",
                    mass=MOUNT_MASS,
                    note=(
                        "Six mounting positions. "
                        "Simplified purchased envelope; "
                        "actual compression rating and fasteners "
                        "require component selection."
                    ),
                )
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


def _overlap(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
) -> bool:
    return (
        min(a[1], b[1]) - max(a[0], b[0]) > TOL
        and min(a[3], b[3]) - max(a[2], b[2]) > TOL
        and min(a[5], b[5]) - max(a[4], b[4]) > TOL
    )


def _check_tunnel_profile(part: Part) -> None:
    """Check the local stepped tunnel envelope for support profiles."""
    xmin, xmax, ymin, ymax, zmin, zmax = _bounds(part)

    if (
        xmin < -TUNNEL_X_LIMIT - TOL
        or xmax > TUNNEL_X_LIMIT + TOL
        or zmin < TUNNEL_Z_MIN - TOL
        or zmax > TUNNEL_Z_MAX + TOL
    ):
        raise AssertionError(
            f"{part.id}: outside tunnel frame envelope"
        )

    intervals = (
        (max(abs(xmin), abs(xmax)), ymin, ymax),
    )

    for maximum_abs_x, y0, y1 in intervals:
        if maximum_abs_x > 230.0 + TOL:
            if y0 < -125.0 - TOL or y1 > 125.0 + TOL:
                raise AssertionError(
                    f"{part.id}: violates stepped tunnel envelope "
                    "for 230 < |x| <= 300"
                )
        elif y0 < -150.0 - TOL or y1 > 150.0 + TOL:
            raise AssertionError(
                f"{part.id}: exceeds central tunnel width"
            )


def _check_neighbours(part: Part) -> None:
    """Check deck components against frozen chassis neighbours."""
    bounds = _bounds(part)

    battery_left = (
        -BATTERY_X_LIMIT,
        BATTERY_X_LIMIT,
        BATTERY_Y_INNER,
        BATTERY_Y_OUTER,
        BATTERY_Z_MIN,
        BATTERY_Z_MAX,
    )

    battery_right = (
        -BATTERY_X_LIMIT,
        BATTERY_X_LIMIT,
        -BATTERY_Y_OUTER,
        -BATTERY_Y_INNER,
        BATTERY_Z_MIN,
        BATTERY_Z_MAX,
    )

    electronics = (
        ELECTRONICS_X_MIN,
        ELECTRONICS_X_MAX,
        -ELECTRONICS_Y_LIMIT,
        ELECTRONICS_Y_LIMIT,
        ELECTRONICS_Z_MIN,
        ELECTRONICS_Z_MAX,
    )

    tower_left = (
        -TOWER_X_LIMIT,
        TOWER_X_LIMIT,
        TOWER_Y_INNER,
        TOWER_Y_OUTER,
        TOWER_Z_MIN,
        TOWER_Z_MAX,
    )

    tower_right = (
        -TOWER_X_LIMIT,
        TOWER_X_LIMIT,
        -TOWER_Y_OUTER,
        -TOWER_Y_INNER,
        TOWER_Z_MIN,
        TOWER_Z_MAX,
    )

    for name, neighbour in (
        ("left battery pod", battery_left),
        ("right battery pod", battery_right),
        ("electronics bay", electronics),
        ("left pivot tower", tower_left),
        ("right pivot tower", tower_right),
    ):
        if _overlap(bounds, neighbour):
            raise AssertionError(
                f"{part.id}: overlaps {name}"
            )

    if bounds[4] < STEERING_KEEP_OUT_Z_TOP - TOL:
        for x in STEERING_AXIS_X:
            for y in STEERING_AXIS_Y:
                dx = max(bounds[0] - x, 0.0, x - bounds[1])
                dy = max(bounds[2] - y, 0.0, y - bounds[3])

                if math.hypot(dx, dy) < STEERING_KEEP_OUT_RADIUS - TOL:
                    raise AssertionError(
                        f"{part.id}: enters steering keep-out cylinder"
                    )


def _self_check() -> None:
    all_parts = parts()
    identifiers = set()

    for part in all_parts:
        if part.id in identifiers:
            raise AssertionError(f"Duplicate part ID: {part.id}")

        identifiers.add(part.id)

        solids = part.solid.solids().vals()

        if len(solids) != 1:
            raise AssertionError(
                f"{part.id}: expected one solid, found {len(solids)}"
            )

        solid = solids[0]

        if not solid.isValid():
            raise AssertionError(f"{part.id}: invalid solid")

        if solid.Volume() <= 0.0:
            raise AssertionError(
                f"{part.id}: non-positive solid volume"
            )

        if part.group != GROUP:
            raise AssertionError(
                f"{part.id}: incorrect coordinate group"
            )

        xmin, xmax, ymin, ymax, zmin, zmax = _bounds(part)

        # All components must remain within the overall deck envelope.
        if (
            xmin < -DECK_LENGTH / 2.0 - TOL
            or xmax > DECK_LENGTH / 2.0 + TOL
            or ymin < -DECK_WIDTH / 2.0 - TOL
            or ymax > DECK_WIDTH / 2.0 + TOL
            or zmin < PROFILE_BOTTOM - TOL
            or zmax > DECK_TOP + TOL
        ):
            raise AssertionError(
                f"{part.id}: outside payload deck assembly envelope"
            )

        if part.id == f"{PREFIX}_plate":
            if (
                abs(xmin + DECK_LENGTH / 2.0) > TOL
                or abs(xmax - DECK_LENGTH / 2.0) > TOL
                or abs(ymin + DECK_WIDTH / 2.0) > TOL
                or abs(ymax - DECK_WIDTH / 2.0) > TOL
                or abs(zmin - DECK_BOTTOM) > TOL
                or abs(zmax - DECK_TOP) > TOL
            ):
                raise AssertionError(
                    "Payload plate dimensions or elevation mismatch"
                )

        if part.id.startswith(f"{PREFIX}_long_profile_") or (
            part.id.startswith(f"{PREFIX}_cross_profile_")
        ):
            if (
                abs(zmin - PROFILE_BOTTOM) > TOL
                or abs(zmax - PROFILE_TOP) > TOL
            ):
                raise AssertionError(
                    f"{part.id}: support profile elevation mismatch"
                )

            _check_tunnel_profile(part)

        if part.id.startswith(f"{PREFIX}_rubber_mount_"):
            if (
                abs(zmin - MOUNT_BOTTOM) > TOL
                or abs(zmax - (MOUNT_BOTTOM + MOUNT_HEIGHT)) > TOL
            ):
                raise AssertionError(
                    f"{part.id}: rubber mount elevation mismatch"
                )

        _check_neighbours(part)

        print(
            f"{part.id}: "
            f"mass={part.kg:.3f} kg, "
            f"bbox=({xmin:.1f}, {xmax:.1f}, "
            f"{ymin:.1f}, {ymax:.1f}, "
            f"{zmin:.1f}, {zmax:.1f}) mm"
        )

    total_mass = sum(part.kg for part in all_parts)

    print(f"Payload deck assembly mass: {total_mass:.3f} kg")
    print(f"Payload design reference: 50 kg")
    print(f"Parts checked: {len(all_parts)}")

    if len(
        [
            part
            for part in all_parts
            if part.id.startswith(f"{PREFIX}_rubber_mount_")
        ]
    ) != 6:
        raise AssertionError("Payload deck must have exactly six mounts")

    if len(
        [
            part
            for part in all_parts
            if part.id.startswith(f"{PREFIX}_long_profile_")
        ]
    ) != 2:
        raise AssertionError("Payload deck must have two longitudinal profiles")

    if len(
        [
            part
            for part in all_parts
            if part.id.startswith(f"{PREFIX}_cross_profile_")
        ]
    ) != 2:
        raise AssertionError("Payload deck must have two cross profiles")


if __name__ == "__main__":
    _self_check()
