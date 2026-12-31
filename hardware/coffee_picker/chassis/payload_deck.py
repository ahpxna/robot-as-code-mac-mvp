"""Payload deck and split fruit-bin carriers, in the BODY frame (millimetres)."""

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube

PREFIX = "payload_deck"
GROUP = "body"

DECK_LENGTH = 560.0
DECK_WIDTH = 300.0
DECK_TOP = 175.0
PLATE_THICKNESS = 5.0
DECK_BOTTOM = DECK_TOP - PLATE_THICKNESS

PROFILE_SIZE = 40.0
PROFILE_MASS_PER_MM = 1.6e-3
PROFILE_BOTTOM = 125.0
PROFILE_TOP = 165.0

GRID_PITCH = 80.0
GRID_DIAMETER = 8.5
GRID_X = (-240.0, -160.0, -80.0, 0.0, 80.0, 160.0, 240.0)
GRID_Y = (-120.0, -40.0, 40.0, 120.0)

MAST_BOLT_CIRCLE = 200.0
MAST_HOLE_DIAMETER = 8.5
MAST_BOLT_COUNT = 8
MAST_CENTRE_CLEARANCE = 50.0

MOUNT_X = (-220.0, 0.0, 220.0)
MOUNT_Y = (-105.0, 105.0)
MOUNT_DIAMETER = 20.0
MOUNT_HEIGHT = 5.0
MOUNT_BOTTOM = 165.0
MOUNT_MASS = 0.055

BIN_INNER_VOLUME_L = 25.0
BIN_WALL = 3.0
BIN_X_INNER = 114.0
BIN_Y_INNER = 116.0
BIN_Z_INNER = 60.0
BIN_X_OUTER = BIN_X_INNER + 2.0 * BIN_WALL
BIN_Y_OUTER = BIN_Y_INNER + 2.0 * BIN_WALL
BIN_Z_OUTER = BIN_Z_INNER + BIN_WALL

BIN_X_RANGES = ((-200.0, -80.0), (80.0, 200.0))
BIN_Y_RANGES = ((155.0, 277.0), (-277.0, -155.0))
BIN_BOTTOM = 30.0
BIN_TOP = BIN_BOTTOM + BIN_Z_OUTER
BIN_MATERIAL = "hdpe"

BIN_CAPACITY_L = (
    BIN_X_INNER * BIN_Y_INNER * BIN_Z_INNER / 1_000_000.0
)
BIN_PAIR_CAPACITY_L = 2.0 * BIN_CAPACITY_L

PAYLOAD_KG = 50.0
CHASSIS_MASS_LIMIT_KG = 180.0

TUNNEL_TOP = 165.0
TOWER_X_LIMIT = 75.0
TOWER_Y_START = 150.0
TOWER_Z_TOP = 150.0
BATTERY_Z_TOP = -25.0
BATTERY_X_LIMIT = 150.0
BATTERY_Y_INNER = 155.0
BATTERY_Y_OUTER = 280.0
ELECTRONICS_Z_TOP = -40.0

STEERING_AXIS_X_MIN = 370.0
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
    plate = box(
        -DECK_LENGTH / 2.0,
        DECK_LENGTH / 2.0,
        -DECK_WIDTH / 2.0,
        DECK_WIDTH / 2.0,
        DECK_BOTTOM,
        DECK_TOP,
    )

    grid_points = [
        (x, y, DECK_BOTTOM + PLATE_THICKNESS / 2.0)
        for x in GRID_X
        for y in GRID_Y
    ]
    plate = drill(
        plate,
        "z",
        grid_points,
        GRID_DIAMETER,
        PLATE_THICKNESS + 2.0,
    )

    mast_points = [
        (
            MAST_BOLT_CIRCLE / 2.0 * math.cos(2.0 * math.pi * i / MAST_BOLT_COUNT),
            MAST_BOLT_CIRCLE / 2.0 * math.sin(2.0 * math.pi * i / MAST_BOLT_COUNT),
            DECK_BOTTOM + PLATE_THICKNESS / 2.0,
        )
        for i in range(MAST_BOLT_COUNT)
    ]

    plate = drill(
        plate,
        "z",
        mast_points,
        MAST_HOLE_DIAMETER,
        PLATE_THICKNESS + 2.0,
    )

    plate = plate.cut(
        cylinder(
            "z",
            (0.0, 0.0, DECK_BOTTOM + PLATE_THICKNESS / 2.0),
            MAST_CENTRE_CLEARANCE,
            PLATE_THICKNESS + 2.0,
        )
    )

    return plate


def _profile_x(y: float) -> cq.Workplane:
    """Simplified purchased 40 mm aluminium extrusion envelope."""
    return box(
        -DECK_LENGTH / 2.0,
        DECK_LENGTH / 2.0,
        y - PROFILE_SIZE / 2.0,
        y + PROFILE_SIZE / 2.0,
        PROFILE_BOTTOM,
        PROFILE_TOP,
    )


def _profile_y(x: float) -> cq.Workplane:
    return box(
        x - PROFILE_SIZE / 2.0,
        x + PROFILE_SIZE / 2.0,
        -DECK_WIDTH / 2.0,
        DECK_WIDTH / 2.0,
        PROFILE_BOTTOM,
        PROFILE_TOP,
    )


def _rubber_mount(x: float, y: float) -> cq.Workplane:
    return cylinder(
        "z",
        (x, y, MOUNT_BOTTOM + MOUNT_HEIGHT / 2.0),
        MOUNT_DIAMETER,
        MOUNT_HEIGHT,
    )


def _fruit_bin(x0: float, x1: float, y0: float, y1: float) -> cq.Workplane:
    """Open-top HDPE bin with a continuous bottom and four walls."""
    outer = box(x0, x1, y0, y1, BIN_BOTTOM, BIN_TOP)

    cavity = box(
        x0 + BIN_WALL,
        x1 - BIN_WALL,
        y0 + BIN_WALL,
        y1 - BIN_WALL,
        BIN_BOTTOM + BIN_WALL,
        BIN_TOP + 2.0,
    )

    return outer.cut(cavity)


def _bin_support(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
) -> cq.Workplane:
    """An aluminium side hanger attached to the deck edge."""
    side = 1.0 if y0 > 0.0 else -1.0

    inner_y = side * 150.0
    outer_y = side * 155.0
    ya, yb = sorted((inner_y, outer_y))

    return box(
        x0 + 10.0,
        x1 - 10.0,
        ya,
        yb,
        BIN_TOP - 15.0,
        DECK_BOTTOM,
    )


def parts() -> list[Part]:
    result = [
        _part(
            "plate",
            "5 mm aluminium payload plate with M8 grid and mast interface",
            _plate(),
            "laser",
            thickness=PLATE_THICKNESS,
            note=(
                "560 x 300 mm, top z=175; 80 x 80 M8 clearance grid; "
                "eight M8 clearance holes on a 200 mm mast bolt circle. "
                "Rated payload 50 kg; structural verification required."
            ),
        )
    ]

    for i, y in enumerate((-130.0, 130.0), start=1):
        result.append(
            _part(
                f"long_profile_{i}",
                "40 x 40 aluminium longitudinal T-slot profile",
                _profile_x(y),
                "profile",
                length=DECK_LENGTH,
                mass=DECK_LENGTH * PROFILE_MASS_PER_MM,
                note="Simplified purchased extrusion; catalogue mass.",
            )
        )

    for i, x in enumerate((-240.0, 240.0), start=1):
        result.append(
            _part(
                f"cross_profile_{i}",
                "40 x 40 aluminium transverse T-slot profile",
                _profile_y(x),
                "profile",
                length=DECK_WIDTH,
                mass=DECK_WIDTH * PROFILE_MASS_PER_MM,
                note="Simplified purchased extrusion; catalogue mass.",
            )
        )

    for i, x in enumerate(MOUNT_X):
        for j, y in enumerate(MOUNT_Y):
            result.append(
                _part(
                    f"rubber_mount_{i + 1}_{j + 1}",
                    "Rubber vibration isolation mount",
                    _rubber_mount(x, y),
                    "bought",
                    material="tpu",
                    mass=MOUNT_MASS,
                    note=(
                        "Six mounts to tunnel top. Simplified elastomer "
                        "envelope; bolt hardware and load rating to be "
                        "verified against the selected mount."
                    ),
                )
            )

    for side_name, y_range in (
        ("left", BIN_Y_RANGES[0]),
        ("right", BIN_Y_RANGES[1]),
    ):
        y0, y1 = y_range

        for position_name, x_range in (
            ("rear", BIN_X_RANGES[0]),
            ("front", BIN_X_RANGES[1]),
        ):
            x0, x1 = x_range
            suffix = f"{side_name}_{position_name}"

            result.append(
                _part(
                    f"fruit_bin_{suffix}",
                    "Open-top HDPE fruit collection bin",
                    _fruit_bin(x0, x1, y0, y1),
                    "sheet",
                    material=BIN_MATERIAL,
                    thickness=BIN_WALL,
                    note=(
                        f"Internal capacity {BIN_CAPACITY_L:.3f} L. "
                        "Split into front/rear halves to clear the pivot "
                        "tower. Capacity differs from the requested 25 L."
                    ),
                )
            )

            result.append(
                _part(
                    f"bin_hanger_{suffix}",
                    "Aluminium fruit-bin side hanger",
                    _bin_support(x0, x1, y0, y1),
                    "laser",
                    thickness=5.0,
                    note=(
                        "Simplified side hanger. Mechanical attachment "
                        "and load transfer require detailed design."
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


def _overlap(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
) -> bool:
    return (
        min(a[1], b[1]) - max(a[0], b[0]) > TOL
        and min(a[3], b[3]) - max(a[2], b[2]) > TOL
        and min(a[5], b[5]) - max(a[4], b[4]) > TOL
    )


def _check_neighbours(part: Part) -> None:
    bounds = _bounds(part)

    battery_left = (
        -BATTERY_X_LIMIT,
        BATTERY_X_LIMIT,
        BATTERY_Y_INNER,
        BATTERY_Y_OUTER,
        -194.0,
        BATTERY_Z_TOP,
    )
    battery_right = (
        -BATTERY_X_LIMIT,
        BATTERY_X_LIMIT,
        -BATTERY_Y_OUTER,
        -BATTERY_Y_INNER,
        -194.0,
        BATTERY_Z_TOP,
    )
    electronics = (
        -290.0,
        -135.0,
        -120.0,
        120.0,
        -185.0,
        ELECTRONICS_Z_TOP,
    )
    tower_left = (
        -TOWER_X_LIMIT,
        TOWER_X_LIMIT,
        TOWER_Y_START,
        395.0,
        -30.0,
        TOWER_Z_TOP,
    )
    tower_right = (
        -TOWER_X_LIMIT,
        TOWER_X_LIMIT,
        -395.0,
        -TOWER_Y_START,
        -30.0,
        TOWER_Z_TOP,
    )

    for name, neighbour in (
        ("left battery pod", battery_left),
        ("right battery pod", battery_right),
        ("electronics bay", electronics),
        ("left pivot tower", tower_left),
        ("right pivot tower", tower_right),
    ):
        if _overlap(bounds, neighbour):
            raise AssertionError(f"{part.id}: overlaps {name}")

    if bounds[4] < STEERING_KEEP_OUT_Z_TOP - TOL:
        for x in (
            STEERING_AXIS_X_MIN,
            -STEERING_AXIS_X_MIN,
        ):
            for y in (340.0, -340.0):
                dx = max(bounds[0] - x, 0.0, x - bounds[1])
                dy = max(bounds[2] - y, 0.0, y - bounds[3])
                if math.hypot(dx, dy) < STEERING_KEEP_OUT_RADIUS - TOL:
                    raise AssertionError(
                        f"{part.id}: enters steering keep-out cylinder"
                    )


def _self_check() -> None:
    all_parts = parts()
    ids = set()

    for part in all_parts:
        if part.id in ids:
            raise AssertionError(f"Duplicate part id: {part.id}")
        ids.add(part.id)

        solids = part.solid.solids().vals()
        if len(solids) != 1:
            raise AssertionError(
                f"{part.id}: expected one solid, found {len(solids)}"
            )

        shape = solids[0]
        if not shape.isValid():
            raise AssertionError(f"{part.id}: invalid solid")

        if shape.Volume() <= 0.0:
            raise AssertionError(f"{part.id}: non-positive volume")

        if part.group != GROUP:
            raise AssertionError(f"{part.id}: wrong coordinate group")

        xmin, xmax, ymin, ymax, zmin, zmax = _bounds(part)

        if (
            xmin < -DECK_LENGTH / 2.0 - TOL
            or xmax > DECK_LENGTH / 2.0 + TOL
            or ymin < -277.0 - TOL
            or ymax > 277.0 + TOL
            or zmin < BIN_BOTTOM - TOL
            or zmax > DECK_TOP + TOL
        ):
            raise AssertionError(
                f"{part.id}: outside payload assembly envelope"
            )

        if part.id == f"{PREFIX}_plate":
            if (
                abs(xmin + DECK_LENGTH / 2.0) > TOL
                or abs(xmax - DECK_LENGTH / 2.0) > TOL
                or abs(ymin + DECK_WIDTH / 2.0) > TOL
                or abs(ymax - DECK_WIDTH / 2.0) > TOL
                or abs(zmax - DECK_TOP) > TOL
            ):
                raise AssertionError("Payload plate interface mismatch")

        if "fruit_bin_" in part.id:
            if (
                xmin < -200.0 - TOL
                or xmax > 200.0 + TOL
                or (xmin < 80.0 - TOL and xmax > -80.0 + TOL)
                or zmin < 30.0 - TOL
                or zmax > 170.0 + TOL
            ):
                raise AssertionError(
                    f"{part.id}: fruit bin violates split envelope"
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
    print(f"Rated payload: {PAYLOAD_KG:.1f} kg")
    print(f"Individual bin capacity: {BIN_CAPACITY_L:.3f} L")
    print(f"All four bins capacity: {4.0 * BIN_CAPACITY_L:.3f} L")

    if total_mass >= CHASSIS_MASS_LIMIT_KG:
        raise AssertionError("Payload assembly exceeds chassis mass budget")

    # The specified bin envelopes cannot physically accommodate two
    # 25 L bins, even before allowing for wall thickness.
    if BIN_PAIR_CAPACITY_L + TOL < 2.0 * BIN_INNER_VOLUME_L:
        raise AssertionError(
            "SPEC CONFLICT: two 25 L fruit bins cannot fit within "
            "the specified split envelopes. Four bins of "
            f"{BIN_CAPACITY_L:.3f} L each provide "
            f"{4.0 * BIN_CAPACITY_L:.3f} L total. "
            "The requested capacity requires a revised envelope."
        )


if __name__ == "__main__":
    _self_check()
