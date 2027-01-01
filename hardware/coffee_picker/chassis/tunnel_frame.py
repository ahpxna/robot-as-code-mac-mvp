"""Central welded tunnel frame, in BODY coordinates (millimetres)."""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, drill, square_tube


PREFIX = "tunnel_frame"
GROUP = "body"
MATERIAL = "steel"
WELDMENT = "tunnel_frame_main"

# Frozen tunnel envelope.
X_LIMIT = 300.0
X_SHOULDER = 230.0
Y_CENTRE_LIMIT = 150.0
Y_END_LIMIT = 125.0
Z_BOTTOM = -194.0
Z_TOP = 165.0

# Structural stock.
MAIN_SIZE = 40.0
MAIN_WALL = 3.0
CROSS_SIZE = 30.0
CROSS_WALL = 2.0
GUSSET_THICKNESS = 4.0
BEARING_PLATE_THICKNESS = 6.0
RAIL_PLATE_THICKNESS = 4.0
BRACKET_THICKNESS = 6.0
REAR_BOTTOM_BAR_WIDTH = 15.0
REAR_BOTTOM_BAR_THICKNESS = 6.0
REAR_END_PLATE_THICKNESS = 4.0

# Frame stations.
END_FRAME_X = (-285.0, 285.0)
SHOULDER_FRAME_X = (-230.0, 230.0)
INNER_FRAME_X = (-75.0, 75.0)

# Longitudinal members.
LONGITUDINAL_X = (-230.0, 230.0)
BOTTOM_Z = -174.0
TOP_Z = 145.0

# Crossmember half-widths include the tube's 15 mm outer half-section.
END_HALF_WIDTH = 110.0
SHOULDER_HALF_WIDTH = 110.0
INNER_HALF_WIDTH = 130.0

# Torque shaft and bearing interfaces.
SHAFT_X = (-30.0, 30.0)
SHAFT_Z = 0.0
BEARING_Y = (-147.0, -17.0, 17.0, 147.0)
BEARING_BOLT_PITCH = 144.0
BEARING_BOLT_DIAMETER = 16.5
BEARING_SHAFT_DIAMETER = 41.0
BEARING_PLATE_HALF_X = 28.0

# Spring and actuator interfaces.
FRONT_LANE_Z = -120.0
REAR_LANE_Z = 120.0
COILOVER_Y = 40.0
ACTUATOR_Y = 105.0
COILOVER_DIAMETER = 62.0
ACTUATOR_DIAMETER = 64.0
LEVER_SWEEP_RADIUS = 130.0

FRONT_SLIDER_MIN_X = 175.0
FRONT_SLIDER_MAX_X = 278.0
REAR_SLIDER_MIN_X = 115.0
REAR_SLIDER_MAX_X = 218.0

FRONT_ACTUATOR_PIN_X = FRONT_SLIDER_MIN_X - 300.0
REAR_ACTUATOR_PIN_X = REAR_SLIDER_MIN_X - 300.0

PIN_DIAMETER = 10.5
PIN_EAR_WIDTH = 12.0
PIN_EAR_HEIGHT = 28.0
PIN_EAR_GAP = 14.0

# Rail interfaces.
RAIL_Y = (-4.0, 4.0)
RAIL_PLATE_HALF_WIDTH = 4.0
RAIL_HOLE_DIAMETER = 5.5
RAIL_HOLE_PITCH = 30.0

# Reinforcement.
GUSSET_LEG = 24.0

TOLERANCE = 1.0e-5


def _part(
    identifier: str,
    name: str,
    solid: cq.Workplane,
    process: str,
    *,
    thickness: float | None = None,
    length: float | None = None,
    note: str = "",
    touches: tuple[str, ...] = (),
) -> Part:
    return Part(
        id=f"{PREFIX}_{identifier}",
        name=name,
        group=GROUP,
        solid=solid,
        process=process,
        material=MATERIAL,
        thickness=thickness,
        length=length,
        weldment=WELDMENT,
        note=note,
        touches=touches,
    )


def _tube_x(
    x0: float,
    x1: float,
    y: float,
    z: float,
    size: float,
    wall: float,
) -> cq.Workplane:
    return square_tube("x", (x0, y, z), x1 - x0, size, wall)


def _tube_y(
    x: float,
    y0: float,
    y1: float,
    z: float,
    size: float,
    wall: float,
) -> cq.Workplane:
    """Tube from y0 to y1."""
    return square_tube("y", (x, y0, z), y1 - y0, size, wall)


def _tube_z(
    x: float,
    y: float,
    z0: float,
    z1: float,
    size: float,
    wall: float,
) -> cq.Workplane:
    return square_tube("z", (x, y, z0), z1 - z0, size, wall)


def _rear_bottom_flat_bar(x0: float, x1: float, side: int) -> cq.Workplane:
    """Longitudinal 15 mm standing flat bar outside the electronics bay."""
    y_center = side * (
        108.0
        + REAR_BOTTOM_BAR_THICKNESS / 2.0
        + 5.5
    )

    return box(
        x0,
        x1,
        y_center - REAR_BOTTOM_BAR_THICKNESS / 2.0,
        y_center + REAR_BOTTOM_BAR_THICKNESS / 2.0,
        BOTTOM_Z - REAR_BOTTOM_BAR_WIDTH / 2.0,
        BOTTOM_Z + REAR_BOTTOM_BAR_WIDTH / 2.0,
    )


def _rear_end_bottom_plate() -> cq.Workplane:
    """Rear bottom crossmember relocated behind the electronics bay."""
    return box(
        -298.0,
        -298.0 + REAR_END_PLATE_THICKNESS,
        -Y_END_LIMIT,
        Y_END_LIMIT,
        BOTTOM_Z - CROSS_SIZE / 2.0,
        BOTTOM_Z + CROSS_SIZE / 2.0,
    )


def _bearing_plate(x: float, y: float) -> cq.Workplane:
    """UCFL208-size bearing mounting plate."""
    half_pitch = BEARING_BOLT_PITCH / 2.0
    half_height = half_pitch + 13.0

    plate = box(
        x - BEARING_PLATE_HALF_X,
        x + BEARING_PLATE_HALF_X,
        y - BEARING_PLATE_THICKNESS / 2.0,
        y + BEARING_PLATE_THICKNESS / 2.0,
        -half_height,
        half_height,
    )

    plate = drill(
        plate,
        "y",
        [
            (x, y, -half_pitch),
            (x, y, half_pitch),
        ],
        BEARING_BOLT_DIAMETER,
        depth=BEARING_PLATE_THICKNESS + 2.0,
    )

    return drill(
        plate,
        "y",
        [(x, y, SHAFT_Z)],
        BEARING_SHAFT_DIAMETER,
        depth=BEARING_PLATE_THICKNESS + 2.0,
    )


def _actuator_ear(
    x: float,
    y: float,
    z: float,
    side: int,
) -> cq.Workplane:
    """One individual M10 actuator rear-pin mounting ear."""
    yc = y + side * (PIN_EAR_GAP + BRACKET_THICKNESS) / 2.0

    ear = box(
        x - PIN_EAR_WIDTH / 2.0,
        x + PIN_EAR_WIDTH / 2.0,
        yc - BRACKET_THICKNESS / 2.0,
        yc + BRACKET_THICKNESS / 2.0,
        z - PIN_EAR_HEIGHT / 2.0,
        z + PIN_EAR_HEIGHT / 2.0,
    )

    return drill(
        ear,
        "y",
        [(x, yc, z)],
        PIN_DIAMETER,
        depth=BRACKET_THICKNESS + 2.0,
    )


def _rail_plate(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z: float,
) -> cq.Workplane:
    """One continuous laser-cut rail support plate with M5 clearance holes."""
    if y1 - y0 <= RAIL_HOLE_DIAMETER:
        raise ValueError("Rail plate width must exceed its clearance-hole diameter")

    plate = box(
        x0,
        x1,
        y0,
        y1,
        z - RAIL_PLATE_THICKNESS / 2.0,
        z + RAIL_PLATE_THICKNESS / 2.0,
    )

    start = x0 + 12.0
    stop = x1 - 12.0
    count = int(math.floor((stop - start) / RAIL_HOLE_PITCH)) + 1

    points = [
        (start + index * RAIL_HOLE_PITCH, (y0 + y1) / 2.0, z)
        for index in range(count)
    ]

    return drill(
        plate,
        "z",
        points,
        RAIL_HOLE_DIAMETER,
        depth=RAIL_PLATE_THICKNESS + 2.0,
    )


def _gusset(
    x: float,
    y: float,
    z: float,
    sx: float,
    sy: float,
) -> cq.Workplane:
    return (
        cq.Workplane("XY")
        .polyline([
            (x, y),
            (x + sx, y),
            (x, y + sy),
        ])
        .close()
        .extrude(GUSSET_THICKNESS)
        .translate((0.0, 0.0, z))
    )


def parts() -> list[Part]:
    result: list[Part] = []

    # Four principal 40x40x3 longitudinal members.
    for level, z in (
        ("bottom", BOTTOM_Z),
        ("top", TOP_Z),
    ):
        for side, y in (
            ("right", -130.0),
            ("left", 130.0),
        ):
            result.append(
                _part(
                    f"{level}_longitudinal_{side}",
                    f"{level.capitalize()} longitudinal 40x40x3 {side}",
                    _tube_x(
                        LONGITUDINAL_X[0],
                        LONGITUDINAL_X[1],
                        y,
                        z,
                        MAIN_SIZE,
                        MAIN_WALL,
                    ),
                    "tube",
                    thickness=MAIN_WALL,
                    length=460.0,
                )
            )

    # Narrow longitudinal extensions into the end sections.
    for section, x0, x1 in (
        ("rear", -285.0, -230.0),
        ("front", 230.0, 285.0),
    ):
        for level, z in (
            ("bottom", BOTTOM_Z),
            ("top", TOP_Z),
        ):
            for side, y in (
                ("right", -105.0),
                ("left", 105.0),
            ):
                if section == "rear" and level == "bottom":
                    solid = _rear_bottom_flat_bar(
                        x0,
                        x1,
                        -1 if side == "right" else 1,
                    )
                    result.append(
                        _part(
                            f"{section}_{level}_extension_{side}",
                            f"{section} {level} 15 mm standing flat bar {side}",
                            solid,
                            "laser",
                            thickness=REAR_BOTTOM_BAR_THICKNESS,
                            length=x1 - x0,
                            note=(
                                "15 mm vertical width, 6 mm thickness; "
                                "positioned outside the electronics bay."
                            ),
                        )
                    )
                else:
                    result.append(
                        _part(
                            f"{section}_{level}_extension_{side}",
                            f"{section} {level} 30x30x2 extension {side}",
                            _tube_x(
                                x0,
                                x1,
                                y,
                                z,
                                CROSS_SIZE,
                                CROSS_WALL,
                            ),
                            "tube",
                            thickness=CROSS_WALL,
                            length=x1 - x0,
                        )
                    )

    # Rear and front end frames.
    for section, x, half_width in (
        ("rear_end", -285.0, END_HALF_WIDTH),
        ("front_end", 285.0, END_HALF_WIDTH),
    ):
        for level, z in (
            ("bottom", BOTTOM_Z),
            ("top", TOP_Z),
        ):
            if section == "rear_end" and level == "bottom":
                result.append(
                    _part(
                        f"{section}_{level}_cross",
                        f"{section} bottom 4 mm relocated cross plate",
                        _rear_end_bottom_plate(),
                        "laser",
                        thickness=REAR_END_PLATE_THICKNESS,
                        length=2.0 * Y_END_LIMIT,
                        note=(
                            "Crossmember at x=-298..-294, "
                            "behind the electronics bay."
                        ),
                    )
                )
            else:
                result.append(
                    _part(
                        f"{section}_{level}_cross",
                        f"{section} {level} crossmember",
                        _tube_y(
                            x,
                            -half_width,
                            half_width,
                            z,
                            CROSS_SIZE,
                            CROSS_WALL,
                        ),
                        "tube",
                        thickness=CROSS_WALL,
                        length=2.0 * half_width,
                    )
                )

        for side, y in (
            ("right", -half_width),
            ("left", half_width),
        ):
            if section == "rear_end":
                upright = box(
                    x - CROSS_SIZE / 2.0,
                    x + CROSS_SIZE / 2.0,
                    y - 2.0,
                    y + 2.0,
                    BOTTOM_Z,
                    TOP_Z,
                )
                result.append(
                    _part(
                        f"{section}_upright_{side}",
                        f"{section} upright {side} 30x4 plate",
                        upright,
                        "laser",
                        thickness=4.0,
                        length=TOP_Z - BOTTOM_Z,
                        note="Rear upright moved outside electronics bay; 4 mm plate.",
                    )
                )
            else:
                result.append(
                    _part(
                        f"{section}_upright_{side}",
                        f"{section} upright {side}",
                        _tube_z(
                            x,
                            y,
                            BOTTOM_Z,
                            TOP_Z,
                            CROSS_SIZE,
                            CROSS_WALL,
                        ),
                        "tube",
                        thickness=CROSS_WALL,
                        length=TOP_Z - BOTTOM_Z,
                    )
                )

    # Shoulder frames.
    for section, x in (
        ("rear_shoulder", -230.0),
        ("front_shoulder", 230.0),
    ):
        upright_x = x + (15.0 if section == "rear_shoulder" else -15.0)
        for level, z in (
            ("bottom", BOTTOM_Z),
            ("top", TOP_Z),
        ):
            if section == "rear_shoulder" and level == "bottom":
                cross = box(
                    x - 3.0,
                    x + 3.0,
                    -SHOULDER_HALF_WIDTH,
                    SHOULDER_HALF_WIDTH,
                    -194.0,
                    -188.0,
                )
                result.append(
                    _part(
                        f"{section}_{level}_cross",
                        f"{section} {level} 6 mm bottom flat bar",
                        cross,
                        "laser",
                        thickness=6.0,
                        length=2.0 * SHOULDER_HALF_WIDTH,
                        note="Bottom crossmember below electronics bay.",
                    )
                )
            else:
                result.append(
                    _part(
                        f"{section}_{level}_cross",
                        f"{section} {level} crossmember",
                        _tube_y(
                            x,
                            -SHOULDER_HALF_WIDTH,
                            SHOULDER_HALF_WIDTH,
                            z,
                            CROSS_SIZE,
                            CROSS_WALL,
                        ),
                        "tube",
                        thickness=CROSS_WALL,
                        length=2.0 * SHOULDER_HALF_WIDTH,
                    )
                )

        for side, y in (
            ("right", -125.0),
            ("left", 125.0),
        ):
            result.append(
                _part(
                    f"{section}_upright_{side}",
                    f"{section} upright {side}",
                    _tube_z(
                        upright_x,
                        y,
                        BOTTOM_Z,
                        TOP_Z,
                        CROSS_SIZE,
                        CROSS_WALL,
                    ),
                    "tube",
                    thickness=CROSS_WALL,
                    length=TOP_Z - BOTTOM_Z,
                )
            )

    # Intermediate frames at x=+/-75.
    for section, x in (
        ("rear_inner", -75.0),
        ("front_inner", 75.0),
    ):
        for level, z in (
            ("bottom", BOTTOM_Z),
            ("top", TOP_Z),
        ):
            result.append(
                _part(
                    f"{section}_{level}_cross",
                    f"{section} {level} crossmember",
                    _tube_y(
                        x,
                        -INNER_HALF_WIDTH,
                        INNER_HALF_WIDTH,
                        z,
                        CROSS_SIZE,
                        CROSS_WALL,
                    ),
                    "tube",
                    thickness=CROSS_WALL,
                    length=2.0 * INNER_HALF_WIDTH,
                )
            )

        for side, y in (
            ("right", -115.0),
            ("left", 115.0),
        ):
            result.append(
                _part(
                    f"{section}_upright_{side}",
                    f"{section} upright {side}",
                    _tube_z(
                        x,
                        y,
                        BOTTOM_Z,
                        TOP_Z,
                        CROSS_SIZE,
                        CROSS_WALL,
                    ),
                    "tube",
                    thickness=CROSS_WALL,
                    length=TOP_Z - BOTTOM_Z,
                )
            )

    # Bearing plates for both torque shaft stations.
    for x in SHAFT_X:
        for y in BEARING_Y:
            result.append(
                _part(
                    f"shaft_bearing_x{int(x):+d}_y{int(y):+d}",
                    f"Torque shaft bearing plate x={x:g}, y={y:g}",
                    _bearing_plate(x, y),
                    "laser",
                    thickness=BEARING_PLATE_THICKNESS,
                    note=(
                        "UCFL208-size interface: 144 mm bolt pitch, "
                        "16.5 mm mounting holes and 41 mm shaft opening."
                    ),
                )
            )

    # Front and rear rail plates.
    for lane, x0, x1, z in (
        (
            "front",
            FRONT_SLIDER_MIN_X - 10.0,
            FRONT_SLIDER_MAX_X + 10.0,
            FRONT_LANE_Z,
        ),
        (
            "rear",
            REAR_SLIDER_MIN_X - 10.0,
            REAR_SLIDER_MAX_X + 10.0,
            REAR_LANE_Z,
        ),
    ):
        for side, y in (
            ("right", RAIL_Y[0]),
            ("left", RAIL_Y[1]),
        ):
            result.append(
                _part(
                    f"{lane}_rail_plate_{side}",
                    f"{lane} HGR15 rail mounting plate {side}",
                    _rail_plate(
                        x0,
                        x1,
                        y - RAIL_PLATE_HALF_WIDTH,
                        y + RAIL_PLATE_HALF_WIDTH,
                        z,
                    ),
                    "laser",
                    thickness=RAIL_PLATE_THICKNESS,
                    note="HGR15 mounting interface; rail belongs to slider module.",
                )
            )

    # Fixed actuator rear-pin mounting ears.
    for lane, x, z in (
        ("front", FRONT_ACTUATOR_PIN_X, FRONT_LANE_Z),
        ("rear", REAR_ACTUATOR_PIN_X, REAR_LANE_Z),
    ):
        for index, side in enumerate((-1, 1), start=1):
            result.append(
                _part(
                    f"{lane}_actuator_rear_ear_{index}",
                    f"{lane} actuator rear pin ear {index}",
                    _actuator_ear(x, ACTUATOR_Y, z, side),
                    "laser",
                    thickness=BRACKET_THICKNESS,
                    note="M10 transverse actuator pin interface.",
                )
            )

    # Four millimetre corner reinforcement.
    for section, x, sx in (
        ("rear", -230.0, 1.0),
        ("front", 230.0, -1.0),
    ):
        for side, y, sy in (
            ("right", -110.0, 1.0),
            ("left", 110.0, -1.0),
        ):
            for level, z in (
                ("lower", -190.0),
                ("upper", 155.0),
            ):
                result.append(
                    _part(
                        f"{section}_{side}_{level}_gusset",
                        f"{section} {side} {level} 4 mm gusset",
                        _gusset(
                            x,
                            y,
                            z,
                            sx * GUSSET_LEG,
                            sy * GUSSET_LEG,
                        ),
                        "laser",
                        thickness=GUSSET_THICKNESS,
                    )
                )

    return result


def _inside_envelope(solid: cq.Workplane) -> bool:
    """Check all occupied geometry against the stepped tunnel boundary."""
    bb = solid.val().BoundingBox()
    tol = TOLERANCE

    if (
        bb.xmin < -X_LIMIT - tol
        or bb.xmax > X_LIMIT + tol
        or bb.zmin < Z_BOTTOM - tol
        or bb.zmax > Z_TOP + tol
    ):
        return False

    centre = box(
        -X_SHOULDER,
        X_SHOULDER,
        -Y_CENTRE_LIMIT,
        Y_CENTRE_LIMIT,
        Z_BOTTOM,
        Z_TOP,
    )
    rear = box(
        -X_LIMIT,
        -X_SHOULDER,
        -Y_END_LIMIT,
        Y_END_LIMIT,
        Z_BOTTOM,
        Z_TOP,
    )
    front = box(
        X_SHOULDER,
        X_LIMIT,
        -Y_END_LIMIT,
        Y_END_LIMIT,
        Z_BOTTOM,
        Z_TOP,
    )

    allowed = centre.union(rear).union(front)
    outside = solid.cut(allowed)

    return outside.val().Volume() <= tol


def _neighbour_envelopes() -> dict[str, cq.Workplane]:
    """Reserved envelopes of adjacent chassis modules."""
    return {
        "battery_pod_left": box(
            -150.0, 150.0,
            155.0, 280.0,
            -194.0, -35.0,
        ),
        "battery_pod_right": box(
            -150.0, 150.0,
            -280.0, -155.0,
            -194.0, -35.0,
        ),
        "electronics_bay": box(
            -290.0, -135.0,
            -108.0, 108.0,
            -185.0, -40.0,
        ),
        "pivot_tower_left": box(
            -75.0, 75.0,
            150.0, 402.0,
            -30.0, 150.0,
        ),
        "pivot_tower_right": box(
            -75.0, 75.0,
            -402.0, -150.0,
            -30.0, 150.0,
        ),
    }


def _intersection_volume(
    first: cq.Workplane,
    second: cq.Workplane,
) -> float:
    return first.intersect(second).val().Volume()


def _validate() -> None:
    items = parts()
    ids: set[str] = set()

    for item in items:
        if item.id in ids:
            raise AssertionError(f"Duplicate part id: {item.id}")
        ids.add(item.id)

        solids = item.solid.solids().vals()
        if len(solids) != 1:
            raise AssertionError(
                f"{item.id}: expected one solid, found {len(solids)}"
            )

        solid = solids[0]

        if not solid.isValid():
            raise AssertionError(f"{item.id}: invalid solid")

        if solid.Volume() <= 0.0:
            raise AssertionError(f"{item.id}: zero-volume solid")

        if not _inside_envelope(item.solid):
            raise AssertionError(
                f"{item.id}: outside the revised stepped tunnel envelope"
            )

        bb = solid.BoundingBox()

        print(
            f"{item.id:55s} "
            f"{item.kg:8.4f} kg  "
            f"x=[{bb.xmin:7.1f},{bb.xmax:7.1f}] "
            f"y=[{bb.ymin:7.1f},{bb.ymax:7.1f}] "
            f"z=[{bb.zmin:7.1f},{bb.zmax:7.1f}]"
        )

    neighbours = _neighbour_envelopes()

    for item in items:
        for name, envelope in neighbours.items():
            volume = _intersection_volume(item.solid, envelope)

            if volume > TOLERANCE:
                raise AssertionError(
                    f"{item.id} intersects {name}: {volume:.3f} mm^3"
                )

    assert END_FRAME_X == (-285.0, 285.0)
    assert SHOULDER_FRAME_X == (-230.0, 230.0)
    assert INNER_FRAME_X == (-75.0, 75.0)

    assert SHAFT_X == (-30.0, 30.0)
    assert BEARING_Y == (-147.0, -17.0, 17.0, 147.0)

    assert FRONT_LANE_Z == -120.0
    assert REAR_LANE_Z == 120.0

    assert FRONT_SLIDER_MIN_X == 175.0
    assert FRONT_SLIDER_MAX_X == 278.0
    assert REAR_SLIDER_MIN_X == 115.0
    assert REAR_SLIDER_MAX_X == 218.0

    assert FRONT_ACTUATOR_PIN_X == -125.0
    assert REAR_ACTUATOR_PIN_X == -185.0

    assert BEARING_BOLT_PITCH == 144.0
    assert COILOVER_DIAMETER <= 62.0
    assert ACTUATOR_DIAMETER <= 64.0
    assert LEVER_SWEEP_RADIUS == 130.0

    total_mass = sum(item.kg for item in items)

    print(f"\nParts: {len(items)}")
    print(f"Tunnel frame mass: {total_mass:.3f} kg")
    print("Individual solids, stepped envelope and neighbour checks passed.")


if __name__ == "__main__":
    _validate()
