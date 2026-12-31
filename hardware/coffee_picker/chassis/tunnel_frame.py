"""Central welded tunnel frame, in BODY coordinates (millimetres)."""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube


PREFIX = "tunnel_frame"
MATERIAL = "steel"
GROUP = "body"
WELDMENT = "tunnel_frame_main"

# Frozen BODY envelope.
X_END = 295.0
X_SHOULDER = 230.0
Y_CENTRE_LIMIT = 150.0
Y_END_LIMIT = 125.0
Z_BOTTOM = -194.0
Z_TOP = 165.0

# Steel stock.
MAIN_SIZE = 40.0
MAIN_WALL = 3.0
CROSS_SIZE = 30.0
CROSS_WALL = 2.0
GUSSET_THICKNESS = 4.0
BEARING_PLATE_THICKNESS = 6.0
RAIL_PLATE_THICKNESS = 4.0
ACTUATOR_BRACKET_THICKNESS = 6.0

# Frame stations.
END_STATIONS = (-295.0, 295.0)
SHOULDER_STATIONS = (-230.0, 230.0)
INNER_STATIONS = (-75.0, 75.0)

# The shaft axes are parallel to BODY y.
SHAFT_X = (-30.0, 30.0)
SHAFT_Z = 0.0
BEARING_Y = (-150.0, -20.0, 20.0, 150.0)

# UCFL208 nominal mounting geometry.
UCFL208_BOLT_PITCH = 144.0
UCFL208_BOLT_DIAMETER = 16.0
UCFL208_SHAFT_DIAMETER = 40.0

# Frozen spring and actuator lanes.
FRONT_LANE_Z = -120.0
REAR_LANE_Z = 120.0
COILOVER_Y = 40.0
ACTUATOR_Y = 105.0
COILOVER_DIAMETER = 62.0
ACTUATOR_DIAMETER = 64.0
LEVER_SWEEP_RADIUS = 130.0
LEVER_Y_MIN = 30.0
LEVER_Y_MAX = 50.0

FRONT_SLIDER_MIN_X = 175.0
FRONT_SLIDER_MAX_X = 278.0
REAR_SLIDER_MIN_X = 115.0
REAR_SLIDER_MAX_X = 218.0

FRONT_ACTUATOR_PIN_X = FRONT_SLIDER_MIN_X - 300.0
REAR_ACTUATOR_PIN_X = REAR_SLIDER_MIN_X - 300.0

PIN_DIAMETER = 10.0
PIN_CLEARANCE = 0.5

# Geometric clearance is checked against complete occupied volumes,
# not merely centre lines.
GEOMETRY_TOLERANCE = 1.0e-5

# A narrow frame core avoids the frozen spring/actuator corridors.
CORE_Y = 15.0
END_HALF_WIDTH = 105.0
SHOULDER_HALF_WIDTH = 130.0

# Longitudinal centre lines. The bottom and top rails are deliberately
# kept outside the vertical actuator and coilover envelopes.
BOTTOM_RAIL_Z = -174.0
TOP_RAIL_Z = 145.0

# The main rails lie inside the central |y| <= 150 envelope.
MAIN_RAIL_Y = (-130.0, 130.0)

# The end transitions are modelled as separate welded tube pieces.
CENTRE_RAIL_X0 = -230.0
CENTRE_RAIL_X1 = 230.0

# Four millimetre reinforcing plates are kept below/above the lanes.
LOWER_GUSSET_Z = -190.0
UPPER_GUSSET_Z = 155.0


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


def _plate_with_holes(
    limits: tuple[float, float, float, float, float, float],
    axis: str,
    points: list[tuple[float, float, float]],
    diameter: float,
) -> cq.Workplane:
    return drill(box(*limits), axis, points, diameter)


def _bearing_plate(
    x: float,
    y: float,
) -> cq.Workplane:
    """UCFL208-style plate, with the bolt pair along BODY z.

    The standard 144 mm pitch cannot be placed along BODY x at
    x = +/-30 without consuming the spring-lane sweep. A vertical
    bolt pair is used instead.
    """
    half_pitch = UCFL208_BOLT_PITCH / 2.0
    half_width = 28.0
    half_height = half_pitch + 13.0

    y0 = y - BEARING_PLATE_THICKNESS / 2.0
    y1 = y + BEARING_PLATE_THICKNESS / 2.0

    plate = box(
        x - half_width,
        x + half_width,
        y0,
        y1,
        -half_height,
        half_height,
    )

    holes = [
        (x, y, -half_pitch),
        (x, y, half_pitch),
    ]
    plate = drill(
        plate,
        "y",
        holes,
        UCFL208_BOLT_DIAMETER + PIN_CLEARANCE,
        depth=BEARING_PLATE_THICKNESS + 2.0,
    )
    plate = drill(
        plate,
        "y",
        [(x, y, SHAFT_Z)],
        UCFL208_SHAFT_DIAMETER + 1.0,
        depth=BEARING_PLATE_THICKNESS + 2.0,
    )
    return plate


def _actuator_bracket(
    x: float,
    y: float,
    z: float,
) -> cq.Workplane:
    """Two vertical ears for a transverse M10 actuator rear pin."""
    ear_gap = 14.0
    ear_width = 12.0
    ear_height = 28.0

    solids = []
    for side in (-1.0, 1.0):
        yc = y + side * (ear_gap + ACTUATOR_BRACKET_THICKNESS) / 2.0
        ear = box(
            x - ear_width / 2.0,
            x + ear_width / 2.0,
            yc - ACTUATOR_BRACKET_THICKNESS / 2.0,
            yc + ACTUATOR_BRACKET_THICKNESS / 2.0,
            z - ear_height / 2.0,
            z + ear_height / 2.0,
        )
        ear = drill(
            ear,
            "y",
            [(x, yc, z)],
            PIN_DIAMETER + PIN_CLEARANCE,
            depth=ACTUATOR_BRACKET_THICKNESS + 2.0,
        )
        solids.append(ear)

    # The bracket consists of two individually valid steel pieces.
    # Return a compound so the caller can separate them into Part records.
    return cq.Workplane(obj=cq.Compound.makeCompound(
        [piece.val() for piece in solids]
    ))


def _rail_plate(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z: float,
) -> cq.Workplane:
    """Flat rail mounting stock with a regular M5 clearance pattern."""
    plate = box(
        x0,
        x1,
        y0,
        y1,
        z - RAIL_PLATE_THICKNESS / 2.0,
        z + RAIL_PLATE_THICKNESS / 2.0,
    )

    pitch = 30.0
    start = x0 + 12.0
    stop = x1 - 12.0
    count = max(0, int(math.floor((stop - start) / pitch)) + 1)

    holes = [
        (start + i * pitch, (y0 + y1) / 2.0, z)
        for i in range(count)
    ]
    if holes:
        plate = drill(
            plate,
            "z",
            holes,
            5.5,
            depth=RAIL_PLATE_THICKNESS + 2.0,
        )
    return plate


def _triangular_gusset(
    x: float,
    y: float,
    z: float,
    sx: float,
    sy: float,
) -> cq.Workplane:
    """Horizontal triangular laser-cut plate."""
    return (
        cq.Workplane("XY")
        .polyline(
            [
                (x, y),
                (x + sx, y),
                (x, y + sy),
            ]
        )
        .close()
        .extrude(GUSSET_THICKNESS)
        .translate((0, 0, z))
    )


def parts() -> list[Part]:
    result: list[Part] = []

    # Two bottom and two top longitudinal 40 x 40 x 3 rails.
    for level, z in (
        ("bottom", BOTTOM_RAIL_Z),
        ("top", TOP_RAIL_Z),
    ):
        for side, y in (("R", -130.0), ("L", 130.0)):
            result.append(
                _part(
                    f"{level}_longitudinal_{side}",
                    f"{level.capitalize()} 40x40x3 longitudinal, {side}",
                    _tube_x(
                        CENTRE_RAIL_X0,
                        CENTRE_RAIL_X1,
                        y,
                        z,
                        MAIN_SIZE,
                        MAIN_WALL,
                    ),
                    "tube",
                    thickness=MAIN_WALL,
                    length=CENTRE_RAIL_X1 - CENTRE_RAIL_X0,
                )
            )

    # Narrowed end sections; the transition remains within the
    # 125 mm half-width permitted beyond x = +/-230.
    for side, x0, x1 in (
        ("rear", -295.0, -230.0),
        ("front", 230.0, 295.0),
    ):
        for level, z in (
            ("bottom", BOTTOM_RAIL_Z),
            ("top", TOP_RAIL_Z),
        ):
            for lateral, y in (("R", -105.0), ("L", 105.0)):
                result.append(
                    _part(
                        f"{side}_{level}_extension_{lateral}",
                        f"{side} {level} 30x30x2 extension {lateral}",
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

    # Four end/shoulder frames. Their upper and lower transverse
    # members sit at the edges of the usable vertical envelope.
    for station_name, x, half_width in (
        ("rear_end", -295.0, END_HALF_WIDTH),
        ("rear_shoulder", -230.0, SHOULDER_HALF_WIDTH),
        ("front_shoulder", 230.0, SHOULDER_HALF_WIDTH),
        ("front_end", 295.0, END_HALF_WIDTH),
    ):
        for level, z in (
            ("bottom", BOTTOM_RAIL_Z),
            ("top", TOP_RAIL_Z),
        ):
            result.append(
                _part(
                    f"{station_name}_{level}_cross",
                    f"{station_name} {level} crossmember",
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

        for lateral, y in (
            ("R", -half_width),
            ("L", half_width),
        ):
            result.append(
                _part(
                    f"{station_name}_upright_{lateral}",
                    f"{station_name} upright {lateral}",
                    _tube_z(
                        x,
                        y,
                        BOTTOM_RAIL_Z,
                        TOP_RAIL_Z,
                        CROSS_SIZE,
                        CROSS_WALL,
                    ),
                    "tube",
                    thickness=CROSS_WALL,
                    length=TOP_RAIL_Z - BOTTOM_RAIL_Z,
                )
            )

    # Internal stations at x = +/-75.
    # Use only the lower and upper portions of the cross section,
    # leaving the active equipment lanes open.
    for station_name, x in (
        ("rear_inner", -75.0),
        ("front_inner", 75.0),
    ):
        for level, z in (
            ("bottom", BOTTOM_RAIL_Z),
            ("top", TOP_RAIL_Z),
        ):
            result.append(
                _part(
                    f"{station_name}_{level}_cross",
                    f"{station_name} {level} crossmember",
                    _tube_y(
                        x,
                        -130.0,
                        130.0,
                        z,
                        CROSS_SIZE,
                        CROSS_WALL,
                    ),
                    "tube",
                    thickness=CROSS_WALL,
                    length=260.0,
                )
            )

        for lateral, y in (
            ("R", -130.0),
            ("L", 130.0),
        ):
            result.append(
                _part(
                    f"{station_name}_upright_{lateral}",
                    f"{station_name} upright {lateral}",
                    _tube_z(
                        x,
                        y,
                        BOTTOM_RAIL_Z,
                        TOP_RAIL_Z,
                        CROSS_SIZE,
                        CROSS_WALL,
                    ),
                    "tube",
                    thickness=CROSS_WALL,
                    length=TOP_RAIL_Z - BOTTOM_RAIL_Z,
                )
            )

    # Bearing plate interfaces: two shaft stations and four y planes.
    for x in SHAFT_X:
        for y in BEARING_Y:
            result.append(
                _part(
                    f"shaft_bearing_x{int(x):+d}_y{int(y):+d}",
                    f"UCFL208 bearing plate x={x:g}, y={y:g}",
                    _bearing_plate(x, y),
                    "laser",
                    thickness=BEARING_PLATE_THICKNESS,
                    note=(
                        "UCFL208-size mounting pattern: "
                        "144 mm pitch, 16.5 mm clearance holes, "
                        "41 mm shaft opening."
                    ),
                )
            )

    # Front and rear slider rail plates. The rails themselves are
    # purchased parts belonging to the slider module.
    for lane_name, x0, x1, z in (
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
        for side, sign in (("R", -1.0), ("L", 1.0)):
            result.append(
                _part(
                    f"{lane_name}_rail_plate_{side}",
                    f"{lane_name} HGR15 rail support {side}",
                    _rail_plate(
                        x0,
                        x1,
                        sign * 12.0 - 8.0,
                        sign * 12.0 + 8.0,
                        z,
                    ),
                    "laser",
                    thickness=RAIL_PLATE_THICKNESS,
                    note="Rail interface; slider module supplies HGR15 rail.",
                )
            )

    # Fixed rear-pin brackets for the two actuator levels.
    for lane_name, x, z in (
        ("front", FRONT_ACTUATOR_PIN_X, FRONT_LANE_Z),
        ("rear", REAR_ACTUATOR_PIN_X, REAR_LANE_Z),
    ):
        bracket = _actuator_bracket(x, ACTUATOR_Y, z)
        for index, ear in enumerate(bracket.val().Solids()):
            result.append(
                _part(
                    f"{lane_name}_actuator_rear_ear_{index + 1}",
                    f"{lane_name} actuator rear pin ear {index + 1}",
                    cq.Workplane(obj=ear),
                    "laser",
                    thickness=ACTUATOR_BRACKET_THICKNESS,
                    note="M10 transverse actuator pin.",
                )
            )

    # Corner gussets, positioned at the top and bottom of the frame.
    for station_name, x in (
        ("rear", -230.0),
        ("front", 230.0),
    ):
        for side, y, sy in (
            ("R", -130.0, 24.0),
            ("L", 130.0, -24.0),
        ):
            for level, z in (
                ("lower", LOWER_GUSSET_Z),
                ("upper", UPPER_GUSSET_Z),
            ):
                sx = 24.0 if x < 0 else -24.0
                result.append(
                    _part(
                        f"{station_name}_{side}_{level}_gusset",
                        f"{station_name} {side} {level} gusset",
                        _triangular_gusset(x, y, z, sx, sy),
                        "laser",
                        thickness=GUSSET_THICKNESS,
                    )
                )

    return result


def _bounds(solid: cq.Workplane) -> tuple[float, ...]:
    bb = solid.val().BoundingBox()
    return (
        bb.xmin,
        bb.xmax,
        bb.ymin,
        bb.ymax,
        bb.zmin,
        bb.zmax,
    )


def _inside_envelope(solid: cq.Workplane) -> bool:
    """Check the actual shape against the stepped BODY envelope."""
    bb = solid.val().BoundingBox()
    tol = GEOMETRY_TOLERANCE

    if (
        bb.xmin < -300.0 - tol
        or bb.xmax > 300.0 + tol
        or bb.zmin < Z_BOTTOM - tol
        or bb.zmax > Z_TOP + tol
    ):
        return False

    centre_region = box(
        -230.0,
        230.0,
        -Y_CENTRE_LIMIT,
        Y_CENTRE_LIMIT,
        Z_BOTTOM,
        Z_TOP,
    )
    rear_region = box(
        -300.0,
        -230.0,
        -Y_END_LIMIT,
        Y_END_LIMIT,
        Z_BOTTOM,
        Z_TOP,
    )
    front_region = box(
        230.0,
        300.0,
        -Y_END_LIMIT,
        Y_END_LIMIT,
        Z_BOTTOM,
        Z_TOP,
    )

    allowed = centre_region.union(rear_region).union(front_region)
    outside = solid.cut(allowed)
    return outside.val().Volume() <= tol


def _intersection_volume(
    a: cq.Workplane,
    b: cq.Workplane,
) -> float:
    return a.intersect(b).val().Volume()


def _lane_envelopes() -> dict[str, cq.Workplane]:
    """Conservative clearance volumes for moving components."""
    lanes: dict[str, cq.Workplane] = {}

    # Both left and right spring systems are represented.
    # The front and rear coils are bounded over their complete
    # slider travel rather than at a single nominal position.
    for side, sign in (("L", 1.0), ("R", -1.0)):
        y_coil = sign * COILOVER_Y
        y_act = sign * ACTUATOR_Y

        for lane_name, z, x0, x1, rear_pin in (
            (
                "front",
                FRONT_LANE_Z,
                FRONT_SLIDER_MIN_X,
                FRONT_SLIDER_MAX_X,
                FRONT_ACTUATOR_PIN_X,
            ),
            (
                "rear",
                REAR_LANE_Z,
                REAR_SLIDER_MIN_X,
                REAR_SLIDER_MAX_X,
                REAR_ACTUATOR_PIN_X,
            ),
        ):
            # A full rectangular swept envelope is intentionally
            # more conservative than a single coilover cylinder.
            radius = COILOVER_DIAMETER / 2.0
            lanes[f"{lane_name}_{side}_coilover"] = box(
                min(-150.0, x0) - radius,
                x1 + radius,
                y_coil - radius,
                y_coil + radius,
                z - radius,
                z + radius,
            )

            radius = ACTUATOR_DIAMETER / 2.0
            lanes[f"{lane_name}_{side}_actuator"] = box(
                rear_pin - radius,
                x1 + radius,
                y_act - radius,
                y_act + radius,
                z - radius,
                z + radius,
            )

    return lanes


def _neighbour_envelopes() -> dict[str, cq.Workplane]:
    """Frozen neighbouring module envelopes from SPEC.md."""
    return {
        "battery_pod_L": box(
            -150.0, 150.0, 155.0, 280.0, -194.0, -25.0
        ),
        "battery_pod_R": box(
            -150.0, 150.0, -280.0, -155.0, -194.0, -25.0
        ),
        "electronics_bay": box(
            -290.0, -135.0, -120.0, 120.0, -185.0, -40.0
        ),
        "pivot_tower_L": box(
            -75.0, 75.0, 150.0, 395.0, -30.0, 150.0
        ),
        "pivot_tower_R": box(
            -75.0, 75.0, -395.0, -150.0, -30.0, 150.0
        ),
    }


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
                f"{item.id}: outside stepped tunnel envelope"
            )

        bb = solid.BoundingBox()
        print(
            f"{item.id:58s} "
            f"{item.kg:8.4f} kg  "
            f"x=[{bb.xmin:7.1f},{bb.xmax:7.1f}] "
            f"y=[{bb.ymin:7.1f},{bb.ymax:7.1f}] "
            f"z=[{bb.zmin:7.1f},{bb.zmax:7.1f}]"
        )

    neighbours = _neighbour_envelopes()
    lanes = _lane_envelopes()

    for item in items:
        for name, envelope in neighbours.items():
            volume = _intersection_volume(item.solid, envelope)
            if volume > GEOMETRY_TOLERANCE:
                raise AssertionError(
                    f"{item.id} intersects neighbour {name}: "
                    f"{volume:.3f} mm^3"
                )

        for name, envelope in lanes.items():
            volume = _intersection_volume(item.solid, envelope)
            if volume > GEOMETRY_TOLERANCE:
                raise AssertionError(
                    f"{item.id} intersects protected lane {name}: "
                    f"{volume:.3f} mm^3"
                )

    # Frozen interface positions.
    assert SHAFT_X == (-30.0, 30.0)
    assert BEARING_Y == (-150.0, -20.0, 20.0, 150.0)
    assert FRONT_LANE_Z == -120.0
    assert REAR_LANE_Z == 120.0
    assert FRONT_ACTUATOR_PIN_X == -125.0
    assert REAR_ACTUATOR_PIN_X == -185.0
    assert FRONT_SLIDER_MIN_X == 175.0
    assert FRONT_SLIDER_MAX_X == 278.0
    assert REAR_SLIDER_MIN_X == 115.0
    assert REAR_SLIDER_MAX_X == 218.0
    assert UCFL208_BOLT_PITCH == 144.0

    total_mass = sum(item.kg for item in items)
    print(f"\nParts: {len(items)}")
    print(f"Tunnel frame mass: {total_mass:.3f} kg")
    print("Envelope and neighbour checks passed.")


if __name__ == "__main__":
    _validate()
