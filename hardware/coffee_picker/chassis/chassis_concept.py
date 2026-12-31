
from __future__ import annotations

import math
from typing import TypeAlias

import cadquery as cq


Part: TypeAlias = tuple[
    str, cq.Workplane, tuple[float, float, float]
]

ARM_LENGTH = 350.0
PIVOT_X = 30.0
PIVOT_Y = 340.0
UPPER_PIVOT_Z = 110.0
STEER_OFFSET_X = 60.0
WHEEL_OFFSET_Z = -265.0

WHEEL_RADIUS = 205.0
WHEEL_WIDTH = 110.0
TRACK = 680.0
WHEELBASE_MID = 880.0

LEG_MIN = -210.0
LEG_MAX = 210.0
STEER_LIMIT = 45.0

TORQUE_OUTER_RADIUS = 20.0
TORQUE_INNER_RADIUS = 16.0
LEVER_RADIUS = 120.0

FRONT_SLIDER_MIN = 175.0
FRONT_SLIDER_MAX = 278.0
REAR_SLIDER_MIN = 115.0
REAR_SLIDER_MAX = 218.0

BLACK = (0.065, 0.072, 0.080)
TYRE = (0.045, 0.050, 0.055)
DARK = (0.18, 0.20, 0.23)
STEEL = (0.42, 0.46, 0.49)
ALUMINUM = (0.78, 0.81, 0.83)
WHITE = (0.90, 0.91, 0.90)
BLUE = (0.10, 0.32, 0.78)
ORANGE = (0.96, 0.36, 0.07)
RED = (0.88, 0.08, 0.08)
YELLOW = (0.96, 0.72, 0.08)
GREEN = (0.15, 0.54, 0.20)
GLASS = (0.12, 0.23, 0.32)
GROUND = (0.45, 0.38, 0.28)

CORNERS = (
    ("FL", 1, 1),
    ("FR", 1, -1),
    ("RL", -1, 1),
    ("RR", -1, -1),
)


def box(x, y, z, center=(0, 0, 0)):
    return (
        cq.Workplane("XY")
        .box(x, y, z)
        .translate(center)
    )


def cylinder(radius, height, center, axis=(0, 0, 1)):
    direction = cq.Vector(*axis).normalized()
    origin = cq.Vector(*center) - direction * height / 2
    solid = cq.Solid.makeCylinder(
        radius, height, origin, direction
    )
    return cq.Workplane("XY").newObject([solid])


def rod(a, b, radius):
    start = cq.Vector(*a)
    end = cq.Vector(*b)
    direction = end - start
    if direction.Length < 1e-8:
        raise ValueError("Rod endpoints coincide")
    solid = cq.Solid.makeCylinder(
        radius,
        direction.Length,
        start,
        direction.normalized(),
    )
    return cq.Workplane("XY").newObject([solid])


def hollow_rod(a, b, outer_radius, inner_radius):
    return rod(a, b, outer_radius).cut(
        rod(a, b, inner_radius)
    )


def ring(outer_radius, inner_radius, height, center, axis=(0, 0, 1)):
    return cylinder(
        outer_radius, height, center, axis
    ).cut(
        cylinder(
            inner_radius, height + 2, center, axis
        )
    )


def square_tube(length, width, height, wall, center):
    outer = box(length, width, height, center)
    inner = box(
        length + 2,
        width - 2 * wall,
        height - 2 * wall,
        center,
    )
    return outer.cut(inner)


def sphere(radius, center):
    return cq.Workplane("XY").sphere(radius).translate(center)


def add(parts, name, shape, color):
    solids = shape.solids().vals()
    if not solids:
        raise ValueError(f"{name}: no solids")
    for solid in solids:
        if not solid.isValid():
            raise ValueError(f"{name}: invalid solid")
    parts.append((name, shape, color))


def fuse(shapes):
    if not shapes:
        raise ValueError("Empty fusion")
    result = shapes[0]
    for shape in shapes[1:]:
        result = result.union(shape)
    return result


def transform(shape, sx=1, sy=1):
    result = shape
    if sx < 0:
        result = result.mirror("YZ", union=False)
    if sy < 0:
        result = result.mirror("XZ", union=False)
    return result


def world(shape, height):
    return shape.translate((0, 0, height))


def corner_pose(leg, sx, sy):
    q = math.asin(leg / ARM_LENGTH)
    px = sx * PIVOT_X
    py = sy * PIVOT_Y
    outer_x = sx * (
        PIVOT_X + ARM_LENGTH * math.cos(q)
    )
    outer_z = leg
    wheel_x = outer_x + sx * STEER_OFFSET_X
    wheel_z = outer_z + WHEEL_OFFSET_Z
    return q, px, py, outer_x, outer_z, wheel_x, wheel_z


def oriented_wheel(shape, center, angle):
    return (
        shape.rotate(
            (0, 0, 0),
            (0, 0, 1),
            angle,
        )
        .translate(center)
    )


def beam_between(a, b, width, depth):
    va = cq.Vector(*a)
    vb = cq.Vector(*b)
    delta = vb - va
    midpoint = (va + vb) * 0.5
    length = delta.Length
    direction = delta.normalized()
    z_axis = cq.Vector(0, 0, 1)
    rotation_axis = z_axis.cross(direction)
    angle = math.degrees(
        math.acos(max(-1, min(1, z_axis.dot(direction))))
    )
    result = box(width, depth, length)
    if rotation_axis.Length > 1e-8:
        result = result.rotate(
            (0, 0, 0),
            rotation_axis.toTuple(),
            angle,
        )
    elif direction.z < 0:
        result = result.rotate(
            (0, 0, 0), (1, 0, 0), 180
        )
    return result.translate(midpoint.toTuple())


def helix_spring(a, b, coil_radius=24, wire_radius=4, turns=7):
    start = cq.Vector(*a)
    end = cq.Vector(*b)
    delta = end - start
    length = delta.Length
    direction = delta.normalized()

    reference = cq.Vector(0, 1, 0)
    if abs(direction.dot(reference)) > 0.95:
        reference = cq.Vector(1, 0, 0)

    u = direction.cross(reference).normalized()
    v = direction.cross(u).normalized()

    points = []
    samples = turns * 16 + 1
    for i in range(samples):
        t = i / (samples - 1)
        angle = 2 * math.pi * turns * t
        p = (
            start
            + direction * (length * t)
            + u * (coil_radius * math.cos(angle))
            + v * (coil_radius * math.sin(angle))
        )
        points.append(p)

    edge = cq.Edge.makeSpline(points)
    path = cq.Wire.assembleEdges([edge])
    section = cq.Workplane(
        cq.Plane(origin=points[0], normal=direction)
    ).circle(wire_radius)

    return section.sweep(
        cq.Workplane("XY").newObject([path]),
        isFrenet=True,
    )


def make_tunnel(parts):
    for y in (-130, 130):
        for z in (-174, 145):
            add(
                parts,
                f"body_tunnel_long_{y}_{z}",
                square_tube(
                    460, 30, 30, 3,
                    (0, y, z),
                ),
                WHITE,
            )

    for x in (-210, 210):
        for y in (-130, 130):
            add(
                parts,
                f"body_tunnel_upright_{x}_{y}",
                square_tube(
                    30, 30, 319, 3,
                    (x, y, -14.5),
                ),
                WHITE,
            )

    for x in (-210, 210):
        for z in (-174, 145):
            add(
                parts,
                f"body_tunnel_cross_{x}_{z}",
                square_tube(
                    30, 260, 30, 3,
                    (x, 0, z),
                ),
                WHITE,
            )

    for x in (-265, 265):
        add(
            parts,
            f"body_tunnel_end_{x}",
            square_tube(
                70, 220, 35, 3,
                (x, 0, -145),
            ),
            WHITE,
        )

    add(
        parts,
        "body_skid_plate",
        box(590, 245, 6, (0, 0, -191)),
        STEEL,
    )

    for y in (-120, 120):
        add(
            parts,
            f"body_skid_rail_{y}",
            box(560, 12, 20, (0, y, -179)),
            DARK,
        )


def make_pivot_towers(parts):
    for sx in (1, -1):
        for sy in (1, -1):
            label = (
                ("F" if sx > 0 else "R")
                + ("L" if sy > 0 else "R")
            )

            px = sx * PIVOT_X
            py = sy * PIVOT_Y

            add(
                parts,
                f"body_{label}_tower_base",
                box(95, 235, 12, (px, sy * 272.5, -24)),
                STEEL,
            )

            for yy in (sy * 285, sy * 390):
                add(
                    parts,
                    f"body_{label}_tower_plate_{int(yy)}",
                    box(12, 105, 170, (px, yy, 65)),
                    WHITE,
                )

            add(
                parts,
                f"body_{label}_tower_bridge",
                box(95, 225, 12, (px, sy * 277.5, 144)),
                WHITE,
            )

            for z in (0, UPPER_PIVOT_Z):
                add(
                    parts,
                    f"body_{label}_pivot_bearing_{z}",
                    cylinder(
                        27, 28,
                        (px, py, z),
                        (0, 1, 0),
                    ),
                    STEEL,
                )


def make_battery_pods(parts):
    for sy, name in ((1, "left"), (-1, "right")):
        cy = sy * 217.5

        add(
            parts,
            f"body_battery_pod_{name}",
            box(300, 125, 169, (0, cy, -109.5)),
            BLACK,
        )

        add(
            parts,
            f"body_battery_lid_{name}",
            box(296, 121, 5, (0, cy, -22.5)),
            DARK,
        )

        for x in (-105, 105):
            add(
                parts,
                f"body_battery_strap_{name}_{x}",
                box(20, 130, 5, (x, cy, -20)),
                STEEL,
            )


def make_electronics(parts):
    add(
        parts,
        "body_electronics_bay",
        box(155, 240, 145, (-212.5, 0, -112.5)),
        BLACK,
    )

    add(
        parts,
        "body_electronics_lid",
        box(151, 236, 5, (-212.5, 0, -37.5)),
        ALUMINUM,
    )

    for y in (-95, 95):
        add(
            parts,
            f"body_electronics_connector_{y}",
            cylinder(
                12, 18,
                (-133, y, -90),
                (1, 0, 0),
            ),
            ORANGE,
        )


def make_payload_deck(parts):
    deck = box(560, 300, 10, (0, 0, 170))

    for x in range(-240, 241, 80):
        for y in range(-120, 121, 80):
            deck = deck.cut(
                cylinder(4.25, 14, (x, y, 170))
            )

    add(parts, "body_payload_deck", deck, ALUMINUM)

    for y in (-125, 125):
        add(
            parts,
            f"body_deck_support_{y}",
            square_tube(
                520, 25, 25, 3,
                (0, y, 147.5),
            ),
            WHITE,
        )


def make_bumpers(parts):
    for sx, name in ((1, "front"), (-1, "rear")):
        x = sx * 310

        add(
            parts,
            f"body_{name}_bumper",
            box(35, 440, 55, (x, 0, -105)),
            DARK,
        )

        add(
            parts,
            f"body_{name}_tow_eye",
            ring(
                27, 15, 12,
                (x + sx * 26, 0, -105),
                (0, 1, 0),
            ),
            STEEL,
        )

        add(
            parts,
            f"body_{name}_estop_base",
            box(55, 55, 20, (sx * 255, -85, 185)),
            YELLOW,
        )

        add(
            parts,
            f"body_{name}_estop",
            cylinder(
                22, 24,
                (sx * 255, -85, 207),
            ),
            RED,
        )

    add(
        parts,
        "body_beacon_stem",
        cylinder(10, 65, (-220, 0, 205)),
        STEEL,
    )

    add(
        parts,
        "body_beacon",
        cylinder(24, 48, (-220, 0, 262)),
        ORANGE,
    )


def make_corner(parts, label, sx, sy, leg, steer_angle):
    q, px, py, ox, oz, wx, wz = corner_pose(
        leg, sx, sy
    )

    pivot_lower = (px, py, 0)
    pivot_upper = (px, py, UPPER_PIVOT_Z)
    outer_lower = (ox, py, oz)
    outer_upper = (ox, py, oz + UPPER_PIVOT_Z)

    arm_y = sy * 340

    lower = beam_between(
        (px, arm_y, 0),
        (ox, arm_y, oz),
        54, 85,
    )
    upper = beam_between(
        (px, arm_y, UPPER_PIVOT_Z),
        (ox, arm_y, oz + UPPER_PIVOT_Z),
        46, 70,
    )

    add(
        parts,
        f"{label}_lower_arm",
        lower,
        BLUE,
    )
    add(
        parts,
        f"{label}_upper_arm",
        upper,
        BLUE,
    )

    for name, point in (
        ("lower_inner", pivot_lower),
        ("lower_outer", outer_lower),
        ("upper_inner", pivot_upper),
        ("upper_outer", outer_upper),
    ):
        add(
            parts,
            f"{label}_{name}_pin",
            cylinder(
                17, 112, point, (0, 1, 0)
            ),
            STEEL,
        )

    housing = box(
        90, 100, 160,
        (
            ox + sx * 35,
            py,
            oz + 50,
        ),
    )

    add(
        parts,
        f"{label}_steering_housing",
        housing,
        WHITE,
    )

    steer_x = ox + sx * STEER_OFFSET_X

    add(
        parts,
        f"{label}_kingpin",
        cylinder(
            20, 175,
            (steer_x, py, oz + 50),
        ),
        STEEL,
    )

    for z in (oz - 15, oz + 115):
        add(
            parts,
            f"{label}_kingpin_bearing_{z:.0f}",
            ring(
                30, 20, 18,
                (steer_x, py, z),
            ),
            DARK,
        )

    add(
        parts,
        f"{label}_steering_motor",
        cylinder(
            35, 65,
            (steer_x, py, oz + 163),
        ),
        BLACK,
    )

    add(
        parts,
        f"{label}_steering_motor_cap",
        cylinder(
            36, 8,
            (steer_x, py, oz + 200),
        ),
        STEEL,
    )

    wheel_center = (wx, py, wz)

    fork_center = (
        wx - sx * 30,
        py,
        wz + 135,
    )

    fork = box(
        35, 20, 270,
        fork_center,
    )

    fork = fork.union(
        box(
            90, 20, 25,
            (wx - sx * 25, py, wz + 270),
        )
    )

    fork = fork.union(
        box(
            55, 20, 40,
            (wx - sx * 10, py, wz),
        )
    )

    fork = fork.rotate(
        wheel_center,
        (wx, py, wz + 1),
        steer_angle,
    )

    add(
        parts,
        f"{label}_steering_fork",
        fork,
        WHITE,
    )

    tyre = ring(
        WHEEL_RADIUS, 108, WHEEL_WIDTH,
        (0, 0, 0),
        (0, 1, 0),
    )

    tyre = oriented_wheel(
        tyre, wheel_center, steer_angle
    )

    add(
        parts,
        f"{label}_tyre",
        tyre,
        TYRE,
    )

    rim = ring(
        110, 46, 112,
        (0, 0, 0),
        (0, 1, 0),
    )

    add(
        parts,
        f"{label}_wheel_rim",
        oriented_wheel(
            rim, wheel_center, steer_angle
        ),
        STEEL,
    )

    hub = cylinder(
        50, 120,
        (0, 0, 0),
        (0, 1, 0),
    )

    add(
        parts,
        f"{label}_wheel_hub",
        oriented_wheel(
            hub, wheel_center, steer_angle
        ),
        DARK,
    )

    lugs = []
    for i in range(24):
        angle = 2 * math.pi * i / 24
        cx = WHEEL_RADIUS * math.sin(angle)
        cz = WHEEL_RADIUS * math.cos(angle)

        lug = box(
            33, 108, 12,
            (cx, 0, cz),
        )
        lug = lug.rotate(
            (cx, 0, cz),
            (cx, 1, cz),
            math.degrees(angle),
        )
        lugs.append(lug)

    lug_shape = fuse(lugs)
    add(
        parts,
        f"{label}_tyre_lugs",
        oriented_wheel(
            lug_shape, wheel_center, steer_angle
        ),
        TYRE,
    )

    motor_y = py - sy * 120

    drive_motor = cylinder(
        65, 140,
        (wx, motor_y, wz),
        (0, 1, 0),
    )

    drive_motor = drive_motor.rotate(
        wheel_center,
        (wx, py, wz + 1),
        steer_angle,
    )

    add(
        parts,
        f"{label}_drive_motor",
        drive_motor,
        BLACK,
    )

    brake_y = py - sy * 195
    brake = cylinder(
        58, 35,
        (wx, brake_y, wz),
        (0, 1, 0),
    )

    brake = brake.rotate(
        wheel_center,
        (wx, py, wz + 1),
        steer_angle,
    )

    add(
        parts,
        f"{label}_fail_safe_brake",
        brake,
        DARK,
    )

    shaft_end_y = sy * 20
    shaft_start_y = py

    shaft = hollow_rod(
        (px, shaft_start_y, 0),
        (px, shaft_end_y, 0),
        TORQUE_OUTER_RADIUS,
        TORQUE_INNER_RADIUS,
    )

    add(
        parts,
        f"{label}_torque_shaft",
        shaft,
        STEEL,
    )

    lane_y = sy * 40

    if sx > 0:
        lever_end = (
            px + LEVER_RADIUS * math.sin(q),
            lane_y,
            -LEVER_RADIUS * math.cos(q),
        )
        slider_min = FRONT_SLIDER_MIN
        slider_max = FRONT_SLIDER_MAX
        slider_z = -120.0
    else:
        lever_end = (
            px + LEVER_RADIUS * math.sin(q),
            lane_y,
            LEVER_RADIUS * math.cos(q),
        )
        slider_min = REAR_SLIDER_MIN
        slider_max = REAR_SLIDER_MAX
        slider_z = 120.0

    lever_start = (px, lane_y, 0)

    add(
        parts,
        f"{label}_torque_lever",
        beam_between(
            lever_start, lever_end, 24, 16
        ),
        BLUE,
    )

    add(
        parts,
        f"{label}_lever_eye",
        cylinder(
            14, 28, lever_end, (0, 1, 0)
        ),
        STEEL,
    )

    fraction = (
        (leg - LEG_MIN) / (LEG_MAX - LEG_MIN)
    )
    slider_x = (
        slider_max
        - fraction * (slider_max - slider_min)
    )

    slider_eye = (
        slider_x,
        lane_y,
        slider_z,
    )

    rail_center_x = (
        slider_min + slider_max
    ) / 2

    add(
        parts,
        f"{label}_slider_rail",
        box(
            slider_max - slider_min + 50,
            15,
            12,
            (rail_center_x, lane_y, slider_z - 22),
        ),
        STEEL,
    )

    add(
        parts,
        f"{label}_slider_block",
        box(
            48, 48, 32,
            (slider_x, lane_y + sy * 32, slider_z),
        ),
        ORANGE,
    )

    add(
        parts,
        f"{label}_slider_spring_eye",
        cylinder(
            12, 24, slider_eye, (0, 1, 0)
        ),
        STEEL,
    )

    coil_start = cq.Vector(*lever_end)
    coil_end = cq.Vector(*slider_eye)
    coil_delta = coil_end - coil_start
    coil_length = coil_delta.Length

    coil_axis = coil_delta.normalized()
    shock_start = coil_start + coil_axis * 18
    shock_end = coil_end - coil_axis * 18

    add(
        parts,
        f"{label}_coilover_body",
        rod(
            shock_start.toTuple(),
            (
                shock_start
                + coil_axis * min(125, coil_length * 0.55)
            ).toTuple(),
            17,
        ),
        DARK,
    )

    add(
        parts,
        f"{label}_coilover_rod",
        rod(
            (
                shock_start
                + coil_axis * min(90, coil_length * 0.4)
            ).toTuple(),
            shock_end.toTuple(),
            9,
        ),
        STEEL,
    )

    spring_start = (
        coil_start + coil_axis * 25
    ).toTuple()
    spring_end = (
        coil_end - coil_axis * 25
    ).toTuple()

    if coil_length > 70:
        add(
            parts,
            f"{label}_coilover_red_helix",
            helix_spring(
                spring_start,
                spring_end,
                coil_radius=24,
                wire_radius=3.5,
                turns=7,
            ),
            RED,
        )

    actuator_y = sy * 105
    fixed_x = slider_min - 300

    actuator_fixed = (
        fixed_x,
        actuator_y,
        slider_z,
    )
    actuator_moving = (
        slider_x,
        actuator_y,
        slider_z,
    )

    actuator_body_end = (
        fixed_x + 210,
        actuator_y,
        slider_z,
    )

    add(
        parts,
        f"{label}_actuator_body",
        rod(
            actuator_fixed,
            actuator_body_end,
            30,
        ),
        ORANGE,
    )

    add(
        parts,
        f"{label}_actuator_rod",
        rod(
            (
                fixed_x + 185,
                actuator_y,
                slider_z,
            ),
            actuator_moving,
            13,
        ),
        STEEL,
    )

    add(
        parts,
        f"{label}_actuator_fixed_eye",
        cylinder(
            16, 32,
            actuator_fixed,
            (0, 1, 0),
        ),
        STEEL,
    )

    add(
        parts,
        f"{label}_actuator_slider_eye",
        cylinder(
            16, 32,
            actuator_moving,
            (0, 1, 0),
        ),
        STEEL,
    )


def _validate_poses(legs, steer):
    if len(legs) != 4 or len(steer) != 4:
        raise ValueError("Four leg and steering values required")

    leg_values = tuple(float(value) for value in legs)
    steer_values = tuple(float(value) for value in steer)

    for value in leg_values:
        if not LEG_MIN <= value <= LEG_MAX:
            raise ValueError(
                f"Leg position {value} outside "
                f"{LEG_MIN}..{LEG_MAX}"
            )

    for value in steer_values:
        if not -STEER_LIMIT <= value <= STEER_LIMIT:
            raise ValueError(
                f"Steering angle {value} outside "
                f"+/-{STEER_LIMIT}"
            )

    return leg_values, steer_values


def _body_height(legs):
    return (
        WHEEL_RADIUS
        - min(float(v) + WHEEL_OFFSET_Z for v in legs)
    )


def build(
    legs=(126, 126, 126, 126),
    steer=(0, 0, 0, 0),
) -> list[Part]:
    leg_values, steer_values = _validate_poses(
        legs, steer
    )

    parts: list[Part] = []

    make_tunnel(parts)
    make_pivot_towers(parts)
    make_battery_pods(parts)
    make_electronics(parts)
    make_payload_deck(parts)
    make_bumpers(parts)

    for (label, sx, sy), leg, angle in zip(
        CORNERS, leg_values, steer_values
    ):
        make_corner(
            parts,
            label,
            sx,
            sy,
            leg,
            angle,
        )

    height = _body_height(leg_values)

    result = [
        (name, world(shape, height), color)
        for name, shape, color in parts
    ]

    count = sum(
        len(shape.solids().vals())
        for _, shape, _ in result
    )

    if count >= 500:
        raise ValueError(
            f"Chassis exceeds 500 solids: {count}"
        )

    return result


def ground(legs) -> list[Part]:
    leg_values, _ = _validate_poses(
        legs, (0, 0, 0, 0)
    )

    height = _body_height(leg_values)
    parts: list[Part] = []

    for (label, sx, sy), leg in zip(
        CORNERS, leg_values
    ):
        _, _, py, _, _, wx, wz = corner_pose(
            leg, sx, sy
        )

        contact_z = (
            wz + height - WHEEL_RADIUS
        )

        block_height = 100 + contact_z

        add(
            parts,
            f"ground_{label}",
            box(
                330,
                250,
                block_height,
                (
                    wx,
                    py,
                    contact_z - block_height / 2,
                ),
            ),
            GROUND,
        )

    return parts


def _bbox_distance(a, b):
    dx = max(
        0,
        a.xmin - b.xmax,
        b.xmin - a.xmax,
    )
    dy = max(
        0,
        a.ymin - b.ymax,
        b.ymin - a.ymax,
    )
    dz = max(
        0,
        a.zmin - b.zmax,
        b.zmin - a.zmax,
    )
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _clearance(parts):
    body = [
        solid
        for name, shape, _ in parts
        if name.startswith("body_")
        for solid in shape.solids().vals()
    ]

    moving = [
        solid
        for name, shape, _ in parts
        if name.startswith(("FL_", "FR_", "RL_", "RR_"))
        and any(
            token in name
            for token in (
                "lower_arm",
                "upper_arm",
                "steering_housing",
                "steering_fork",
                "tyre",
                "wheel_rim",
                "wheel_hub",
                "drive_motor",
                "fail_safe_brake",
                "steering_motor",
            )
        )
        for solid in shape.solids().vals()
    ]

    if not body or not moving:
        raise ValueError("Missing clearance geometry")

    minimum = float("inf")

    for a in moving:
        ab = a.BoundingBox()
        for b in body:
            bb = b.BoundingBox()
            lower_bound = _bbox_distance(ab, bb)
            if lower_bound >= minimum:
                continue
            distance = a.distToShape(b)[0]
            minimum = min(minimum, distance)

    return minimum


def _report(parts):
    count = 0

    for name, shape, color in parts:
        solids = shape.solids().vals()

        if not solids:
            raise ValueError(f"No solid: {name}")

        for solid in solids:
            if not solid.isValid():
                raise ValueError(
                    f"Invalid solid: {name}"
                )

            bb = solid.BoundingBox()

            print(
                f"{name:42s} "
                f"volume={solid.Volume():14.1f} mm3 "
                f"bbox=({bb.xmin:.1f},"
                f"{bb.ymin:.1f},"
                f"{bb.zmin:.1f})"
                f"..({bb.xmax:.1f},"
                f"{bb.ymax:.1f},"
                f"{bb.zmax:.1f})"
            )

            count += 1

    print(f"Total solids: {count}")


if __name__ == "__main__":
    print("CHASSIS CONCEPT")
    _report(build())

    print("\nGROUND")
    _report(ground((126, 126, 126, 126)))

    poses = (
        ("all_low", (126, 126, 126, 126)),
        ("all_high", (-174, -174, -174, -174)),
        ("left_right", (126, -174, 126, -174)),
        ("diagonal", (126, -174, -174, 126)),
    )

    print("\nMOVING CORNER / BODY CLEARANCE")

    for pose_name, legs in poses:
        for angle in (0, 45):
            steering = (angle,) * 4
            model = build(legs, steering)
            clearance = _clearance(model)

            print(
                f"{pose_name:16s} "
                f"steer={angle:2d} deg "
                f"minimum_distance={clearance:.3f} mm"
            )
