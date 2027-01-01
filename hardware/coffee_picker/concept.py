
from __future__ import annotations

import math
import random

import cadquery as cq

MM = 1.0
TRACK_X = 950.0
TRACK_Y = 150.0
TRACK_Z = 300.0
TRACK_CENTERS = (-300.0, 300.0)
MAST_X = (230.0, -230.0)
MAST_TOP = 1800.0
MAST_BOTTOM = 290.0
BOOM_LENGTH = 730.0
BOOM_OFFSET = 95.0
BOOM_R0 = -470.0
BOOM_STROKE = 550.0
FUNNEL_DROP = 110.0

BLACK = (0.075, 0.085, 0.095)
RUBBER = (0.055, 0.060, 0.065)
DARK = (0.17, 0.19, 0.21)
STEEL = (0.39, 0.43, 0.46)
ALUMINUM = (0.77, 0.80, 0.82)
WHITE = (0.88, 0.90, 0.89)
ORANGE = (0.96, 0.30, 0.07)
RED = (0.85, 0.08, 0.06)
GREEN = (0.12, 0.43, 0.14)
LEAF = (0.12, 0.37, 0.12)
WOOD = (0.36, 0.23, 0.13)
GLASS = (0.12, 0.23, 0.30)
YELLOW = (0.95, 0.68, 0.08)

Part = tuple[str, cq.Workplane, tuple[float, float, float]]


def box(x, y, z, center=(0, 0, 0)):
    return cq.Workplane("XY").box(x, y, z).translate(center)


def cylinder(radius, height, center, axis=(0, 0, 1)):
    p = cq.Vector(*center)
    d = cq.Vector(*axis).normalized()
    start = p - d * (height / 2)
    return cq.Workplane("XY").newObject(
        [cq.Solid.makeCylinder(radius, height, start, d)]
    )


def sphere(radius, center):
    return cq.Workplane("XY").sphere(radius).translate(center)


def rod(a, b, radius):
    a, b = cq.Vector(*a), cq.Vector(*b)
    d = b - a
    return cq.Workplane("XY").newObject(
        [cq.Solid.makeCylinder(radius, d.Length, a, d.normalized())]
    )


def tube(a, b, outer, inner):
    return rod(a, b, outer).cut(rod(a, b, inner))


def polygon(points, thickness, z):
    return (
        cq.Workplane("XY")
        .polyline(points)
        .close()
        .extrude(thickness)
        .translate((0, 0, z))
    )


def line_sweep(points, radius):
    vectors = [cq.Vector(*p) for p in points]
    edge = cq.Edge.makeSpline(vectors)
    path = cq.Wire.assembleEdges([edge])
    tangent = vectors[1] - vectors[0]
    section = cq.Workplane(
        cq.Plane(origin=vectors[0], normal=tangent)
    ).circle(radius)
    return section.sweep(
        cq.Workplane("XY").newObject([path]),
        isFrenet=True,
    )


def add(parts, name, shape, color):
    solids = shape.solids().vals()
    if not solids:
        raise ValueError(f"{name}: no solids")
    parts.append((name, shape, color))


def rotate_arm(shape, mast_x, yaw):
    return (
        shape.rotate((0, 0, 0), (0, 0, 1), yaw)
        .translate((mast_x, 0, 0))
    )


def arm_point(mast_x, yaw, r, side, z):
    t = math.radians(yaw)
    return (
        mast_x - r * math.sin(t) + side * math.cos(t),
        r * math.cos(t) + side * math.sin(t),
        z,
    )


def track_loop():
    radius = 115.0
    half = (TRACK_X - 2 * radius) / 2
    points = []
    for i in range(17):
        t = -math.pi / 2 + math.pi * i / 16
        points.append((half + radius * math.cos(t),
                       radius + radius * math.sin(t)))
    for i in range(17):
        t = math.pi / 2 + math.pi * i / 16
        points.append((-half + radius * math.cos(t),
                       radius + radius * math.sin(t)))
    return points


def make_tracks(parts):
    for side, cy in (("right", -300.0), ("left", 300.0)):
        outline = track_loop()
        outer = (
            cq.Workplane("XZ")
            .polyline(outline)
            .close()
            .extrude(TRACK_Y / 2, both=True)
            .translate((0, cy, 35))
        )
        inner = (
            cq.Workplane("XZ")
            .polyline([(x * 0.94, 115 + (z - 115) * 0.66)
                       for x, z in outline])
            .close()
            .extrude(51, both=True)
            .translate((0, cy, 35))
        )
        belt = outer.cut(inner)
        add(parts, f"{side}_rubber_track", belt, RUBBER)

        for i in range(15):
            x = -420 + i * 60
            grouser = box(19, 150, 12, (x, cy, 31))
            add(parts, f"{side}_grouser_{i:02d}", grouser, DARK)

        for label, x in (("rear_sprocket", -360),
                         ("front_idler", 360)):
            wheel = cylinder(96, 125, (x, cy, 150), (0, 1, 0))
            add(parts, f"{side}_{label}", wheel, STEEL)
            hub = cylinder(35, 133, (x, cy, 150), (0, 1, 0))
            add(parts, f"{side}_{label}_hub", hub, DARK)

        for i, x in enumerate((-225, -75, 75, 225)):
            roller = cylinder(55, 125, (x, cy, 98), (0, 1, 0))
            add(parts, f"{side}_road_roller_{i}", roller, STEEL)


def make_base(parts):
    for y in (-195, 195):
        add(parts, f"frame_long_{y}", box(860, 40, 40, (0, y, 175)), STEEL)
    for x in (-410, 0, 410):
        add(parts, f"frame_cross_{x}", box(40, 430, 40, (x, 0, 175)), STEEL)

    for y in (-300, 300):
        for x in (-300, 300):
            add(parts, f"track_mount_{x}_{y}",
                box(90, 190, 35, (x, y * 0.72, 180)), DARK)

    add(parts, "battery_pack", box(400, 300, 105, (0, 0, 222)), BLACK)
    add(parts, "battery_top", box(390, 290, 5, (0, 0, 277)), STEEL)

    add(parts, "deck", box(860, 430, 12, (0, 0, 290)), DARK)
    add(parts, "left_side_cover", box(800, 5, 98, (0, 212, 232)), BLACK)
    add(parts, "right_side_cover", box(800, 5, 98, (0, -212, 232)), BLACK)
    add(parts, "rear_cover", box(5, 425, 98, (-425, 0, 232)), BLACK)

    front_cover = (
        cq.Workplane("YZ")
        .polyline([(-212, 190), (212, 190),
                   (212, 285), (-212, 285)])
        .close()
        .extrude(5)
        .translate((425, 0, 0))
    )
    add(parts, "front_cover", front_cover, BLACK)

    add(parts, "front_slope",
        box(95, 425, 5, (385, 0, 290)).rotate(
            (385, 0, 290), (385, 1, 290), -12
        ), BLACK)


def make_mast(parts, index, x):
    tag = f"{index}_mast"
    add(parts, f"{tag}_profile",
        box(80, 80, MAST_TOP - MAST_BOTTOM,
            (x, 0, (MAST_TOP + MAST_BOTTOM) / 2)), ALUMINUM)

    add(parts, f"{tag}_foot",
        box(160, 160, 14, (x, 0, 304)), STEEL)

    for i, (dx, dy) in enumerate(((1, 0), (-1, 0),
                                  (0, 1), (0, -1))):
        if dx:
            g = box(70, 8, 100, (x + dx * 52, 0, 357))
        else:
            g = box(8, 70, 100, (x, dy * 52, 357))
        add(parts, f"{tag}_gusset_{i}", g, STEEL)

    for face, dy in (("left", 42), ("right", -42)):
        add(parts, f"{tag}_rail_{face}",
            box(19, 13, 1300, (x, dy, 1050)), STEEL)

    add(parts, f"{tag}_top_cap",
        box(108, 108, 24, (x, 0, 1812)), DARK)
    add(parts, f"{tag}_top_motor",
        cylinder(39, 70, (x, 0, 1859)), BLACK)
    add(parts, f"{tag}_motor_shaft",
        cylinder(10, 12, (x, 0, 1899)), STEEL)


def make_bin(parts):
    cx = 0
    bottom = 302
    top = 562
    add(parts, "fruit_bin_bottom",
        box(340, 480, 8, (cx, 0, bottom + 4)), DARK)
    for y in (-236, 236):
        add(parts, f"fruit_bin_side_{y}",
            box(340, 8, 252, (cx, y, 436)), ALUMINUM)
    for x in (-166, 166):
        add(parts, f"fruit_bin_end_{x}",
            box(8, 464, 252, (x, 0, 436)), ALUMINUM)
    add(parts, "fruit_bin_rim",
        box(340, 480, 8, (0, 0, top)).cut(
            box(324, 464, 12, (0, 0, top))
        ), STEEL)


def make_electronics(parts):
    add(parts, "electronics_enclosure",
        box(170, 400, 200, (-350, 0, 400)), WHITE)
    add(parts, "electronics_door",
        box(5, 370, 170, (-262, 0, 400)), ALUMINUM)
    add(parts, "electronics_latch",
        cylinder(11, 8, (-255, 135, 400), (1, 0, 0)), BLACK)

    add(parts, "beacon_stem",
        cylinder(10, 60, (-350, 0, 530)), DARK)
    add(parts, "beacon",
        cylinder(23, 48, (-350, 0, 583)), ORANGE)

    for label, x in (("rear", -390), ("front", 390)):
        add(parts, f"{label}_estop_mount",
            box(55, 55, 25, (x, -155, 315)), YELLOW)
        add(parts, f"{label}_estop_button",
            cylinder(22, 25, (x, -155, 340)), RED)

    add(parts, "lidar_bracket",
        box(90, 80, 65, (440, 0, 337)), STEEL)
    add(parts, "lidar",
        cylinder(37.5, 45, (440, 0, 392)), BLACK)
    add(parts, "lidar_window",
        cylinder(36, 17, (440, 0, 397)), GLASS)


def make_arm(parts, label, x, pose):
    lift, yaw, reach, pitch, roll = map(float, pose)
    if not 400 <= lift <= 1620:
        raise ValueError(f"{label}: lift outside 400..1620")
    if not 0 <= reach <= BOOM_STROKE:
        raise ValueError(f"{label}: reach outside 0..550")

    tag = f"{label}_arm"
    add(parts, f"{tag}_lift_carriage",
        box(150, 150, 180, (x, 0, lift - 5)).cut(
            box(82, 82, 184, (x, 0, lift - 5))
        ), WHITE)

    add(parts, f"{tag}_yaw_ring",
        cylinder(95, 40, (x, 0, lift + 105)).cut(
            cylinder(41, 44, (x, 0, lift + 105))
        ), STEEL)

    def place(shape):
        return rotate_arm(shape, x, yaw)

    add(parts, f"{tag}_boom_guide",
        place(box(200, 80, 65, (BOOM_OFFSET, 0, lift + 155)).cut(
            box(202, 28, 28, (BOOM_OFFSET, 0, lift + 155))
        )), ALUMINUM)

    r0 = BOOM_R0 + reach
    r1 = r0 + BOOM_LENGTH
    boom = box(25, BOOM_LENGTH, 25,
               (BOOM_OFFSET, (r0 + r1) / 2, lift + 155))
    add(parts, f"{tag}_telescopic_boom", place(boom), WHITE)

    add(parts, f"{tag}_boom_end",
        place(box(32, 35, 32,
                  (BOOM_OFFSET, r1, lift + 155))), STEEL)

    wrist_r = r1 + 22
    wrist_z = lift + 155
    wrist_base = (BOOM_OFFSET, wrist_r, wrist_z)

    add(parts, f"{tag}_pitch_joint",
        place(box(40, 50, 40, wrist_base)), DARK)

    add(parts, f"{tag}_pitch_axle",
        place(cylinder(13, 48, wrist_base, (1, 0, 0))), STEEL)

    pitch_rad = math.radians(pitch)
    axis = (0, math.cos(pitch_rad), math.sin(pitch_rad))

    motor_start = (
        BOOM_OFFSET,
        wrist_r + axis[1] * 38,
        wrist_z + axis[2] * 38,
    )
    motor_end = (
        BOOM_OFFSET,
        wrist_r + axis[1] * 76,
        wrist_z + axis[2] * 76,
    )
    add(parts, f"{tag}_roll_motor",
        place(rod(motor_start, motor_end, 18)), BLACK)

    head_start = motor_end
    head_end = (
        BOOM_OFFSET,
        wrist_r + axis[1] * 89,
        wrist_z + axis[2] * 89,
    )
    add(parts, f"{tag}_picking_head",
        place(rod(head_start, head_end, 12)), STEEL)

    roll_rad = math.radians(roll)
    for i in range(3):
        a = roll_rad + i * 2 * math.pi / 3
        dx = 16 * math.cos(a)
        dz = 16 * math.sin(a)
        start = (BOOM_OFFSET + dx,
                 head_end[1],
                 head_end[2] + dz)
        end = (BOOM_OFFSET + dx * 0.8,
               head_end[1] + axis[1] * 48,
               head_end[2] + axis[2] * 48 + dz * 0.8)
        add(parts, f"{tag}_finger_{i}",
            place(rod(start, end, 4)), STEEL)
        add(parts, f"{tag}_finger_pad_{i}",
            place(sphere(6, end)), ORANGE)

    camera_r = wrist_r - 14
    add(parts, f"{tag}_wrist_camera",
        place(box(42, 23, 42,
                  (BOOM_OFFSET, camera_r, wrist_z + 43))), BLACK)
    add(parts, f"{tag}_wrist_lens",
        place(cylinder(10, 5,
                       (BOOM_OFFSET, camera_r + 13, wrist_z + 43),
                       (0, 1, 0))), GLASS)

    add(parts, f"{tag}_carriage_camera_mount",
        place(box(55, 35, 25, (0, 92, lift + 30))), STEEL)
    add(parts, f"{tag}_carriage_depth_camera",
        place(box(65, 36, 40, (0, 112, lift + 50))), BLACK)

    for i, dx in enumerate((-50, 50)):
        add(parts, f"{tag}_led_bar_{i}",
            place(box(15, 25, 110,
                      (dx, 100, lift + 40))), WHITE)

    funnel_z = lift + 155 - FUNNEL_DROP
    add(parts, f"{tag}_funnel_bracket",
        place(box(25, 235, 15,
                  (BOOM_OFFSET, 117, funnel_z + 45))), STEEL)

    funnel = (
        cq.Workplane("XY")
        .workplane(offset=funnel_z - 65)
        .center(BOOM_OFFSET, 310)
        .rect(65, 75)
        .workplane(offset=85)
        .rect(160, 160)
        .loft(combine=True)
    )
    hollow = (
        cq.Workplane("XY")
        .workplane(offset=funnel_z - 59)
        .center(BOOM_OFFSET, 310)
        .rect(55, 65)
        .workplane(offset=86)
        .rect(148, 148)
        .loft(combine=True)
    )
    add(parts, f"{tag}_catching_funnel",
        place(funnel.cut(hollow)), ORANGE)

    funnel_exit = arm_point(
        x, yaw, 310, BOOM_OFFSET, funnel_z - 62
    )
    bin_target = (
        80 if label == "front" else -80,
        0,
        560,
    )
    middle = (
        (funnel_exit[0] + bin_target[0]) / 2,
        (funnel_exit[1] + bin_target[1]) / 2,
        max(590, (funnel_exit[2] + bin_target[2]) / 2 + 65),
    )
    hose = line_sweep(
        [funnel_exit, middle, bin_target], 30
    )
    add(parts, f"{tag}_fruit_hose", hose, DARK)


def build(
    front=(1250, 12, 420, 0, 30),
    rear=(780, -10, 250, 0, -20),
) -> list[Part]:
    parts: list[Part] = []
    make_tracks(parts)
    make_base(parts)
    for label, x in (("front", 230.0), ("rear", -230.0)):
        make_mast(parts, label, x)

    add(parts, "mast_top_tie_bar",
        box(460, 25, 25, (0, 0, 1790)), ALUMINUM)

    make_bin(parts)
    make_electronics(parts)
    make_arm(parts, "front", 230, front)
    make_arm(parts, "rear", -230, rear)

    if sum(len(s.solids().vals()) for _, s, _ in parts) >= 400:
        raise ValueError("Robot exceeds solid count limit")
    return parts


def tree(x, y, seed=1) -> list[Part]:
    rng = random.Random(seed)
    parts: list[Part] = []
    add(parts, "coffee_trunk",
        cylinder(23, 1400, (x, y, 700)), WOOD)

    for i in range(10):
        a = i * 2.39996323
        z = 550 + i * 90
        length = 450 - i * 16
        start = (x, y, z)
        mid = (
            x + math.cos(a) * length * 0.55,
            y + math.sin(a) * length * 0.55,
            z + 50,
        )
        end = (
            x + math.cos(a) * length,
            y + math.sin(a) * length,
            z - 120,
        )
        add(parts, f"branch_{i}_inner",
            rod(start, mid, 8), WOOD)
        add(parts, f"branch_{i}_outer",
            rod(mid, end, 5), WOOD)

        for j in range(4):
            t = 0.25 + j * 0.19
            cx = mid[0] + (end[0] - mid[0]) * t
            cy = mid[1] + (end[1] - mid[1]) * t
            cz = mid[2] + (end[2] - mid[2]) * t

            for k in range(3):
                angle = a + k * 2 * math.pi / 3
                p = (
                    cx + 12 * math.cos(angle),
                    cy + 12 * math.sin(angle),
                    cz - 10,
                )
                add(parts, f"cherry_{i}_{j}_{k}",
                    sphere(7, p),
                    RED if rng.random() < 0.5 else GREEN)

        for j, t in enumerate((0.42, 0.75)):
            px = mid[0] + (end[0] - mid[0]) * t
            py = mid[1] + (end[1] - mid[1]) * t
            pz = mid[2] + (end[2] - mid[2]) * t
            for side in (-1, 1):
                direction = a + side * 1.0
                leaf_start = (px, py, pz)
                leaf_end = (
                    px + math.cos(direction) * 65,
                    py + math.sin(direction) * 65,
                    pz - 24,
                )
                leaf = (
                    cq.Workplane("XY")
                    .ellipse(13, 38)
                    .extrude(2)
                    .rotate((0, 0, 0), (0, 0, 1),
                            math.degrees(direction) - 90)
                    .translate((
                        (leaf_start[0] + leaf_end[0]) / 2,
                        (leaf_start[1] + leaf_end[1]) / 2,
                        (leaf_start[2] + leaf_end[2]) / 2,
                    ))
                )
                add(parts, f"leaf_{i}_{j}_{side}", leaf, LEAF)

    if sum(len(s.solids().vals()) for _, s, _ in parts) >= 400:
        raise ValueError("Tree exceeds solid count limit")
    return parts


if __name__ == "__main__":
    for group_name, group in (
        ("ROBOT", build()),
        ("TREE", tree(0, 1300)),
    ):
        print(f"\n{group_name}")
        count = 0
        for name, shape, color in group:
            solids = shape.solids().vals()
            for solid in solids:
                if not solid.isValid():
                    raise ValueError(f"Invalid solid: {name}")
                bb = solid.BoundingBox()
                print(
                    f"{name:40s} "
                    f"volume={solid.Volume():13.1f} mm3 "
                    f"bbox=({bb.xmin:.1f},{bb.ymin:.1f},{bb.zmin:.1f})"
                    f"..({bb.xmax:.1f},{bb.ymax:.1f},{bb.zmax:.1f})"
                )
                count += 1
        print(f"Total solids: {count}")
