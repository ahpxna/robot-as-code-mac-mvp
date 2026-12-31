"""Rebuild the printable parts and check the two STS3215 assemblies (millimetres)."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
import struct

import cadquery as cq
import numpy as np
from PIL import Image, ImageDraw
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFERENCE = ROOT / "build/cad_ref/STS3215_03a.step"
CLEARANCE = 0.35
HORN_SPACING = 4.95
HORN_BOLTS = tuple(product((-HORN_SPACING, HORN_SPACING), repeat=2))
SERVO_BOLTS = tuple(product((-32.8, -8.3), (-10.25, 10.25)))
LINK_LENGTH = 150
TABLE_RISE = 33
PRINT_LIMIT = 175
SLIDER_RADIUS = 85
DESK_WAIST_HEIGHT = 76
SLIDER_WAIST_HEIGHT = 164
SHOULDER_HEIGHT = 226
ARM_OFFSET = (52, 0, 24)
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
NEG_Z = (0, 0, -1)
STEEL = "#8997a0"
FRAME = "#167d86"
HANDS = "#da873c"
BASE = "#315473"


def box(x0, x1, y0, y1, z0, z1):
    return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, (x0, y0, z0))


def cylinder(x, y, z, radius, height, direction=Z):
    return cq.Solid.makeCylinder(radius, height, (x, y, z), direction)


def fuse(*shapes):
    return shapes[0].fuse(*shapes[1:]).clean()


def cut(shape, *tools):
    return shape.cut(*tools).clean()


def station(shape, origin, axis=Z, x_dir=X):
    location = cq.Plane(tuple(origin), x_dir, axis).location
    return shape.moved(location)


def holes(points, bottom, top, diameter):
    return [cylinder(x, y, bottom, diameter / 2, top - bottom) for x, y in points]


def horn_holes():
    return [cylinder(0, 0, -1, 4.1, 82),
            *holes(HORN_BOLTS, -1, 5, 3.3), *holes(HORN_BOLTS, 4, 81, 5.6)]


def horn_access(origin, axis, long):
    return [station(tool, origin, axis, long) for tool in horn_holes()]


def servo_access(origin=(0, 0, 0), axis=Z, long=X):
    tools = holes(SERVO_BOLTS, -95, -39, 5) + holes(SERVO_BOLTS, -40, -34, 2.25)
    return [station(tool, origin, axis, long) for tool in tools]


def horn():
    """Mount face z=0 is the outer face of the metal output horn."""
    return cut(cylinder(0, 0, 0, 12, 4), *horn_holes())


def cradle(clearance):
    """Open rear mount using four PA2 holes; cables exit between the two rails."""
    cheeks = []
    for side in (-1, 1):
        y0, y1 = sorted((side * 7.2, side * 16))
        wall = box(-39, 9, y0, y1, -39, -29)
        # Keep the two screw lands and clear the rear cover, idler and sockets.
        wall = cut(wall, box(-35.2-clearance, 10.2+clearance,
                            -12.4-clearance, 12.4+clearance, -34.95, -25),
                   box(-30.3, -13, -16.5, 16.5, -39.2, -33.8),
                   box(-8, 10, -9.4, 9.4, -40, -30))
        # A side bridge maintains continuity through the cable opening.
        side0, side1 = sorted((side * 14, side * 16))
        cheek = fuse(wall, box(-39, 9, side0, side1, -39, -35))
        cheeks.append(cheek)
    rear = box(-41, -36, -16, 16, -39, -34.6)
    mount = fuse(rear, *cheeks)
    return cut(mount, *holes(SERVO_BOLTS, -40, -33.8, 2.25),
               box(-39, -37, -5, 5, -40, -33.8),
               cylinder(0, 0, -40, 10.3, 6))


def cable_slots(z, height, y, *xs):
    return [box(x-2, x+2, y-4, y+4, z-1, z+height+1) for x in xs]


def cradle_with_plate(mount, low, high, width, length, *, bolt_holes):
    plate = box(-length / 2, length / 2, -width / 2, width / 2, low, high)
    return cut(fuse(mount, plate), *holes(bolt_holes, low-1, high+1, 5.3))


@dataclass
class Part:
    shape: cq.Shape
    rotations: tuple = ()
    color: str = FRAME

    def print_shape(self):
        shape = self.shape
        for axis, angle in self.rotations:
            shape = shape.rotate((0, 0, 0), axis, angle)
        bounds = shape.BoundingBox()
        return shape.translate((-bounds.xmin, -bounds.ymin, -bounds.zmin))


@dataclass
class Body:
    name: str
    shape: cq.Shape
    color: str
    joint_path: tuple = ()


@dataclass(frozen=True)
class Joint:
    name: str
    origin: tuple
    axis: tuple


def build_parts(clearance, pcb_w, pcb_d):
    mount, output = cradle(clearance), horn()
    housing_clearance = box(-35.2-clearance, 10.2+clearance,
                            -12.4-clearance, 12.4+clearance, -34.95, -1.5)
    waist = cradle_with_plate(mount, -44, -38.8, 126, 126,
                              bolt_holes=[(x, y) for x in (-49, 49) for y in (-49, 49)])
    waist = cut(waist, box(-28, 12, -9, 9, -46, -35), *servo_access(),
                *cable_slots(-44, 5.2, 22, -13, 13))
    desk_base = fuse(waist, box(-63, 63, -63, 63, -76, -71),
                     *[box(x-8, x+8, -36, 36, -72, -43)
                       for x in (-34, 34)])
    desk_base = cut(desk_base, *servo_access(),
                    *holes([(x, y) for x in (-49, 49) for y in (-49, 49)],
                                    -77, -70, 5.3))
    # Through-bolted lap joints join the waist horn, spine and chest.
    waist_top = fuse(output, box(-23, 23, -11, 11, 3, 8),
                     box(-20, 20, -11, -3, 7, 57))
    waist_top = cut(waist_top, *horn_holes(),
                    *[cylinder(x, -12, z, 1.65, 10, Y)
                      for z in (29, 47) for x in (-11, 11)])
    spine = cut(box(-20, 20, -3, 5, 23, 164),
                *[cylinder(x, -5, z, 1.65, 12, Y)
                  for z in (29, 47, 140, 158) for x in (-11, 11)],
                *[box(x-2, x+2, -5, 7, z-4, z+4)
                  for z in (68, 104, 126) for x in (-14, 14)])
    arm_x, _, arm_z = ARM_OFFSET
    chest = cut(fuse(box(-20, 20, -11, -3, 133, 231+arm_z),
                     box(-32-arm_x, 32+arm_x, -13, 15, 210+arm_z, 236+arm_z)),
                *[cylinder(x, -12, z, 1.65, 10, Y)
                  for z in (140, 158) for x in (-11, 11)],
                *[cylinder(x, y, 207+arm_z, 1.65, 32)
                  for x in (-26-arm_x, -14-arm_x, 14+arm_x, 26+arm_x)
                  for y in (-5, 8)])
    p, r, s, e, h = ((87, 0, SHOULDER_HEIGHT), (119, 52, SHOULDER_HEIGHT),
                     (119, 0, SHOULDER_HEIGHT-69), (139, 0, SHOULDER_HEIGHT-120),
                     (139, 0, SHOULDER_HEIGHT-240))
    pitch_mount = station(mount, p, X, Y)
    pitch_mount = fuse(pitch_mount, box(8, 59, -12, 14, 236, 246),
                       box(54, 62, -12, 14, 237, 242),
                       box(55.5, 61, -34, 14, 237, 242))
    pitch_mount = cut(pitch_mount, station(housing_clearance, p, X, Y), *servo_access(p, X, Y),
                      *holes([(x, y) for x in (14, 26) for y in (-5, 8)], 232, 247, 3.3))
    roll_mount = fuse(station(output, p, X, Y), station(mount, r, Y, NEG_Z),
                      box(90, 135, 3, 13.5, 209, 243), box(130, 135, 12, 19, 215, 238))
    roll_mount = cut(roll_mount, station(housing_clearance, r, Y, NEG_Z),
                     *servo_access(r, Y, NEG_Z), *horn_access(p, X, Y))
    yaw_mount = fuse(station(output, r, Y, NEG_Z), station(mount, s, NEG_Z, Y),
                     box(128, 139, -34, 58, 190, 200),
                     box(127, 137, 52.3, 57, 192, 225),
                     box(127, 137, -34, -29, 189, 198))
    yaw_mount = cut(yaw_mount, station(housing_clearance, s, NEG_Z, Y),
                     station(box(-31, -16.9, -9.5, 9.6, -39, -34), s, NEG_Z, Y),
                     station(cylinder(0, 0, -40, 10.3, 6), s, NEG_Z, Y),
                     *servo_access(s, NEG_Z, Y), *horn_access(r, Y, NEG_Z))
    elbow_mount = fuse(station(output, s, NEG_Z, Y), station(mount, e, X, NEG_Z),
                       box(93, 102, -15, 15, 112, 152),
                       box(100, 119, -6, 9, 146, 155),
                       box(98, 104, -16, -13, 109, 124),
                       box(98, 104, 13, 16, 109, 124))
    elbow_mount = cut(elbow_mount, station(housing_clearance, e, X, NEG_Z),
                       station(cylinder(0, 0, -40, 10.3, 6), e, X, NEG_Z),
                       box(100.4, 103, -9.2, 9.2, 118, 124),
                       *servo_access(e, X, NEG_Z), *horn_access(s, NEG_Z, Y))
    arm_web = box(140, 149, -10, 10, -10, 106)
    arm_web = cut(arm_web, box(139, 150, -11, 11, -11, 0),
                  *[box(139, 150, -3, 3, z-4, z+4) for z in (34, 69)])
    forearm_blank = cut(fuse(station(output, e, X, NEG_Z), arm_web),
                        *horn_access(e, X, NEG_Z))
    forearm_grip = fuse(forearm_blank, box(138, 161, -7, 32, -22, 2))
    # At the end of the right forearm, the servo connector faces the cradle opening.
    hand_base = fuse(forearm_blank, station(mount, h, X, NEG_Z),
                     box(102, 145, -20, -13, -6, 8),
                     box(141, 148, -20, -9, 1, 8))
    hand_base = cut(hand_base, station(housing_clearance, h, X, NEG_Z), *servo_access(h, X, NEG_Z),
                    cylinder(138, 0, -14, 12.25, 13, X))
    puppet_grip = fuse(hand_base, box(115, 123, -20, -13, -32, 7),
                       box(115, 135, -20, 33, -34, -27),
                       box(115, 135, 24, 35, -59, -30),
                       box(115, 137, 25, 31, -59, -51))
    puppet_grip = cut(puppet_grip, cylinder(133, 24, -56, 1.6, 9, Y),
                      box(141, 150, -2, 11, -0.1, 5))
    trigger = cut(fuse(station(output, h, X, NEG_Z), box(142, 149, 6, 13, -43, -2),
                       box(143, 153, 7, 24, -46, -39)),
                  cylinder(148, 6, -43, 1.5, 20, Y),
                  *horn_access(h, X, NEG_Z))
    desk_grip = fuse(hand_base, box(142, 149, -33, -14, -3, 7),
                     box(142, 153, -35, -28, -58, 3),
                     box(142, 153, -34, -22, -58, -40))
    finger = cut(fuse(station(output, h, X, NEG_Z), box(142, 151, 6, 13, -56, -2),
                      box(142, 152, 6, 18, -56, -48)),
                 *horn_access(h, X, NEG_Z))
    # The glide plate stays under link 2 while the yaw deck turns above it.
    tab11 = (0, 0, 46)
    tab12 = (0, LINK_LENGTH, tab11[2]+TABLE_RISE)
    tab13 = (-LINK_LENGTH, LINK_LENGTH, tab12[2]+TABLE_RISE)
    skid_bolts = [(6, y) for y in (-11.5, 11.5)]
    link = fuse(output, station(mount, (0, LINK_LENGTH, TABLE_RISE), Z, X),
                box(-9, 9, 4, LINK_LENGTH-18, 0.15, 6),
                box(-39, -34, LINK_LENGTH-19, LINK_LENGTH+16, -5.9, 2),
                box(-37, 8, LINK_LENGTH-20, LINK_LENGTH-14.6, -5.9, 2),
                *[box(1, 11, LINK_LENGTH+y-3.4, LINK_LENGTH+y+3.4, -9, 0)
                  for _, y in skid_bolts])
    skid_holes = [(x, LINK_LENGTH+y) for x, y in skid_bolts]
    link = cut(link, station(housing_clearance, (0, LINK_LENGTH, TABLE_RISE)),
               *servo_access((0, LINK_LENGTH, TABLE_RISE)),
               *horn_holes(),
               *holes(skid_holes, -10, 1, 3.3), *holes(skid_holes, -5.1, 35, 5.6),
               *[box(-3, 3, y-2, y+2, -1, 7) for y in (23, 58, 96, 122)],
               box(0.6, 6.3, LINK_LENGTH-10.3, LINK_LENGTH+10.3, -3.75, -1.8),
               box(-42, 14, -13, -9.4, -10, 7),
               box(-42, 14, LINK_LENGTH+15.4, LINK_LENGTH+19, -10, 7))
    # The plate can pass below the bridge. Fasten the pedestal beyond the swept plate.
    clamp = fuse(mount, box(-42, 76, -20, 20, -36, -30),
                 box(42, 76, -20, 20, -46, -32))
    clamp = cut(clamp, housing_clearance, *servo_access(),
                box(-43, 11, -10.4, 10.4, -36.2, -28.9),
                # Recess the #11 screw heads above the passing glide plate.
                *holes(SERVO_BOLTS, -40, -37.82, 5.2),
                *holes([(64, y) for y in (-12, 12)], -47, -29, 5.3))
    slider = fuse(output, box(-60, 60, -60, 60, 3, 8))
    slider = cut(slider, *holes([(x, y) for x in (-49, 49) for y in (-49, 49)],
                               2, 9, 5.3),
                 *horn_holes(),
                 *cable_slots(3, 5, -24, -18, 18))
    skid_height = tab12[2]-9
    foot = fuse(cylinder(0, 0, 0, SLIDER_RADIUS, 6),
                box(-1, 13, -20, 20, 5, skid_height),
                box(-15, 27, -6, 6, 5, skid_height-16))
    foot = cut(foot, *holes(skid_bolts, skid_height-13, skid_height+1, 2.7),
               *holes(SERVO_BOLTS, -1, skid_height+1, 5.2))
    # Board is captured between adjustable edge guides and the lid. Connector edges stay open.
    w, d = pcb_w / 2 + 6, pcb_d / 2 + 6
    board_base = fuse(box(-w, w, -d, d, 0, 3),
                      *[box(-w, w, y-1.5, y+1.5, 2, 17) for y in (-d+1.5, d-1.5)],
                      *[box(-w+3, w-3, y-1.25, y+1.25, 2, 6) for y in (-pcb_d/2+1.5, pcb_d/2-1.5)],
                      *[cylinder(x, y, 2, 3.5, 15) for x in (-w+3.4, w-3.4) for y in (-d+3.4, d-3.4)])
    board_lid = box(-w, w, -d, d, 0, 3)
    corners = [(x, y) for x in (-w+3.4, w-3.4) for y in (-d+3.4, d-3.4)]
    board_base = cut(board_base, *holes(corners, 9, 18, 2.7))
    board_lid = cut(board_lid, *holes(corners, -1, 4, 3.3),
                    *[box(-w+9, w-9, y-1, y+1, -1, 4) for y in (-10, -5, 0, 5, 10)])
    coupon = fuse(mount, output.translate((-27, 24, -39)), box(-40, -17, 13, 20, -39, -35.5))
    tilt_x, tilt_y = ((X, 90),), ((Y, 90),)
    horn_down = ((Y, -90),)
    upside_down = ((X, 180),)
    forearm_print = (*tilt_y, (Z, 45))
    parts = {}

    def add(name, shape, rotations=(), color=FRAME, mirror=False):
        if mirror:
            parts[name+"_r"] = Part(shape, rotations, color)
            parts[name+"_l"] = Part(shape.mirror("YZ"), rotations, color)
        else:
            parts[name] = Part(shape, rotations, color)

    def arm_part(name, shape, rotations, color=FRAME, *, mirror=False, left=False):
        shifted = shape.translate(ARM_OFFSET)
        add(name, shifted.mirror("YZ") if left else shifted, rotations, color, mirror)

    add("desk_base", desk_base, color=BASE)
    add("waist_to_slider", waist, color=BASE)
    add("waist_horn", waist_top)
    add("spine", spine, tilt_x)
    add("chest", chest, tilt_x)
    arm_part("shoulder_pitch_mount", pitch_mount, upside_down, mirror=True)
    arm_part("shoulder_roll_mount_r", roll_mount, tilt_y)
    arm_part("shoulder_roll_mount_l", roll_mount, horn_down, left=True)
    arm_part("shoulder_yaw_mount", yaw_mount, tilt_y, mirror=True)
    arm_part("upper_arm", elbow_mount, tilt_x, mirror=True)
    arm_part("forearm_plain", forearm_grip, tilt_y, HANDS, left=True)
    arm_part("forearm_trigger", puppet_grip, forearm_print, HANDS)
    arm_part("forearm_gripper", desk_grip, forearm_print, HANDS)
    arm_part("trigger", trigger, horn_down, HANDS)
    arm_part("gripper_finger", finger, horn_down, HANDS)
    add("table_link_150", link, upside_down, BASE)
    add("table_clamp_mount", clamp, color=BASE)
    add("slider_deck", slider, color=BASE)
    add("slider_foot", foot, color=BASE)
    add("adapter_base", board_base, color=BASE)
    add("adapter_lid", board_lid, color=BASE)
    add("fit_test", coupon, color=HANDS)
    joints = (*(tuple(np.add(center, ARM_OFFSET)) for center in (p, r, s, e, h)),
              tab11, tab12, tab13)
    return parts, joints, mount


def make_assembly(kind, parts, positions, servo):
    p, r, s, e, h, tab11, tab12, tab13 = positions
    puppet = kind == "puppet"
    waist_height = SLIDER_WAIST_HEIGHT if puppet else DESK_WAIST_HEIGHT
    pelvis = np.array((*tab13[:2], waist_height) if puppet else (0, 0, waist_height))
    bodies = []

    def part(name, path=(), *, shift=(0, 0, 0), turn=0, instance=None):
        spec = parts[name]
        shape = spec.shape
        if turn:
            shape = shape.rotate((0, 0, 0), Z, turn)
        bodies.append(Body(instance or name, shape.translate(tuple(shift)), spec.color, path))

    def motor(number, location, axis, long, path=()):
        bodies.append(Body(f"servo_{number:02d}", station(servo, location, axis, long), STEEL, path))

    path = ()
    if puppet:
        table1 = Joint("table_1", tab11, Z)
        table2 = Joint("table_2", tab12, Z)
        table3 = Joint("table_3", tab13, Z)
        part("table_clamp_mount", shift=tab11)
        motor(11, tab11, Z, X)
        part("table_link_150", (table1,), shift=tab11, instance="table_link_1")
        motor(12, tab12, Z, X, (table1,))
        part("table_link_150", (table1, table2), shift=tab12, turn=90, instance="table_link_2")
        motor(13, tab13, Z, Y, (table1, table2))
        path = (table1, table2, table3)
        part("slider_deck", path, shift=tab13)
        part("slider_foot", (table1, table2), shift=(*tab13[:2], 0), turn=90)
        part("waist_to_slider", path, shift=pelvis)
    else:
        part("desk_base", shift=pelvis)

    motor(10, pelvis, Z, X, path)
    waist = Joint("waist_yaw", tuple(pelvis), Z)
    torso_path = (*path, waist)
    for name in ("waist_horn", "spine", "chest"):
        part(name, torso_path, shift=pelvis)

    for side, start in (("R", 1), ("L", 6)):
        right = side == "R"
        suffix = "_r" if right else "_l"
        arm_path = torso_path
        for no, jt, mount_name, center, axis, long in (
            (start, "shoulder_pitch", "shoulder_pitch_mount"+suffix, p, X, Y),
            (start+1, "shoulder_roll", "shoulder_roll_mount"+suffix, r, Y, NEG_Z),
            (start+2, "shoulder_yaw", "shoulder_yaw_mount"+suffix, s, NEG_Z, Y),
            (start+3, "elbow", "upper_arm"+suffix, e, X, NEG_Z),
        ):
            part(mount_name, arm_path, shift=pelvis)
            sign = np.array((1, 1, 1) if right else (-1, 1, 1))
            origin = tuple(pelvis + center*sign)
            motor(no, origin, tuple(axis*sign), tuple(long*sign), arm_path)
            direction = np.array(axis) * sign * (1 if right else -1)
            # Positive roll lifts the arm outwards.
            if jt == "shoulder_roll":
                direction = -direction
            arm_path = (*arm_path, Joint(f"{side}_{jt}", origin, tuple(direction)))
        if right:
            part("forearm_trigger" if puppet else "forearm_gripper", arm_path, shift=pelvis)
            motor(5, tuple(pelvis+h), X, NEG_Z, arm_path)
            finger = Joint("trigger" if puppet else "gripper", tuple(pelvis+h),
                           X if puppet else (-1, 0, 0))
            part("trigger" if puppet else "gripper_finger", (*arm_path, finger), shift=pelvis)
        else:
            part("forearm_plain", arm_path, shift=pelvis)
    return bodies


def rotation(joint, angle):
    """Homogeneous right-handed rotation about a joint in the neutral assembly."""
    x, y, z = joint.axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.radians(angle)
    rot = np.eye(3) + np.sin(angle)*cross + (1-np.cos(angle))*(cross @ cross)
    result = np.eye(4)
    result[:3, :3] = rot
    result[:3, 3] = joint.origin - rot @ joint.origin
    return result


def pose_matrix(path, pose):
    matrix = np.eye(4)
    for joint in path:
        if angle := pose.get(joint.name, 0):
            matrix = matrix @ rotation(joint, angle)
    return matrix


def tessellate(shape, tolerance=0.12):
    vertices, faces = shape.tessellate(tolerance, 0.20)
    return np.array([v.toTuple() for v in vertices]), np.array(faces)


def png(path, bodies, pose, view):
    direction = np.array(view, dtype=float)
    direction /= np.linalg.norm(direction)
    right = np.cross(Z, direction)
    right /= np.linalg.norm(right)
    up = np.cross(direction, right)
    basis = np.array([right, up, direction]).T
    triangles, colors = [], []
    light = np.array([0.3, -0.45, 0.85])
    for body in bodies:
        vertices, faces = tessellate(body.shape)
        transform = pose_matrix(body.joint_path, pose)
        points = vertices @ transform[:3, :3].T + transform[:3, 3]
        normals = np.cross(points[faces[:, 1]]-points[faces[:, 0]],
                           points[faces[:, 2]]-points[faces[:, 0]])
        norm = np.linalg.norm(normals, axis=1)
        keep = (norm > 0) & (normals @ direction > 0)
        intensity = 0.62 + 0.38 * np.maximum(0, (normals[keep] @ light)/norm[keep])
        rgb = np.array([int(body.color[k:k+2], 16) for k in (1, 3, 5)])
        triangles.extend((points @ basis)[faces[keep]])
        colors.extend((intensity[:, None]*rgb).astype(int))
    triangles = np.array(triangles)
    lower = triangles[:, :, :2].min(axis=(0, 1))
    upper = triangles[:, :, :2].max(axis=(0, 1))
    canvas = Image.new("RGB", (1100, 1020), "#f5f5ef")
    draw = ImageDraw.Draw(canvas)
    scale = min(1010/(upper[0]-lower[0]), 930/(upper[1]-lower[1]))
    points = (triangles[:, :, :2]-(lower+upper)/2) * [scale, -scale] + [550, 510]
    for index in np.argsort(triangles[:, :, 2].mean(axis=1)):
        draw.polygon([tuple(v) for v in points[index]], fill=tuple(colors[index]))
    canvas.save(path)


def validate_stl(path):
    raw = path.read_bytes()
    count = struct.unpack_from("<I", raw, 80)[0]
    assert len(raw) == 84 + 50*count, path
    records = np.frombuffer(raw, dtype=[("normal", "<f4", 3), ("points", "<f4", (3, 3)),
                                       ("flags", "<u2")], offset=84)
    faces = records["points"].astype(float)
    # Weld coincident vertices to 10 µm for topology, retaining the raw mesh for dimensions.
    _, indices = np.unique(np.round(faces.reshape(-1, 3), 2), axis=0, return_inverse=True)
    edges = defaultdict(list)
    for face, (a, b, c) in enumerate(indices.reshape(-1, 3)):
        assert a != b and b != c and a != c, f"{path}: degenerate facet"
        for start, end in ((a, b), (b, c), (c, a)):
            edges[min(start, end), max(start, end)].append((face, start < end))
    neighbors = defaultdict(list)
    for incidences in edges.values():
        assert len(incidences) == 2 and incidences[0][1] != incidences[1][1], f"{path}: open mesh"
        a, b = (i[0] for i in incidences)
        neighbors[a].append(b)
        neighbors[b].append(a)
    seen, pending = {0}, [0]
    while pending:
        for neighbor in neighbors[pending.pop()]:
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    size = np.ptp(faces, axis=(0, 1))
    volume = np.einsum("ij,ij->i", faces[:, 0], np.cross(faces[:, 1], faces[:, 2])).sum()/6
    assert len(seen) == count and np.all(size <= PRINT_LIMIT) and volume > 0, (path, size, volume)
    return size, volume


def export(parts, assemblies, target):
    directories = {key: target/key for key in ("step", "stl", "preview")}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        shape = part.print_shape()
        assert shape.isValid() and len(shape.Solids()) == 1, name
        step = directories["step"]/f"{name}.step"
        stl = directories["stl"]/f"{name}.stl"
        cq.exporters.export(shape, str(step))
        shape.exportStl(str(stl), tolerance=0.025, angularTolerance=0.14)
        after = cq.importers.importStep(str(step)).val()
        volume = shape.Volume()
        assert after.isValid() and len(after.Solids()) == 1 and abs(volume-after.Volume()) < 0.01, name
        size, mesh_volume = validate_stl(stl)
        assert abs(mesh_volume/volume-1) < 0.01, (name, mesh_volume, volume)
        print(f"{name:<25} {' × '.join(f'{n:.1f}' for n in size):>22} mm  {volume/1000:6.1f} cm³", flush=True)
    for kind, bodies in assemblies.items():
        assembly = cq.Assembly(name=kind)
        for body in bodies:
            rgb = tuple(int(body.color[k:k+2], 16)/255 for k in (1, 3, 5))
            assembly.add(body.shape, name=body.name, color=cq.Color(*rgb))
        path = directories["step"]/f"{kind}_assembly.step"
        assembly.export(str(path))
        imported = cq.importers.importStep(str(path)).val()
        assert len(imported.Solids()) == len(bodies) and imported.isValid(), kind
        volume = sum(b.shape.Volume() for b in bodies)
        assert abs(imported.Volume()/volume-1) < 2e-6, kind
        png(directories["preview"]/f"{kind}_front.png", bodies, {}, (1.25, 4, 1.5))
        png(directories["preview"]/f"{kind}_rear.png", bodies, {}, (-3, -5, 3))


def neutral_intersections(bodies):
    collisions = []
    bounds = [(body, body.shape.BoundingBox()) for body in bodies]
    for (a, ba), (b, bb) in combinations(bounds, 2):
        if any(min(getattr(ba, k+"max"), getattr(bb, k+"max")) -
               max(getattr(ba, k+"min"), getattr(bb, k+"min")) < 1e-6 for k in "xyz"):
            continue
        overlap = a.shape.intersect(b.shape).Volume()
        if overlap > 0.1:
            collisions.append((a.name, b.name, round(overlap, 2)))
    return collisions


class Sweep:
    """Triangle collision on moving pairs. Inset by 0.12 mm to ignore seating contact."""

    def __init__(self, bodies):
        from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        from vtkmodules.vtkCommonMath import vtkMatrix4x4
        from vtkmodules.vtkFiltersCore import vtkCleanPolyData, vtkPolyDataNormals
        from vtkmodules.vtkFiltersModeling import vtkCollisionDetectionFilter

        self.bodies = bodies
        self.meshes, self.bounds, self.corners, self.vertices = [], [], [], []
        self.facets, self.facet_bounds = [], []
        self.identity = vtkMatrix4x4()
        for body in bodies:
            vertices, facets = tessellate(body.shape, 0.09)
            points = vtkPoints()
            points.SetData(numpy_to_vtk(vertices, deep=True))
            mesh = vtkPolyData()
            mesh.SetPoints(points)
            mesh.SetPolys(self._cells(facets))
            clean = vtkCleanPolyData()
            clean.SetInputData(mesh)
            clean.SetAbsoluteTolerance(1e-5)
            clean.ToleranceIsAbsoluteOn()
            normals = vtkPolyDataNormals()
            normals.SetInputConnection(clean.GetOutputPort())
            normals.SplittingOff()
            normals.AutoOrientNormalsOn()
            normals.Update()
            surface = normals.GetOutput()
            point_array = vtk_to_numpy(surface.GetPoints().GetData())
            point_array -= 0.12 * vtk_to_numpy(surface.GetPointData().GetNormals())
            surface.GetPoints().Modified()
            facets = vtk_to_numpy(surface.GetPolys().GetConnectivityArray()).reshape(-1, 3)
            triangles = point_array[facets]
            self.meshes.append(surface)
            self.facets.append(facets)
            self.facet_bounds.append((triangles.min(1), triangles.max(1)))
            self.vertices.append(vertices)
            limits = point_array.min(0), point_array.max(0)
            self.bounds.append(limits)
            self.corners.append(np.array(list(product(*zip(*limits)))))
        self.pairs = []
        for a, b in combinations(range(len(bodies)), 2):
            left, right = bodies[a].joint_path, bodies[b].joint_path
            if left == right:
                continue
            common = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y),
                          min(len(left), len(right)))
            names = tuple(j.name for j in (*left[common:], *right[common:]))
            self.pairs.append((a, b, names, {}))
        self.filter_type = vtkCollisionDetectionFilter
        self.filters = {}

    @staticmethod
    def _cells(facets):
        from vtkmodules.util.numpy_support import numpy_to_vtkIdTypeArray
        from vtkmodules.vtkCommonDataModel import vtkCellArray

        cells = vtkCellArray()
        offsets = np.arange(0, 3*len(facets)+1, 3)
        cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                      numpy_to_vtkIdTypeArray(facets.reshape(-1), deep=True))
        return cells

    def _nearby_mesh(self, index, low, high):
        from vtkmodules.vtkCommonDataModel import vtkPolyData

        facet_low, facet_high = self.facet_bounds[index]
        # A triangle outside the other body's bounds cannot touch its surface.
        keep = np.all((facet_high >= low-1e-4) & (facet_low <= high+1e-4), axis=1)
        if not keep.any():
            return None
        mesh = self.meshes[index]
        if keep.all():
            return mesh
        nearby = vtkPolyData()
        nearby.SetPoints(mesh.GetPoints())
        nearby.SetPolys(self._cells(self.facets[index][keep]))
        return nearby

    def contacts(self, pose):
        limits, matrices = [], []
        transforms = {}
        for i, body in enumerate(self.bodies):
            path = body.joint_path
            if path not in transforms:
                transforms[path] = pose_matrix(path, pose)
            matrix = transforms[path]
            matrices.append(matrix)
            bounds = self.corners[i] @ matrix[:3, :3].T + matrix[:3, 3]
            limits.append((bounds.min(0), bounds.max(0)))
            if limits[-1][0][2] < 0 and np.min(self.vertices[i] @ matrix[2, :3] + matrix[2, 3]) < -0.12:
                yield body.name, "table surface"
        for a, b, names, known in self.pairs:
            key = tuple(pose.get(name, 0) for name in names)
            if key in known:
                if known[key]:
                    yield self.bodies[a].name, self.bodies[b].name
                continue
            if np.any(np.minimum(limits[a][1], limits[b][1]) -
                      np.maximum(limits[a][0], limits[b][0]) < 0):
                known[key] = False
                continue
            # Compare in each part's frame to reject close but skewed bounding boxes.
            frame_a, frame_b = matrices[a], matrices[b]
            rotation = frame_a[:3, :3].T @ frame_b[:3, :3]
            offset = frame_a[:3, :3].T @ (frame_b[:3, 3] - frame_a[:3, 3])
            in_a = self.corners[b] @ rotation.T + offset
            in_b = (self.corners[a] - offset) @ rotation
            in_a_bounds = in_a.min(0), in_a.max(0)
            in_b_bounds = in_b.min(0), in_b.max(0)
            local_bounds = ((in_a_bounds, self.bounds[a]), (in_b_bounds, self.bounds[b]))
            if any(np.any(other_high < low) or np.any(other_low > high)
                   for (other_low, other_high), (low, high) in local_bounds):
                known[key] = False
                continue
            near_a = self._nearby_mesh(a, *in_a_bounds)
            near_b = self._nearby_mesh(b, *in_b_bounds)
            if near_a is None or near_b is None:
                known[key] = False
                continue
            check = self.filters.get((a, b))
            if check is None:
                check = self.filters[a, b] = self.filter_type()
                check.SetCollisionModeToFirstContact()
                check.GenerateScalarsOff()
                check.SetMatrix(0, self.identity)
                check.SetMatrix(1, self.identity.NewInstance())
            check.SetInputData(0, near_a)
            check.SetInputData(1, near_b)
            relative = np.eye(4)
            relative[:3, :3], relative[:3, 3] = rotation, offset
            check.GetMatrix(1).DeepCopy(relative.ravel())
            check.Update()
            known[key] = bool(check.GetNumberOfContacts())
            if known[key]:
                yield self.bodies[a].name, self.bodies[b].name


def configured_ranges(kind):
    config_file = ROOT/("leaders/puppet.yaml" if kind == "puppet" else "followers/desk.yaml")
    config = yaml.safe_load(config_file.read_text())
    return {name: tuple(a-value.get("at_zero", 0) for a in value["range"])
            for name, value in config["joints"].items()}


def sweep_poses(bounds):
    yield {}
    for name, (low, high) in bounds.items():
        for angle in np.linspace(low, high, 1+int(np.ceil((high-low)/3))):
            yield {name: angle}
    for (a, angles_a), (b, angles_b) in combinations(bounds.items(), 2):
        for aa, bb in product(angles_a, angles_b):
            yield {a: aa, b: bb}
    groups = [tuple(k for k in bounds if k.startswith("R_") or k in ("gripper", "trigger")),
              tuple(k for k in bounds if k.startswith("L_")),
              tuple(k for k in bounds if k.startswith("table_"))]
    for group in filter(None, groups):
        for corner in product(*(bounds[j] for j in group)):
            yield dict(zip(group, corner))
    # A partially bent elbow can bring the hand into the chest or spine even
    # when the fully extended and fully bent poses are clear.
    for side in ("R", "L"):
        pitch, roll, yaw, elbow = (f"{side}_{joint}" for joint in
                                   ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"))
        pitch_angles = np.linspace(bounds[pitch][0], 0, 5)
        roll_angles = np.linspace(bounds[roll][0], 0, 3)
        yaw_angles = (bounds[yaw][0], bounds[yaw][0] / 2)
        elbow_angles = np.linspace(*bounds[elbow], 7)[1:]
        for angles in product(pitch_angles, roll_angles, yaw_angles, elbow_angles):
            yield dict(zip((pitch, roll, yaw, elbow), angles))
    rng = np.random.default_rng(3215)
    for _ in range(160):
        yield {k: rng.uniform(*limits) for k, limits in bounds.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--servo-step", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--clearance", type=float, default=CLEARANCE)
    parser.add_argument("--pcb-width", type=float, default=42)
    parser.add_argument("--pcb-depth", type=float, default=33)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--inspect", action="store_true", help="only check neutral assembly intersections")
    checks.add_argument("--sweep", action="store_true", help="check the configured ranges without exporting")
    args = parser.parse_args()
    servo = cq.importers.importStep(str(args.servo_step)).val().translate((-12.5, 0, -18.7))
    parts, positions, mount = build_parts(args.clearance, args.pcb_width, args.pcb_depth)
    assemblies = {kind: make_assembly(kind, parts, positions, servo) for kind in ("desk", "puppet")}
    overlap = mount.intersect(servo).Volume()
    lengths = [np.linalg.norm(np.subtract(a, b)[:2])
               for a, b in zip(positions[5:7], positions[6:8])]
    print(f"Cradle/STS3215 overlap: {overlap:.3f} mm³", flush=True)
    print("Table axes:", *lengths, "mm", flush=True)
    success = overlap < 0.01 and np.allclose(lengths, 150)
    for kind, bodies in assemblies.items():
        collisions = neutral_intersections(bodies)
        print(f"{kind} neutral intersections: {collisions}", flush=True)
        success &= not collisions
        if args.sweep:
            bounds = configured_ranges(kind)
            check = Sweep(bodies)
            blocked = {}
            for count, pose in enumerate(sweep_poses(bounds), start=1):
                for pair in check.contacts(pose):
                    blocked.setdefault(pair, pose)
                if count % 100 == 0:
                    print(f"{kind}: checked {count} poses", flush=True)
            print(f"{kind}: {count} sampled poses, {len(blocked)} colliding part pairs", flush=True)
            for pair, pose in sorted(blocked.items()):
                print(" ", *pair, {k: round(v, 1) for k, v in pose.items()}, flush=True)
            success &= not blocked
    if not (args.inspect or args.sweep) and success:
        export(parts, assemblies, args.output)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
