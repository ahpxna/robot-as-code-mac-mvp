"""Side trolley and telescoping picking boom, in the master-spec neutral pose (millimetres)."""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube

SIDE = "side"
REACH = "reach"

PLATE_THICKNESS = 5.0
BOOM_START = -440.0
BOOM_END = 226.0
BOOM_SIZE = 25.0
BOOM_WALL = 2.0
RAIL_START = -424.0
RAIL_LENGTH = 650.0

MGN_BLOCK_LENGTH = 45.4
MGN_BLOCK_WIDTH = 27.0
MGN_BLOCK_HEIGHT = 13.0
MGN_BLOCK_MASS = 0.054
MGN_RAIL_MASS_PER_MM = 0.00065

NEMA17_SIZE = 42.0
NEMA17_LENGTH = 63.5
NEMA17_MASS = 0.50

GT2_PITCH_DIAMETER = 12.73
GT2_FLANGE_DIAMETER = 16.0
GT2_PULLEY_WIDTH = 20.0
BELT_WIDTH = 10.0
BELT_THICKNESS = 1.4
BELT_CENTRE_Z = 4.5

SERVO_LENGTH = 45.2
SERVO_WIDTH = 24.7
SERVO_HEIGHT = 35.0
SERVO_MASS = 0.055

ROLL_SHAFT_START = -470.0
ROLL_SHAFT_END = 238.0
ROLL_SHAFT_OD = 12.0
ROLL_SHAFT_WALL = 1.5
PULL_ROD_DIAMETER = 4.0
PULL_STROKE = 6.0
PULL_FORCE = 60.0

BEARING_OD = 21.0
BEARING_ID = 12.0
BEARING_WIDTH = 5.0
BEARING_MASS = 0.006
NOSE_START = 196.0
NOSE_LENGTH = 30.0

SIDE_BLOCK_X = (180.0, 220.0)
BOOM_BLOCK_X = (152.0, 202.0)
PLATE_BOLTS = tuple((x, y) for x in (165.0, 200.0, 235.0) for y in (-34.0, 34.0))


def _ring(axis: str, centre: tuple[float, float, float], outer: float,
          inner: float, length: float) -> cq.Workplane:
    """Make a hollow shaft or bearing without representing its internal rolling elements."""
    return cylinder(axis, centre, outer, length).cut(cylinder(axis, centre, inner, length + 2.0))


def _side_block(x: float) -> Part:
    """The upper blocks engage the two transverse rails on the lift beam."""
    solid = box(x - 22.7, x + 22.7, -13.5, 13.5, 35.5, 48.5)
    holes = [(x + dx, dy, 38.0) for dx in (-10.0, 10.0) for dy in (-10.0, 10.0)]
    solid = drill(solid, "z", holes, 3.0, 3.5)
    return Part(
        id=f"D1_side_block_{int(x)}",
        name="MGN12H transverse carriage",
        group=SIDE,
        solid=solid,
        process="bought",
        material="steel",
        mass=MGN_BLOCK_MASS,
        note="Four M3 mounting holes; verify rail datum and catalogue block orientation.",
        touches=("C3", "D1_upper"),
    )


def _boom_block(x: float) -> Part:
    """The lower blocks carry the longitudinal boom rail."""
    solid = box(x - 22.7, x + 22.7, -13.5, 13.5, 12.5, 25.5)
    holes = [(x + dx, dy, 22.0) for dx in (-10.0, 10.0) for dy in (-10.0, 10.0)]
    solid = drill(solid, "z", holes, 3.0, 3.5)
    return Part(
        id=f"D1_boom_block_{int(x)}",
        name="MGN12H longitudinal carriage",
        group=SIDE,
        solid=solid,
        process="bought",
        material="steel",
        mass=MGN_BLOCK_MASS,
        note="Four M3 mounting holes; check the installed rail-to-block height.",
        touches=("D1_lower", "D3_rail"),
    )


def d1() -> list[Part]:
    """Build the two-layer trolley around the transverse and longitudinal guides."""
    lower = box(105.0, 243.0, -42.0, 43.0, 25.5, 30.5)
    lower = drill(lower, "z", [(x, y, 28.0) for x, y in PLATE_BOLTS], 4.2, 7.0)
    lower = drill(
        lower,
        "z",
        [(x + dx, dy, 28.0) for x in BOOM_BLOCK_X
         for dx in (-10.0, 10.0) for dy in (-10.0, 10.0)],
        3.4,
        7.0,
    )
    lower = drill(lower, "z", [(128.0, 22.0, 28.0)], 23.0, 7.0)

    upper = box(157.0, 243.0, -42.0, 42.0, 30.5, 35.5)
    upper = drill(upper, "z", [(x, y, 33.0) for x, y in PLATE_BOLTS], 5.5, 7.0)
    upper = drill(
        upper,
        "z",
        [(x + dx, dy, 33.0) for x in SIDE_BLOCK_X
         for dx in (-10.0, 10.0) for dy in (-10.0, 10.0)],
        3.4,
        7.0,
    )

    parts = [
        Part(
            id="D1_lower",
            name="Lower trolley plate",
            group=SIDE,
            solid=lower,
            process="laser",
            material="aluminium",
            thickness=PLATE_THICKNESS,
            note="Tap six M5 holes; countersink M3 boom-block fixings on the mating face.",
            touches=("D1_upper", "D1_boom_block", "D2_motor", "D2_idler"),
        ),
        Part(
            id="D1_upper",
            name="Upper trolley plate",
            group=SIDE,
            solid=upper,
            process="laser",
            material="aluminium",
            thickness=PLATE_THICKNESS,
            note="Six M5 clearance holes; countersink upper M3 guide-block fixings.",
            touches=("D1_lower", "D1_side_block"),
        ),
    ]
    parts.extend(_side_block(x) for x in SIDE_BLOCK_X)
    parts.extend(_boom_block(x) for x in BOOM_BLOCK_X)

    clamp = box(243.0, 248.0, -8.0, 8.0, 62.0, 72.0)
    parts.append(
        Part(
            id="D1_side_belt_clamp",
            name="Transverse belt clamp",
            group=SIDE,
            solid=clamp,
            process="machined",
            material="aluminium",
            note="Clamp rear GT2 strand; confirm belt tooth engagement before drilling.",
            touches=("C4", "D1_lower"),
        )
    )
    return parts


def d2() -> list[Part]:
    """Place the reach drive and two idlers above the boom's positive-y face."""
    parts: list[Part] = []

    motor = box(107.0, 149.0, 1.0, 43.0, 30.5, 94.0)
    parts.append(
        Part(
            id="D2_motor",
            name="Closed-loop NEMA17 reach motor",
            group=SIDE,
            solid=motor,
            process="bought",
            material="steel",
            mass=NEMA17_MASS,
            note="42 mm face, 63.5 mm body, 31 mm M3 pattern; shaft points downward.",
            touches=("D1_lower",),
        )
    )

    shaft = cylinder("z", (128.0, 22.0, 16.5), 5.0, 28.0)
    parts.append(
        Part(
            id="D2_motor_shaft",
            name="Reach motor output shaft",
            group=SIDE,
            solid=shaft,
            process="bought",
            material="steel",
            mass=0.004,
            note="5 mm shaft envelope; verify actual protrusion and pulley seating.",
            touches=("D2_motor", "D2_pulley", "D1_lower"),
        )
    )

    pulley = cylinder(
        "z", (128.0, 22.0, BELT_CENTRE_Z), GT2_FLANGE_DIAMETER, GT2_PULLEY_WIDTH
    )
    pulley = drill(pulley, "z", [(128.0, 22.0, BELT_CENTRE_Z)], 5.0, 22.0)
    parts.append(
        Part(
            id="D2_pulley",
            name="GT2 20-tooth reach pulley",
            group=SIDE,
            solid=pulley,
            process="bought",
            material="aluminium",
            mass=0.018,
            note="12.73 mm pitch diameter, 16 mm flange; verify 10 mm belt tracking.",
            touches=("D2_motor_shaft", "D2_belt"),
        )
    )

    for x in (110.0, 146.0):
        idler = cylinder("z", (x, 21.0, BELT_CENTRE_Z), 13.0, 10.0)
        idler = drill(idler, "z", [(x, 21.0, BELT_CENTRE_Z)], 5.0, 12.0)
        parts.append(
            Part(
                id=f"D2_idler_{int(x)}",
                name="13 mm smooth reach idler",
                group=SIDE,
                solid=idler,
                process="bought",
                material="steel",
                mass=0.012,
                note="5 mm bore; align both idlers with the motor pulley belt plane.",
                touches=("D2_belt", "D2_idler_pin"),
            )
        )

        pin = cylinder("z", (x, 21.0, 14.5), 5.0, 20.0)
        parts.append(
            Part(
                id=f"D2_idler_pin_{int(x)}",
                name="Reach idler axle",
                group=SIDE,
                solid=pin,
                process="machined",
                material="steel",
                length=20.0,
                note="Turn 5 mm axle; retain with a removable end fastener.",
                touches=("D2_idler", "D1_lower"),
            )
        )

    return parts


def d3() -> list[Part]:
    """Make the telescoping boom and its longitudinal guide in the neutral reach pose."""
    boom = square_tube(
        "x", (BOOM_START, 0.0, 0.0), BOOM_END - BOOM_START, BOOM_SIZE, BOOM_WALL
    )

    rail = box(RAIL_START, RAIL_START + RAIL_LENGTH, -6.0, 6.0, 12.5, 20.5)
    rail_holes = [
        (RAIL_START + 12.5 + 25.0 * i, 0.0, 16.5)
        for i in range(26)
    ]
    rail = drill(rail, "z", rail_holes, 3.5, 10.0)

    parts = [
        Part(
            id="D3_boom",
            name="25 x 25 x 2 aluminium boom",
            group=REACH,
            solid=boom,
            process="tube",
            material="aluminium",
            length=BOOM_END - BOOM_START,
            note="Keep tube straight; machine nose bearing seats and guide mounting datum.",
            touches=("D3_rail", "D3_belt_clamp", "D4_nose", "D4_roll_shaft"),
        ),
        Part(
            id="D3_rail",
            name="MGNR12 longitudinal guide rail",
            group=REACH,
            solid=rail,
            process="bought",
            material="steel",
            mass=RAIL_LENGTH * MGN_RAIL_MASS_PER_MM,
            length=RAIL_LENGTH,
            note="650 mm MGNR12; 25 mm mounting pitch, M3 screws; verify end-hole offset.",
            touches=("D3_boom", "D1_boom_block"),
        ),
    ]

    for x, suffix in ((-433.0, "tail"), (219.0, "front")):
        clamp = box(x - 5.0, x + 5.0, 12.5, 17.5, -5.0, 5.0)
        parts.append(
            Part(
                id=f"D3_belt_clamp_{suffix}",
                name=f"Reach belt {suffix} anchor",
                group=REACH,
                solid=clamp,
                process="machined",
                material="aluminium",
                note="Secure the open GT2 belt end; keep the belt clear of the guide.",
                touches=("D3_boom", "D2_belt"),
            )
        )

    return parts


def _servo(part_id: str, x: float, y: float, z: float, note: str) -> Part:
    """Use the specified STS3215 catalogue envelope without guessing its internal geometry."""
    solid = box(
        x - SERVO_LENGTH / 2,
        x + SERVO_LENGTH / 2,
        y - SERVO_WIDTH / 2,
        y + SERVO_WIDTH / 2,
        z - SERVO_HEIGHT / 2,
        z + SERVO_HEIGHT / 2,
    )
    return Part(
        id=part_id,
        name="STS3215 serial servo",
        group=REACH,
        solid=solid,
        process="bought",
        material="aluminium",
        mass=SERVO_MASS,
        note=note,
        touches=("D4_tail_bracket", "D4_roll_drive", "D4_pull_link"),
    )


def d4() -> list[Part]:
    """Provide the rear actuation unit and independently supported rotating nose shaft."""
    parts: list[Part] = []

    bracket = box(-505.0, -440.0, -38.0, 38.0, -31.0, -26.0)
    bracket = drill(
        bracket,
        "z",
        [(-493.0, -25.0, -28.5), (-493.0, 25.0, -28.5),
         (-450.0, -25.0, -28.5), (-450.0, 25.0, -28.5)],
        5.5,
        7.0,
    )
    parts.append(
        Part(
            id="D4_tail_bracket",
            name="Tail servo mounting plate",
            group=REACH,
            solid=bracket,
            process="laser",
            material="aluminium",
            thickness=5.0,
            note="M5 mounting pattern; verify servo horn and cable exit clearances.",
            touches=("D3_boom", "D4_roll_servo", "D4_pull_servo"),
        )
    )

    parts.append(
        _servo(
            "D4_roll_servo",
            -477.0,
            25.0,
            21.0,
            "Roll actuator; use a 1:1 drive, measure output torque and mechanical backlash.",
        )
    )
    parts.append(
        _servo(
            "D4_pull_servo",
            -477.0,
            -25.0,
            21.0,
            "Pull actuator; 6 mm maximum stroke and 60 N design pull through a series spring.",
        )
    )

    shaft_length = ROLL_SHAFT_END - ROLL_SHAFT_START
    shaft = _ring(
        "x",
        ((ROLL_SHAFT_START + ROLL_SHAFT_END) / 2, 0.0, 0.0),
        ROLL_SHAFT_OD,
        ROLL_SHAFT_OD - 2 * ROLL_SHAFT_WALL,
        shaft_length,
    )
    parts.append(
        Part(
            id="D4_roll_shaft",
            name="12 x 1.5 hollow steel roll shaft",
            group=REACH,
            solid=shaft,
            process="tube",
            material="steel",
            length=shaft_length,
            note="Keep bore concentric; deburr rod passage; provide positive axial retention.",
            touches=("D3_boom", "D4_bearing", "D4_roll_drive", "D5"),
        )
    )

    rod = cylinder(
        "x",
        ((ROLL_SHAFT_START + ROLL_SHAFT_END) / 2, 0.0, 0.0),
        PULL_ROD_DIAMETER,
        shaft_length,
    )
    parts.append(
        Part(
            id="D4_pull_rod",
            name="4 mm gripper pull rod",
            group=REACH,
            solid=rod,
            process="machined",
            material="steel",
            length=shaft_length,
            note="Polish sliding surface; provide tail swivel and 6 mm travel stops.",
            touches=("D4_roll_shaft", "D4_pull_link", "D5"),
        )
    )

    nose = box(NOSE_START, NOSE_START + NOSE_LENGTH, -12.5, 12.5, -12.5, 12.5)
    nose = drill(nose, "x", [(NOSE_START + NOSE_LENGTH / 2, 0.0, 0.0)], BEARING_OD, 32.0)
    parts.append(
        Part(
            id="D4_nose",
            name="Front bearing carrier",
            group=REACH,
            solid=nose,
            process="machined",
            material="aluminium",
            length=NOSE_LENGTH,
            note="Bore 21 mm for two 6801-2RS bearings; machine axial shoulders and retention.",
            touches=("D3_boom", "D4_bearing", "D6"),
        )
    )

    for x, suffix in ((202.0, "rear"), (220.0, "front")):
        bearing = _ring("x", (x, 0.0, 0.0), BEARING_OD, BEARING_ID, BEARING_WIDTH)
        parts.append(
            Part(
                id=f"D4_bearing_{suffix}",
                name="6801-2RS bearing",
                group=REACH,
                solid=bearing,
                process="bought",
                material="steel",
                mass=BEARING_MASS,
                note="12 x 21 x 5 mm sealed bearing; confirm fit and axial spacing.",
                touches=("D4_nose", "D4_roll_shaft"),
            )
        )

    drive = _ring("x", (-462.0, 0.0, 0.0), 20.0, 12.0, 8.0)
    parts.append(
        Part(
            id="D4_roll_drive",
            name="Roll shaft drive hub",
            group=REACH,
            solid=drive,
            process="machined",
            material="aluminium",
            length=8.0,
            note="1:1 servo transmission interface; limit roll mechanically to plus/minus 105 degrees.",
            touches=("D4_roll_shaft", "D4_roll_servo"),
        )
    )

    link = box(-481.0, -473.0, -6.0, 6.0, -6.0, 6.0)
    link = drill(link, "x", [(-477.0, 0.0, 0.0)], 4.2, 10.0)
    parts.append(
        Part(
            id="D4_pull_link",
            name="Pull rod swivel link",
            group=REACH,
            solid=link,
            process="machined",
            material="steel",
            length=8.0,
            note="Fit swivel joint and series spring; calibrate 6 mm travel and 60 N pull.",
            touches=("D4_pull_rod", "D4_pull_servo"),
        )
    )

    return parts


def parts() -> list[Part]:
    """Return the D1-D4 manufacturing and catalogue parts in their neutral positions."""
    return [*d1(), *d2(), *d3(), *d4()]
