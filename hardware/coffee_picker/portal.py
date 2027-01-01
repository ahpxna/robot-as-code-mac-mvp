"""Section B: fixed portal, lift guides and belt drive for the coffee picker."""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube, slot_profile, both_sides


MAST_X = 200.0
MAST_Y = 466.0
MAST_Z0 = 80.0
MAST_LENGTH = 1820.0
PROFILE_SIZE = 40.0
PROFILE_MASS_PER_M = 1.74

BEAM_LENGTH = 892.0
BEAM_Z0 = 1860.0
CORNER_THICKNESS = 5.0

BRACE_X0 = -335.0
BRACE_Z0 = 231.0
BRACE_X1 = 200.0
BRACE_Z1 = 1000.0
BRACE_SIZE = 25.0
BRACE_WALL = 2.0
BRACE_LUG_THICKNESS = 5.0

RAIL_X = 200.0
RAIL_Y0 = 431.0
RAIL_Z0 = 325.0
RAIL_LENGTH = 1480.0
RAIL_WIDTH = 15.0
RAIL_DEPTH = 15.0
RAIL_PITCH = 60.0
RAIL_FIRST_HOLE = 20.0
RAIL_MASS_PER_M = 1.45

SHAFT_X = 150.0
SHAFT_Z = 305.0
SHAFT_DIAMETER = 15.0
SHAFT_LENGTH = 990.0
SHAFT_Y0 = -495.0

BOTTOM_PULLEY_Z = 305.0
TOP_PULLEY_Z = 1830.0
PULLEY_20_PITCH_DIAMETER = 31.83
PULLEY_20_FLANGE_DIAMETER = 36.0
PULLEY_20_WIDTH = 26.0
PULLEY_60_PITCH_DIAMETER = 95.49
PULLEY_60_FLANGE_DIAMETER = 103.0
PULLEY_60_WIDTH = 25.0

BELT_WIDTH = 15.0
BELT_THICKNESS = 1.0
BELT_Y = 436.0
BELT_X0 = 134.1
BELT_X1 = 165.9

BEARING_MASS = 0.12
BEARING_HOLE_PITCH = 53.0
BEARING_HOLE_DIAMETER = 7.0

MOTOR_X = 60.0
MOTOR_Z = 305.0
MOTOR_FACE_Y = 255.0
MOTOR_SIZE = 60.0
MOTOR_LENGTH = 105.0
MOTOR_MASS = 1.6
MOTOR_HOLE_PITCH = 47.14

BRAKE_Y = -270.0
BRAKE_DIAMETER = 98.0
BRAKE_LENGTH = 45.0
BRAKE_MASS = 1.2

OUTBOARD_PLATE_THICKNESS = 6.0
OUTBOARD_Y0 = 486.0
TOP_SLOT_TRAVEL = 20.0


def _profile_mass(length: float) -> float:
    """Use catalogue mass rather than the simplified slot geometry."""
    return length * PROFILE_MASS_PER_M / 1000.0


def _rail_holes() -> list[tuple[float, float, float]]:
    """Keep guide fixing holes on one common pitch."""
    return [
        (RAIL_X, RAIL_Y0 + RAIL_DEPTH / 2, RAIL_Z0 + RAIL_FIRST_HOLE + i * RAIL_PITCH)
        for i in range(25)
    ]


def _bearing_holes(y: float) -> list[tuple[float, float, float]]:
    """Match the two KFL002 mounting holes to the A8 pedestals."""
    return [
        (SHAFT_X, y, SHAFT_Z - BEARING_HOLE_PITCH / 2),
        (SHAFT_X, y, SHAFT_Z + BEARING_HOLE_PITCH / 2),
    ]


def _slot(
    solid: cq.Workplane,
    axis: str,
    centre: tuple[float, float, float],
    diameter: float,
    travel: float,
    depth: float,
    direction: str = "z",
) -> cq.Workplane:
    """Cut a round-ended adjustment slot without adding fastener solids."""
    x, y, z = centre
    delta = travel / 2

    if direction == "z":
        points = [(x, y, z - delta), (x, y, z + delta)]
        bridge = box(
            x - diameter / 2, x + diameter / 2,
            y - depth / 2, y + depth / 2,
            z - delta, z + delta,
        )
    else:
        points = [(x - delta, y, z), (x + delta, y, z)]
        bridge = box(
            x - delta, x + delta,
            y - depth / 2, y + depth / 2,
            z - diameter / 2, z + diameter / 2,
        )

    return drill(solid, axis, points, diameter, depth).cut(bridge)


def _annulus(
    axis: str,
    centre: tuple[float, float, float],
    outer_diameter: float,
    inner_diameter: float,
    width: float,
) -> cq.Workplane:
    """Represent a pulley or bearing by a machinable annular envelope."""
    return cylinder(axis, centre, outer_diameter, width).cut(
        cylinder(axis, centre, inner_diameter, width + 2)
    )


def b1_masts() -> list[Part]:
    """Stand the two lift guides on the existing A6 outrigger flanges."""
    solid = slot_profile(
        "z", (MAST_X, MAST_Y, MAST_Z0),
        MAST_LENGTH, PROFILE_SIZE, PROFILE_SIZE,
    )

    part = Part(
        id="B1_mast",
        name="Portal upright 40x40",
        group="base",
        solid=solid,
        process="profile",
        material="aluminium",
        length=MAST_LENGTH,
        mass=_profile_mass(MAST_LENGTH),
        note=(
            "Slot 8 profile. Inner face y=446. Bolt to A6 with M8 T-nuts "
            "at z=128,163,198,258. Check upright squareness before rail fitting."
        ),
        touches=("A6", "B2", "B3", "B4", "B5"),
    )
    return both_sides(part)


def b2_top_beam() -> list[Part]:
    """Tie the mast tops together without overlapping their profiles."""
    beam = slot_profile(
        "y", (MAST_X, 0, BEAM_Z0 + PROFILE_SIZE / 2),
        BEAM_LENGTH, PROFILE_SIZE, PROFILE_SIZE,
    )

    result = [
        Part(
            id="B2_top_beam",
            name="Portal top crossmember",
            group="base",
            solid=beam,
            process="profile",
            material="aluminium",
            length=BEAM_LENGTH,
            mass=_profile_mass(BEAM_LENGTH),
            note="Cut square to 892 mm; tap both end cores M8 and check portal diagonal.",
            touches=("B1", "B2"),
        )
    ]

    plate = box(220, 225, 406, 486, 1820, 1900)
    holes = [
        (222.5, y, z)
        for y, z in (
            (426, 1840), (426, 1880),
            (466, 1840), (466, 1880),
        )
    ]
    plate = drill(plate, "x", holes, 9.0, 12.0)

    result.extend(
        both_sides(
            Part(
                id="B2_corner",
                name="Top corner joining plate",
                group="base",
                solid=plate,
                process="laser",
                material="aluminium",
                thickness=CORNER_THICKNESS,
                note="Four M8 clearance holes; deburr and bolt into profile T-nuts.",
                touches=("B1", "B2_top_beam"),
            )
        )
    )
    return result


def b3_braces() -> list[Part]:
    """Triangulate the portal against fore-aft bending."""
    dx = BRACE_X1 - BRACE_X0
    dz = BRACE_Z1 - BRACE_Z0
    length = math.hypot(dx, dz)
    angle = -math.degrees(math.atan2(dx, dz))

    tube = (
        cq.Workplane("XY")
        .rect(BRACE_SIZE, BRACE_SIZE)
        .rect(BRACE_SIZE - 2 * BRACE_WALL, BRACE_SIZE - 2 * BRACE_WALL)
        .extrude(length - 70)
        .rotate((0, 0, 0), (0, 1, 0), angle)
        .translate((BRACE_X0 + 20, MAST_Y, BRACE_Z0 + 29))
    )

    result = both_sides(
        Part(
            id="B3_brace",
            name="Portal diagonal steel brace",
            group="base",
            solid=tube,
            process="tube",
            material="steel",
            length=length - 70,
            weldment="portal_brace",
            note="25x25x2 steel; mitre ends to fit the lug plates, then weld in a jig.",
            touches=("B3",),
        )
    )

    for suffix, x, z in (
        ("rear", BRACE_X0, BRACE_Z0),
        ("mast", BRACE_X1, BRACE_Z1),
    ):
        lug = box(x - 20, x + 20, MAST_Y - 2.5, MAST_Y + 2.5, z - 20, z + 20)
        lug = drill(lug, "y", [(x, MAST_Y, z)], 9.0, 10.0)

        result.extend(
            both_sides(
                Part(
                    id=f"B3_lug_{suffix}",
                    name=f"Portal brace {suffix} lug",
                    group="base",
                    solid=lug,
                    process="laser",
                    material="steel",
                    thickness=BRACE_LUG_THICKNESS,
                    weldment="portal_brace",
                    note="M8 clearance; fixture against A7 or mast before welding.",
                    touches=("A7", "B1", "B3_brace"),
                )
            )
        )

    return result


def b4_rails() -> list[Part]:
    """Put the purchased HGR15 guides on the mast inner faces."""
    rail = box(
        RAIL_X - RAIL_WIDTH / 2,
        RAIL_X + RAIL_WIDTH / 2,
        RAIL_Y0,
        RAIL_Y0 + RAIL_DEPTH,
        RAIL_Z0,
        RAIL_Z0 + RAIL_LENGTH,
    )
    rail = drill(rail, "y", _rail_holes(), 4.5, 20.0)

    return both_sides(
        Part(
            id="B4_rail",
            name="HGR15 vertical linear guide",
            group="base",
            solid=rail,
            process="bought",
            material="steel",
            length=RAIL_LENGTH,
            mass=RAIL_LENGTH * RAIL_MASS_PER_M / 1000.0,
            note=(
                "HGR15, 1480 mm; first fixing hole 20 mm from lower end, "
                "60 mm pitch. Align both rails parallel before tightening M4."
            ),
            touches=("B1", "C1", "C1_block"),
        )
    )


def b5_shaft() -> list[Part]:
    """Share the lower lift drive shaft across the portal."""
    shaft = cylinder(
        "y", (SHAFT_X, 0, SHAFT_Z),
        SHAFT_DIAMETER, SHAFT_LENGTH,
    )

    return [
        Part(
            id="B5_shaft",
            name="Lift transmission shaft",
            group="base",
            solid=shaft,
            process="machined",
            material="steel",
            length=SHAFT_LENGTH,
            note=(
                "15 mm ground steel shaft, 990 mm overall. Machine pulley and "
                "brake keyways after checking the purchased hubs; check runout."
            ),
            touches=("A8", "B5_bearing", "B5_lower_pulley", "B6",),
        )
    ]


def b5_bearings() -> list[Part]:
    """Support the common shaft at the A8 pedestals and outboard plates."""
    result: list[Part] = []

    for label, y in (("inner", 303.0), ("outer", 492.0)):
        bearing = _annulus(
            "y", (SHAFT_X, y, SHAFT_Z),
            36.0, SHAFT_DIAMETER, 14.0,
        )

        result.extend(
            both_sides(
                Part(
                    id=f"B5_bearing_{label}",
                    name=f"KFL002 {label} shaft bearing",
                    group="base",
                    solid=bearing,
                    process="bought",
                    material="steel",
                    mass=BEARING_MASS,
                    note=(
                        "KFL002 15 mm bore, 53 mm vertical mounting pitch, "
                        "two 7 mm holes. Confirm actual housing offset before assembly."
                    ),
                    touches=("A8", "B5_shaft", "B5_outboard_plate"),
                )
            )
        )

    return result


def b5_outboard_plates() -> list[Part]:
    """Carry the outer shaft bearings from the mast outer faces."""
    plate = box(110, 220, OUTBOARD_Y0, OUTBOARD_Y0 + OUTBOARD_PLATE_THICKNESS, 255, 355)
    plate = drill(plate, "y", _bearing_holes(489), BEARING_HOLE_DIAMETER, 12)

    return both_sides(
        Part(
            id="B5_outboard_plate",
            name="Lower outboard bearing plate",
            group="base",
            solid=plate,
            process="laser",
            material="steel",
            thickness=OUTBOARD_PLATE_THICKNESS,
            note=(
                "6 mm steel, bearing holes 53 mm apart at x=150, z=305. "
                "Fit to mast with M8 T-nuts; shim to align shaft bearings."
            ),
            touches=("B1", "B5_bearing_outer"),
        )
    )


def b5_pulleys() -> list[Part]:
    """Provide the two lower driven pulleys and adjustable upper idlers."""
    result: list[Part] = []

    for label, z in (("lower", BOTTOM_PULLEY_Z), ("upper", TOP_PULLEY_Z)):
        pulley = _annulus(
            "y", (SHAFT_X, BELT_Y, z),
            PULLEY_20_FLANGE_DIAMETER,
            SHAFT_DIAMETER,
            PULLEY_20_WIDTH,
        )

        result.extend(
            both_sides(
                Part(
                    id=f"B5_{label}_pulley",
                    name=f"HTD5M 20T {label} lift pulley",
                    group="base",
                    solid=pulley,
                    process="bought",
                    material="aluminium",
                    mass=0.10,
                    note=(
                        "HTD5M-15, 20 teeth, pitch diameter 31.83 mm, "
                        "36 mm flanges, 26 mm overall. Confirm bore and hub dimensions."
                    ),
                    touches=("B5_shaft", "B5_top_idler_shaft", "B5_belt"),
                )
            )
        )

    return result


def b5_top_idlers() -> list[Part]:
    """Give each upper pulley a supported shaft and vertical belt adjustment."""
    result: list[Part] = []

    shaft = cylinder("y", (SHAFT_X, BELT_Y, TOP_PULLEY_Z), 15.0, 45.0)
    result.extend(
        both_sides(
            Part(
                id="B5_top_idler_shaft",
                name="Upper idler axle",
                group="base",
                solid=shaft,
                process="machined",
                material="steel",
                length=45.0,
                note="15 mm axle; retain both ends, and verify bearing fit and end float.",
                touches=("B5_upper_pulley", "B5_top_idler_plate"),
            )
        )
    )

    plate = box(110, 220, 486, 492, 1770, 1880)
    plate = _slot(
        plate, "y", (SHAFT_X, 489, TOP_PULLEY_Z),
        16.0, TOP_SLOT_TRAVEL, 12.0,
    )

    result.extend(
        both_sides(
            Part(
                id="B5_top_idler_plate",
                name="Adjustable upper idler mounting plate",
                group="base",
                solid=plate,
                process="laser",
                material="steel",
                thickness=6.0,
                note=(
                    "Vertical 16 mm wide slot with 20 mm adjustment travel. "
                    "Set equal belt tension on both sides and lock the idler."
                ),
                touches=("B1", "B5_top_idler_shaft"),
            )
        )
    )
    return result


def _belt_loop(
    x0: float,
    x1: float,
    z0: float,
    z1: float,
    y: float,
) -> cq.Workplane:
    """Draw a thin continuous belt envelope around equal-diameter pulleys."""
    radius = (x1 - x0) / 2
    cx = (x0 + x1) / 2

    height = z1 - z0

    def stadium(offset: float, half_width: float) -> cq.Workplane:
        """Extrude the pitch line, moved out or in by half the belt thickness."""
        width = 2 * (radius + offset)
        return (
            cq.Workplane("XZ", origin=(cx, y, (z0 + z1) / 2))
            .slot2D(height + width, width, 90)
            .extrude(half_width, both=True)
        )

    return stadium(BELT_THICKNESS / 2, BELT_WIDTH / 2).cut(stadium(-BELT_THICKNESS / 2, BELT_WIDTH))


def b5_belts() -> list[Part]:
    """Show the lift belt path without filling the pulley interiors."""
    belt = _belt_loop(
        BELT_X0, BELT_X1,
        BOTTOM_PULLEY_Z, TOP_PULLEY_Z, BELT_Y,
    )

    return both_sides(
        Part(
            id="B5_belt",
            name="HTD5M-15 lift timing belt",
            group="base",
            solid=belt,
            process="bought",
            material="petg",
            mass=0.20,
            note=(
                "15 mm wide HTD5M belt; thin CAD loop is a motion envelope. "
                "Specify open-ended belt and clamp to C1 front strand. "
                "Verify tooth count and tension after final pulley centres."
            ),
            touches=("B5_lower_pulley", "B5_upper_pulley", "C1"),
        )
    )


def b6_motor() -> list[Part]:
    """Place the NEMA23 lift motor inside the upper ring."""
    body = box(
        MOTOR_X - MOTOR_SIZE / 2,
        MOTOR_X + MOTOR_SIZE / 2,
        MOTOR_FACE_Y - MOTOR_LENGTH,
        MOTOR_FACE_Y,
        MOTOR_Z - MOTOR_SIZE / 2,
        MOTOR_Z + MOTOR_SIZE / 2,
    )

    return [
        Part(
            id="B6_motor",
            name="NEMA23 closed-loop lift motor",
            group="base",
            solid=body,
            process="bought",
            material="steel",
            mass=MOTOR_MASS,
            note=(
                "60x60x105 mm, shaft 8x21, pilot 38.1x1.6, "
                "four 5 mm fixings on 47.14 mm square. "
                "Verify shaft direction and cable clearance."
            ),
            touches=("B6_motor_bracket", "B6_motor_pulley"),
        )
    ]


def b6_motor_bracket() -> list[Part]:
    """Provide a slotted folded bracket for drive belt adjustment."""
    horizontal = box(20, 100, 150, 255, 246, 251)
    vertical = box(20, 100, 250, 255, 251, 345)
    bracket = horizontal.union(vertical)

    for x in (MOTOR_X - MOTOR_HOLE_PITCH / 2, MOTOR_X + MOTOR_HOLE_PITCH / 2):
        for z in (MOTOR_Z - MOTOR_HOLE_PITCH / 2, MOTOR_Z + MOTOR_HOLE_PITCH / 2):
            bracket = _slot(
                bracket, "y", (x, 252.5, z),
                5.5, 12.0, 10.0, "x",
            )

    return [
        Part(
            id="B6_motor_bracket",
            name="Folded lift motor mounting bracket",
            group="base",
            solid=bracket,
            process="sheet",
            material="steel",
            thickness=5.0,
            note=(
                "Fold 5 mm steel to right angle. Four M5 motor slots with "
                "12 mm total x adjustment. Bolt foot to A1 upper ring; "
                "check motor pilot clearance before fabrication."
            ),
            touches=("A1", "B6_motor"),
        )
    ]


def b6_drive_pulleys() -> list[Part]:
    """Represent the 20:60 reduction between motor and lift shaft."""
    motor_pulley = _annulus(
        "y", (MOTOR_X, 275, MOTOR_Z),
        PULLEY_20_FLANGE_DIAMETER, 8.0, PULLEY_20_WIDTH,
    )
    shaft_pulley = _annulus(
        "y", (SHAFT_X, 275, SHAFT_Z),
        PULLEY_60_FLANGE_DIAMETER, SHAFT_DIAMETER, PULLEY_60_WIDTH,
    )

    return [
        Part(
            id="B6_motor_pulley",
            name="HTD5M 20T motor pulley",
            group="base",
            solid=motor_pulley,
            process="bought",
            material="aluminium",
            mass=0.10,
            note="20 teeth, 8 mm bore, 31.83 mm pitch diameter; confirm shaft key or clamp.",
            touches=("B6_motor", "B6_drive_belt"),
        ),
        Part(
            id="B6_shaft_pulley",
            name="HTD5M 60T shaft pulley",
            group="base",
            solid=shaft_pulley,
            process="bought",
            material="aluminium",
            mass=0.45,
            note="60 teeth, 15 mm bore, 95.49 mm pitch diameter, 103 mm flanges.",
            touches=("B5_shaft", "B6_drive_belt"),
        ),
    ]


def b6_drive_belt() -> list[Part]:
    """Show the reduction belt as a thin annular transmission envelope."""
    outer = (
        cq.Workplane("XZ", origin=(0, 275, 0))
        .center(105, SHAFT_Z)
        .ellipse(76, 52)
        .extrude(7.5, both=True)
    )
    inner = (
        cq.Workplane("XZ", origin=(0, 275, 0))
        .center(105, SHAFT_Z)
        .ellipse(75, 51)
        .extrude(9, both=True)
    )

    return [
        Part(
            id="B6_drive_belt",
            name="HTD5M-15 motor reduction belt envelope",
            group="base",
            solid=outer.cut(inner),
            process="bought",
            material="petg",
            mass=0.08,
            note=(
                "Schematic belt envelope for 20T-to-60T reduction. "
                "Select actual belt length from measured pulley centre distance."
            ),
            touches=("B6_motor_pulley", "B6_shaft_pulley"),
        )
    ]


def b6_brake() -> list[Part]:
    """Hold the lift shaft when motor power is removed."""
    brake = _annulus(
        "y", (SHAFT_X, BRAKE_Y, SHAFT_Z),
        BRAKE_DIAMETER, SHAFT_DIAMETER, BRAKE_LENGTH,
    )

    return [
        Part(
            id="B6_brake",
            name="24 V spring-applied lift holding brake",
            group="base",
            solid=brake,
            process="bought",
            material="steel",
            mass=BRAKE_MASS,
            note=(
                "Normally engaged, 6.5 Nm holding torque, 98 mm diameter, "
                "45 mm axial length. Confirm hub bore, key and reaction mounting "
                "from the selected brake drawing."
            ),
            touches=("B5_shaft", "B6_brake_bracket"),
        )
    ]


def b6_brake_bracket() -> list[Part]:
    """React the holding brake torque into the fixed base."""
    plate = box(95, 205, -300, -295, 246, 365)
    plate = drill(plate, "y", [(SHAFT_X, -297.5, SHAFT_Z)], 17.0, 10.0)

    return [
        Part(
            id="B6_brake_bracket",
            name="Lift brake reaction bracket",
            group="base",
            solid=plate,
            process="laser",
            material="steel",
            thickness=5.0,
            note=(
                "Brake reaction plate with 17 mm shaft clearance. "
                "Drill the actual brake fixing pattern after selecting the unit; "
                "attach to A8 without preloading the shaft."
            ),
            touches=("A8", "B6_brake"),
        )
    ]


def parts() -> list[Part]:
    """Build all fixed portal pieces in section B."""
    result: list[Part] = []
    builders = (
        b1_masts,
        b2_top_beam,
        b3_braces,
        b4_rails,
        b5_shaft,
        b5_bearings,
        b5_outboard_plates,
        b5_pulleys,
        b5_top_idlers,
        b5_belts,
        b6_motor,
        b6_motor_bracket,
        b6_drive_pulleys,
        b6_drive_belt,
        b6_brake,
        b6_brake_bracket,
    )
    for build in builders:
        result.extend(build())
    return result
