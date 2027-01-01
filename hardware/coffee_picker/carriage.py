"""Lift carriage C1-C6, drawn at boom-axis height zero (millimetres)."""

from math import cos, pi, radians, sin

import cadquery as cq

from .common import Part, box, cylinder, drill, slot_profile, both_sides


GROUP = "lift"
ALUMINIUM = "aluminium"
STEEL = "steel"

PLATE_T = 8.0
PLATE_Y = (410.0, 418.0)
BEAM_LENGTH = 820.0
BEAM_X = (160.0, 240.0)
BEAM_Z = (48.5, 88.5)
PROFILE_MASS_PER_MM = 3.0e-3

HGH_WIDTH = 34.0
HGH_LENGTH = 61.4
HGH_HEIGHT = 28.0
HGH_MASS = 0.180
HGH_PITCH = 26.0
HGH_CENTRES = (15.0, 135.0)
HGH_HOLE_D = 4.5
HGH_TOP_Y = 410.0
HGH_RAIL_FACE_Y = 431.0

BEAM_CORES_X = (180.0, 220.0)
BEAM_CORE_Z = 68.5
BEAM_BOLT_D = 9.0

MGNR_LENGTH = 815.0
MGNR_WIDTH = 12.0
MGNR_HEIGHT = 8.0
MGNR_MASS_PER_MM = 0.65e-3
MGNR_HOLE_PITCH = 25.0
MGNR_HOLE_D = 3.4
MGNR_FIRST_HOLE = 7.5

SIDE_MOTOR_SIZE = 42.0
SIDE_MOTOR_LENGTH = 63.5
SIDE_MOTOR_MASS = 0.500
SIDE_MOTOR_Y = -442.0
SIDE_MOTOR_X = 252.0
SIDE_BELT_Z = 67.0
SIDE_PULLEY_PITCH_D = 12.73
SIDE_PULLEY_FLANGE_D = 16.0
SIDE_PULLEY_WIDTH = 20.0
SIDE_PULLEY_MASS = 0.025
SIDE_BELT_WIDTH = 10.0
SIDE_BELT_THICKNESS = 1.0
SIDE_BELT_RADIUS = SIDE_PULLEY_PITCH_D / 2.0
SIDE_IDLER_Y = 442.0
SIDE_BELT_X_FRONT = SIDE_MOTOR_X + SIDE_BELT_RADIUS
SIDE_BELT_X_REAR = SIDE_MOTOR_X - SIDE_BELT_RADIUS

TRAY_X = (240.0, 390.0)
TRAY_Y = (-390.0, 390.0)
TRAY_FLOOR_Z = -100.0
TRAY_WALL_TOP = -45.0
TRAY_T = 1.5

CAMERA_SIZE = (90.0, 25.0, 25.0)
CAMERA_MASS = 0.075
CAMERA_LENS = (240.0, 0.0, 160.0)
CAMERA_TILT_DEG = 18.0


def _part(
    id: str,
    name: str,
    solid: cq.Workplane,
    process: str,
    material: str = ALUMINIUM,
    *,
    thickness: float | None = None,
    length: float | None = None,
    mass: float | None = None,
    note: str = "",
    touches: tuple[str, ...] = (),
) -> Part:
    """Keep the carriage records consistent."""
    return Part(
        id=id,
        name=name,
        group=GROUP,
        solid=solid,
        process=process,
        material=material,
        thickness=thickness,
        length=length,
        mass=mass,
        note=note,
        touches=touches,
    )


def _end_plate_holes() -> list[tuple[float, float, float]]:
    """Share the block mounting pattern with its mating end plate."""
    return [
        (200.0 + dx, 414.0, z + dz)
        for z in HGH_CENTRES
        for dx in (-HGH_PITCH / 2.0, HGH_PITCH / 2.0)
        for dz in (-HGH_PITCH / 2.0, HGH_PITCH / 2.0)
    ]


def _beam_holes() -> list[tuple[float, float, float]]:
    """Use the same beam-core coordinates on both end plates."""
    return [(x, 414.0, BEAM_CORE_Z) for x in BEAM_CORES_X]


def c1_end_plates() -> list[Part]:
    """Carry the lift blocks, crossbeam and removable tray."""
    outline = [
        (150.0, -20.0),
        (215.0, -20.0),
        (215.0, -100.0),
        (390.0, -100.0),
        (390.0, -20.0),
        (268.0, -20.0),
        (268.0, 56.0),
        (276.0, 56.0),
        (276.0, 78.0),
        (268.0, 78.0),
        (268.0, 170.0),
        (150.0, 170.0),
    ]

    plate = (
        cq.Workplane("XZ")
        .polyline(outline)
        .close()
        .extrude(-PLATE_T)
        .translate((0.0, PLATE_Y[0], 0.0))
    )

    plate = drill(plate, "y", _end_plate_holes(), HGH_HOLE_D, 20.0)
    plate = drill(plate, "y", _beam_holes(), BEAM_BOLT_D, 20.0)

    window = box(238.0, 268.0, 409.0, 419.0, 56.0, 78.0)
    plate = plate.cut(window)

    base = _part(
        "C1_end_plate",
        "Carriage end plate with tray arm",
        plate,
        "laser",
        thickness=PLATE_T,
        note=(
            "Deburr all edges. Ream guide mounting holes after checking actual HGH15CA "
            "hole positions. M8 beam screws enter the tapped extrusion cores. "
            "Keep the side-belt window free of sharp edges."
        ),
        touches=("C1", "C2", "C3", "C4", "C5", "B4", "B5"),
    )
    return both_sides(base)


def c1_hgh_blocks() -> list[Part]:
    """Represent all four purchased lift guide blocks."""
    result: list[Part] = []

    for index, z in enumerate(HGH_CENTRES, start=1):
        block = box(
            200.0 - HGH_WIDTH / 2.0,
            200.0 + HGH_WIDTH / 2.0,
            HGH_TOP_Y - HGH_HEIGHT,
            HGH_TOP_Y,
            z - HGH_LENGTH / 2.0,
            z + HGH_LENGTH / 2.0,
        )

        base = _part(
            f"C1_hgh_{index}",
            f"HGH15CA lift block {index}",
            block,
            "bought",
            STEEL,
            mass=HGH_MASS,
            note=(
                "HGH15CA, four M4 tapped holes on 26 x 26 mm. "
                "Check actual rail-to-top dimension and mounting orientation before machining."
            ),
            touches=("C1_end_plate", "B4"),
        )
        result.extend(both_sides(base))

    return result


def c1_belt_clamps() -> list[Part]:
    """Clamp the moving carriage to the front lift-belt strand."""
    result: list[Part] = []

    for index, (y0, y1) in enumerate(((428.0, 434.0), (438.0, 444.0)), start=1):
        clamp = box(164.0, 169.0, y0, y1, -5.0, 35.0)
        base = _part(
            f"C1_belt_clamp_{index}",
            f"Lift belt clamp jaw {index}",
            clamp,
            "machined",
            thickness=5.0,
            note=(
                "Machine a belt-compatible clamping face. Match the actual belt path and "
                "provide M4 clamp fasteners; do not crush the tensile cords."
            ),
            touches=("B5", "C1_end_plate", "C1_belt_clamp"),
        )
        result.extend(both_sides(base))

    return result


def c2_beam() -> list[Part]:
    """Tie the two lift plates with a removable 40 x 80 extrusion."""
    beam = slot_profile(
        "y",
        (200.0, 410.0, BEAM_CORE_Z),
        BEAM_LENGTH,
        width=80.0,
        height=40.0,
    )

    return [
        _part(
            "C2_beam",
            "40 x 80 transverse T-slot beam",
            beam,
            "profile",
            length=BEAM_LENGTH,
            mass=BEAM_LENGTH * PROFILE_MASS_PER_MM,
            note=(
                "Cut square to 820 mm. Tap both end cores M8 at x=180 and 220, "
                "z=68.5. Verify end-plate fit and rail alignment before final tightening."
            ),
            touches=("C1_end_plate", "C3", "C4", "C6", "D1"),
        )
    ]


def _rail_holes(x: float) -> list[tuple[float, float, float]]:
    """Distribute M3 mounting holes on the 25 mm rail pitch."""
    count = int((MGNR_LENGTH - 2.0 * MGNR_FIRST_HOLE) / MGNR_HOLE_PITCH) + 1
    return [
        (
            x,
            -MGNR_LENGTH / 2.0 + MGNR_FIRST_HOLE + i * MGNR_HOLE_PITCH,
            BEAM_Z[0] - MGNR_HEIGHT / 2.0,
        )
        for i in range(count)
    ]


def c3_rails() -> list[Part]:
    """Guide the side trolley along the underside of the beam."""
    result: list[Part] = []

    for index, x in enumerate(BEAM_CORES_X, start=1):
        rail = box(
            x - MGNR_WIDTH / 2.0,
            x + MGNR_WIDTH / 2.0,
            -MGNR_LENGTH / 2.0,
            MGNR_LENGTH / 2.0,
            BEAM_Z[0] - MGNR_HEIGHT,
            BEAM_Z[0],
        )

        result.append(
            _part(
                f"C3_rail_{index}",
                f"MGNR12 side guide rail {index}",
                rail,
                "bought",
                STEEL,
                length=MGNR_LENGTH,
                mass=MGNR_LENGTH * MGNR_MASS_PER_MM,
                note=(
                    "MGNR12, 815 mm, M3 mounting pitch 25 mm. Rail base at z=48.5; "
                    "align both rails parallel and measure trolley running resistance."
                ),
                touches=("C2", "D1"),
            )
        )

    return result


def c4_motor() -> list[Part]:
    """Put the side-drive motor outside the right end plate."""
    motor = box(
        SIDE_MOTOR_X - SIDE_MOTOR_SIZE / 2.0,
        SIDE_MOTOR_X + SIDE_MOTOR_SIZE / 2.0,
        SIDE_MOTOR_Y - SIDE_MOTOR_SIZE / 2.0,
        SIDE_MOTOR_Y + SIDE_MOTOR_SIZE / 2.0,
        SIDE_BELT_Z + 24.0,
        SIDE_BELT_Z + 24.0 + SIDE_MOTOR_LENGTH,
    )

    return [
        _part(
            "C4_motor",
            "NEMA17 closed-loop side motor",
            motor,
            "bought",
            STEEL,
            mass=SIDE_MOTOR_MASS,
            note=(
                "42 x 42 x 63.5 mm, four M3 holes on 31 mm square, 22 mm pilot, "
                "5 mm shaft. Confirm shaft direction and clearance above the belt."
            ),
            touches=("C4_motor_mount", "C4_drive_pulley"),
        )
    ]


def c4_motor_mount() -> list[Part]:
    """Support the vertical motor axis with a simple aluminium plate."""
    mount = box(226.0, 278.0, -468.0, -416.0, 86.0, 91.0)
    mount = drill(
        mount,
        "z",
        [(SIDE_MOTOR_X, SIDE_MOTOR_Y, 88.5)],
        23.0,
        10.0,
    )

    mounting = [
        (SIDE_MOTOR_X + dx, SIDE_MOTOR_Y + dy, 88.5)
        for dx in (-15.5, 15.5)
        for dy in (-15.5, 15.5)
    ]
    mount = drill(mount, "z", mounting, 3.5, 10.0)

    return [
        _part(
            "C4_motor_mount",
            "Side motor mounting plate",
            mount,
            "machined",
            thickness=5.0,
            note=(
                "Machine the motor pilot and M3 clearance pattern. "
                "Verify the pulley plane at z=67 before drilling attachment holes."
            ),
            touches=("C1_end_plate", "C4_motor", "C4_drive_pulley"),
        )
    ]


def c4_pulleys() -> list[Part]:
    """Represent the 20-tooth drive pulley and matching idler."""
    result: list[Part] = []

    for name, y in (("drive", SIDE_MOTOR_Y), ("idler", SIDE_IDLER_Y)):
        pulley = cylinder(
            "z",
            (SIDE_MOTOR_X, y, SIDE_BELT_Z),
            SIDE_PULLEY_FLANGE_D,
            SIDE_PULLEY_WIDTH,
        )
        pulley = drill(
            pulley,
            "z",
            [(SIDE_MOTOR_X, y, SIDE_BELT_Z)],
            5.0,
            SIDE_PULLEY_WIDTH + 2.0,
        )

        result.append(
            _part(
                f"C4_{name}_pulley",
                f"GT2 20T {name} pulley",
                pulley,
                "bought",
                STEEL,
                mass=SIDE_PULLEY_MASS,
                note=(
                    "GT2 2 mm pitch, 10 mm belt, 20 teeth, 12.73 mm pitch diameter. "
                    "Check bore, flanges and hub against the purchased component."
                ),
                touches=("C4_belt", "C4_motor", "C4_idler_shaft"),
            )
        )

    return result


def c4_idler_shaft() -> list[Part]:
    """Provide a simple removable shaft for the tensioning idler."""
    shaft = cylinder(
        "z",
        (SIDE_MOTOR_X, SIDE_IDLER_Y, SIDE_BELT_Z),
        5.0,
        32.0,
    )

    return [
        _part(
            "C4_idler_shaft",
            "Side belt idler shaft",
            shaft,
            "machined",
            STEEL,
            length=32.0,
            note=(
                "5 mm shaft; retain the pulley axially. "
                "Measure bearing fit and tensioner travel before final machining."
            ),
            touches=("C4_idler_pulley", "C4_idler_mount"),
        )
    ]


def c4_idler_mount() -> list[Part]:
    """Give the idler ten millimetres of belt-tension adjustment."""
    mount = box(226.0, 278.0, 416.0, 468.0, 86.0, 91.0)

    slot = (
        cq.Workplane("XY")
        .center(SIDE_MOTOR_X, SIDE_IDLER_Y)
        .slot2D(15.0, 5.5, angle=90.0)
        .extrude(10.0)
        .translate((0.0, 0.0, 84.0))
    )
    mount = mount.cut(slot)

    return [
        _part(
            "C4_idler_mount",
            "Adjustable side idler mounting plate",
            mount,
            "machined",
            thickness=5.0,
            note=(
                "Provide 10 mm effective tension travel along y. "
                "Lock the idler shaft after setting belt tension."
            ),
            touches=("C1_end_plate", "C4_idler_shaft"),
        )
    ]


def c4_belt() -> list[Part]:
    """Draw a thin closed GT2 loop around the vertical pulley axes."""
    y0 = SIDE_MOTOR_Y
    y1 = SIDE_IDLER_Y
    radius = SIDE_BELT_RADIUS
    outer = radius + SIDE_BELT_THICKNESS / 2.0
    inner = radius - SIDE_BELT_THICKNESS / 2.0

    path = (
        cq.Workplane("XY")
        .moveTo(SIDE_MOTOR_X + outer, y0)
        .lineTo(SIDE_MOTOR_X + outer, y1)
        .threePointArc((SIDE_MOTOR_X, y1 + outer), (SIDE_MOTOR_X - outer, y1))
        .lineTo(SIDE_MOTOR_X - outer, y0)
        .threePointArc((SIDE_MOTOR_X, y0 - outer), (SIDE_MOTOR_X + outer, y0))
        .close()
        .moveTo(SIDE_MOTOR_X + inner, y0)
        .threePointArc((SIDE_MOTOR_X, y0 - inner), (SIDE_MOTOR_X - inner, y0))
        .lineTo(SIDE_MOTOR_X - inner, y1)
        .threePointArc((SIDE_MOTOR_X, y1 + inner), (SIDE_MOTOR_X + inner, y1))
        .lineTo(SIDE_MOTOR_X + inner, y0)
        .close()
        .extrude(SIDE_BELT_WIDTH)
        .translate((0.0, 0.0, SIDE_BELT_Z - SIDE_BELT_WIDTH / 2.0))
    )

    centre_distance = SIDE_IDLER_Y - SIDE_MOTOR_Y
    pitch_length = 2.0 * centre_distance + 2.0 * pi * radius

    return [
        _part(
            "C4_belt",
            "GT2 side-axis timing belt",
            path,
            "bought",
            "tpu",
            mass=0.035,
            note=(
                f"10 mm wide GT2 belt; geometric pitch length {pitch_length:.1f} mm. "
                "Select a stock pitch length and confirm tensioner travel. "
                "The drawn loop is a smooth envelope without individual teeth."
            ),
            touches=("C4_drive_pulley", "C4_idler_pulley", "D1"),
        )
    ]


def c5_tray() -> list[Part]:
    """Make the harvest tray from a single folded aluminium blank."""
    floor = box(
        TRAY_X[0],
        TRAY_X[1],
        TRAY_Y[0],
        TRAY_Y[1],
        TRAY_FLOOR_Z,
        TRAY_FLOOR_Z + TRAY_T,
    )

    front = box(
        TRAY_X[1] - TRAY_T,
        TRAY_X[1],
        TRAY_Y[0],
        TRAY_Y[1],
        TRAY_FLOOR_Z + TRAY_T,
        TRAY_WALL_TOP,
    )
    rear = box(
        TRAY_X[0],
        TRAY_X[0] + TRAY_T,
        TRAY_Y[0],
        TRAY_Y[1],
        TRAY_FLOOR_Z + TRAY_T,
        TRAY_WALL_TOP,
    )
    left = box(
        TRAY_X[0] + TRAY_T,
        TRAY_X[1] - TRAY_T,
        TRAY_Y[1] - TRAY_T,
        TRAY_Y[1],
        TRAY_FLOOR_Z + TRAY_T,
        TRAY_WALL_TOP,
    )
    right = box(
        TRAY_X[0] + TRAY_T,
        TRAY_X[1] - TRAY_T,
        TRAY_Y[0],
        TRAY_Y[0] + TRAY_T,
        TRAY_FLOOR_Z + TRAY_T,
        TRAY_WALL_TOP,
    )

    tray = floor.union(front).union(rear).union(left).union(right)

    return [
        _part(
            "C5_tray",
            "Removable folded cherry collection tray",
            tray,
            "sheet",
            thickness=TRAY_T,
            note=(
                "Fold from 1.5 mm aluminium with 55 mm walls. "
                "Round exposed edges, close corners and verify hand removal "
                "with both latches released. Provide drain openings if required."
            ),
            touches=("C1_end_plate", "C5_latch"),
        )
    ]


def c5_latches() -> list[Part]:
    """Hold the tray while allowing tool-free removal."""
    latch = box(340.0, 365.0, 392.0, 408.0, -82.0, -65.0)

    base = _part(
        "C5_latch",
        "Tray quick-release latch",
        latch,
        "bought",
        STEEL,
        mass=0.060,
        note=(
            "Use a compact hand-operated over-centre latch. "
            "Confirm keeper engagement, retaining force and release clearance."
        ),
        touches=("C1_end_plate", "C5_tray"),
    )
    return both_sides(base)


def c6_post() -> list[Part]:
    """Raise the overview camera above the side-axis beam."""
    post = box(224.0, 244.0, -10.0, 10.0, 88.5, 145.0)
    foot = box(220.0, 248.0, -18.0, 18.0, 88.5, 93.5)
    post = post.union(foot)

    holes = [
        (234.0, y, 91.0)
        for y in (-13.0, 13.0)
    ]
    post = drill(post, "z", holes, 5.5, 10.0)

    return [
        _part(
            "C6_post",
            "D435i camera support post",
            post,
            "machined",
            thickness=20.0,
            note=(
                "Mount to the top T-slot. Set camera lens at x=240, y=0, z=160. "
                "Provide a rigid adjustable camera interface and cable strain relief."
            ),
            touches=("C2", "C6_camera", "C6_camera_bracket"),
        )
    ]


def c6_camera_bracket() -> list[Part]:
    """Set the camera downward pitch without moving its lens reference."""
    bracket = box(232.0, 248.0, -18.0, 18.0, 143.0, 148.0)

    return [
        _part(
            "C6_camera_bracket",
            "D435i tilt mounting bracket",
            bracket,
            "machined",
            thickness=5.0,
            note=(
                "Set the optical axis 18 degrees downward. "
                "Measure the actual D435i optical-centre offset before fixing the bracket."
            ),
            touches=("C6_post", "C6_camera"),
        )
    ]


def c6_camera() -> list[Part]:
    """Represent the purchased D435i at the specified lens position."""
    camera = box(
        CAMERA_LENS[0] - CAMERA_SIZE[2] / 2.0,
        CAMERA_LENS[0] + CAMERA_SIZE[2] / 2.0,
        -CAMERA_SIZE[0] / 2.0,
        CAMERA_SIZE[0] / 2.0,
        CAMERA_LENS[2] - CAMERA_SIZE[1] / 2.0,
        CAMERA_LENS[2] + CAMERA_SIZE[1] / 2.0,
    )

    camera = camera.rotate(
        CAMERA_LENS,
        (CAMERA_LENS[0], CAMERA_LENS[1] + 1.0, CAMERA_LENS[2]),
        -CAMERA_TILT_DEG,
    )

    return [
        _part(
            "C6_camera",
            "Intel RealSense D435i",
            camera,
            "bought",
            mass=CAMERA_MASS,
            note=(
                "90 x 25 x 25 mm envelope, 75 g. Lens reference x=240, y=0, z=160; "
                "optical axis tilted 18 degrees down. "
                "Verify the actual lens location, cable exit and unobstructed field of view."
            ),
            touches=("C6_camera_bracket", "C6_post"),
        )
    ]


def parts() -> list[Part]:
    """Build all lift-carriage items in their common assembly coordinates."""
    result: list[Part] = []

    result.extend(c1_end_plates())
    result.extend(c1_hgh_blocks())
    result.extend(c1_belt_clamps())
    result.extend(c2_beam())
    result.extend(c3_rails())
    result.extend(c4_motor())
    result.extend(c4_motor_mount())
    result.extend(c4_pulleys())
    result.extend(c4_idler_shaft())
    result.extend(c4_idler_mount())
    result.extend(c4_belt())
    result.extend(c5_tray())
    result.extend(c5_latches())
    result.extend(c6_post())
    result.extend(c6_camera_bracket())
    result.extend(c6_camera())

    return result
