"""Base frame and purchased equipment for the coffee picker, in millimetres."""

from __future__ import annotations

import math
from dataclasses import replace

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube, both_sides


GROUP = "base"
WELDMENT = "base_frame"

TUBE_SIZE = 30.0
TUBE_WALL = 2.0
UPPER_Z = (216.0, 246.0)
LOWER_Z = (80.0, 110.0)
FRAME_SIDE_Y = 335.0
FRAME_END_X = 350.0
FRAME_CROSS_HALF_LENGTH = 320.0

DRIVE_X = 0.0
DRIVE_Z = 130.0
DRIVE_PLATE_THICKNESS = 8.0
DRIVE_PILOT_DIAMETER = 62.0
DRIVE_BOLT_CIRCLE = 75.0
DRIVE_BOLT_DIAMETER = 6.6
DRIVE_WHEEL_Y = 410.0
DRIVE_WHEEL_DIAMETER = 260.0
DRIVE_WHEEL_WIDTH = 85.0

CASTER_X = 267.5
CASTER_HOLE_X = 80.0
CASTER_HOLE_Y = 105.0
CASTER_HOLE_DIAMETER = 11.0
CASTER_SWIVEL_OFFSET = 54.0
CASTER_WHEEL_DIAMETER = 150.0
CASTER_WHEEL_WIDTH = 40.0
CASTER_HEIGHT = 190.0

OUTRIGGER_Y0 = 350.0
OUTRIGGER_Y1 = 440.0
OUTRIGGER_FLANGE_Y1 = 446.0
OUTRIGGER_X = 200.0
REAR_BRACE_X = -335.0

PEDESTAL_Y0 = 297.0
PEDESTAL_Y1 = 303.0
PEDESTAL_BORE_X = 150.0
PEDESTAL_BORE_Z = 305.0
PEDESTAL_BORE_DIAMETER = 32.0
PEDESTAL_BOLT_PITCH = 53.0

BATTERY_X = 20.0
BATTERY_SIZE = (168.0, 260.0, 218.0)
BATTERY_MASS = 8.9

DECK_Z = 246.0
DECK_THICKNESS = 3.0
LIDAR_X = 395.0
LIDAR_Z0 = 160.0
LIDAR_Z1 = 205.0

GEARBOX_MASS = 2.3
GEAR_MOTOR_MASS = 2.5
WHEEL_MASS = 2.5
CASTER_MASS = 2.0
LIDAR_MASS = 0.2

DRIVE_BOLT_OFFSETS = tuple(
    (
        DRIVE_BOLT_CIRCLE / 2.0 * math.cos(math.radians(angle)),
        DRIVE_BOLT_CIRCLE / 2.0 * math.sin(math.radians(angle)),
    )
    for angle in (45.0, 135.0, 225.0, 315.0)
)

CASTER_HOLE_OFFSETS = tuple(
    (dx, dy)
    for dx in (-CASTER_HOLE_X / 2.0, CASTER_HOLE_X / 2.0)
    for dy in (-CASTER_HOLE_Y / 2.0, CASTER_HOLE_Y / 2.0)
)

MAST_FLANGE_HOLES = (128.0, 163.0, 198.0, 258.0)
REAR_FLANGE_HOLES = (199.0, 263.0)


def _part(
    identifier: str,
    name: str,
    solid: cq.Workplane,
    process: str,
    *,
    material: str = "steel",
    thickness: float | None = None,
    length: float | None = None,
    mass: float | None = None,
    weld: bool = False,
    note: str = "",
    touches: tuple[str, ...] = (),
) -> Part:
    """Keep all part records consistent with the shared CAD vocabulary."""
    return Part(
        id=identifier,
        name=name,
        group=GROUP,
        solid=solid,
        process=process,
        material=material,
        thickness=thickness,
        length=length,
        mass=mass,
        weldment=WELDMENT if weld else None,
        note=note,
        touches=touches,
    )


def _paired(part: Part) -> list[Part]:
    """Create explicitly identified left and right pieces."""
    return both_sides(part)


def _tube(
    identifier: str,
    name: str,
    axis: str,
    start: tuple[float, float, float],
    length: float,
    *,
    note: str = "",
    touches: tuple[str, ...] = (),
) -> Part:
    """Use actual hollow stock instead of a solid mass approximation."""
    return _part(
        identifier,
        name,
        square_tube(axis, start, length, TUBE_SIZE, TUBE_WALL),
        "tube",
        length=length,
        weld=True,
        note=note,
        touches=touches,
    )


def _caster_holes(x: float, z: float) -> list[tuple[float, float, float]]:
    """Share the caster drilling pattern between mounts and loose shims."""
    return [(x + dx, dy, z) for dx, dy in CASTER_HOLE_OFFSETS]


def _drive_holes(y: float) -> list[tuple[float, float, float]]:
    """Share the gearbox bolt circle between mating components."""
    return [
        (DRIVE_X + dx, y, DRIVE_Z + dz)
        for dx, dz in DRIVE_BOLT_OFFSETS
    ]


def _pedestal_holes(y: float) -> list[tuple[float, float, float]]:
    """Share the KFL002 vertical fixing pattern with the portal."""
    return [
        (PEDESTAL_BORE_X, y, PEDESTAL_BORE_Z + dz)
        for dz in (-PEDESTAL_BOLT_PITCH / 2.0, PEDESTAL_BOLT_PITCH / 2.0)
    ]


def a1() -> list[Part]:
    """Make the upper ring the primary square datum for the frame."""
    result: list[Part] = []

    longitudinal = _tube(
        "A1_longitudinal",
        "Upper longitudinal tube",
        "x",
        (-350.0, FRAME_SIDE_Y, 231.0),
        700.0,
        note="Cut square; establish the upper ring datum before welding.",
        touches=("A1", "A3", "A4", "A5", "A10"),
    )
    result.extend(_paired(longitudinal))

    for x, label in (
        (-335.0, "rear"),
        (-200.0, "rear_inner"),
        (200.0, "front_inner"),
        (335.0, "front"),
    ):
        result.append(
            _tube(
                f"A1_cross_{label}",
                f"Upper cross tube {label}",
                "y",
                (x, -320.0, 231.0),
                640.0,
                note="Fit between longitudinal tubes; check diagonal squareness.",
                touches=("A1", "A3", "A5", "A8", "A10", "A11"),
            )
        )

    return result


def a2() -> list[Part]:
    """Leave the drive gap and both caster sweep regions unobstructed."""
    result: list[Part] = []

    for label, x0, length in (
        ("front", 75.0, 275.0),
        ("rear", -350.0, 275.0),
    ):
        result.extend(
            _paired(
                _tube(
                    f"A2_longitudinal_{label}",
                    f"Lower longitudinal {label}",
                    "x",
                    (x0, FRAME_SIDE_Y, 95.0),
                    length,
                    note="Maintain the centre drive gap and open caster sweep.",
                    touches=("A2", "A3", "A4", "A9"),
                )
            )
        )

    for label, x in (("front", 110.0), ("rear", -110.0)):
        result.append(
            _tube(
                f"A2_cross_{label}",
                f"Lower cross tube {label}",
                "y",
                (x, -320.0, 95.0),
                640.0,
                note="Keep the end bays clear of caster sweep.",
                touches=("A2", "A9"),
            )
        )

    return result


def a3() -> list[Part]:
    """Connect the two rings at their specified vertical stations."""
    result: list[Part] = []

    for x, label in (
        (-335.0, "rear"),
        (-200.0, "rear_inner"),
        (200.0, "front_inner"),
        (335.0, "front"),
    ):
        result.extend(
            _paired(
                _tube(
                    f"A3_upright_{label}",
                    f"Frame upright {label}",
                    "z",
                    (x, FRAME_SIDE_Y, 110.0),
                    106.0,
                    note="Fixture upright at 90 degrees; weld after checking ring diagonals.",
                    touches=("A1", "A2", "A3"),
                )
            )
        )

    return result


def a4() -> list[Part]:
    """Provide a common gearbox pilot and bolt-circle datum."""
    plate = box(-120.0, 120.0, 350.0, 358.0, 80.0, 246.0)
    plate = drill(
        plate,
        "y",
        [(DRIVE_X, 354.0, DRIVE_Z)],
        DRIVE_PILOT_DIAMETER,
        20.0,
    )
    plate = drill(plate, "y", _drive_holes(354.0), DRIVE_BOLT_DIAMETER, 20.0)

    return _paired(
        _part(
            "A4_drive_plate",
            "Gearbox mounting plate",
            plate,
            "laser",
            thickness=DRIVE_PLATE_THICKNESS,
            weld=True,
            note="Pilot bore 62; verify real NMRV040 bolt circle before laser cutting.",
            touches=("A1", "A2", "A12_gearbox", "B1"),
        )
    )


def a5() -> list[Part]:
    """Carry the caster plates and separate shim packs."""
    result: list[Part] = []

    for label, x in (("front", CASTER_X), ("rear", -CASTER_X)):
        x0, x1 = (185.0, 350.0) if x > 0 else (-350.0, -185.0)
        plate = box(x0, x1, -85.0, 85.0, 208.0, 216.0)
        plate = drill(plate, "z", _caster_holes(x, 212.0), CASTER_HOLE_DIAMETER, 20.0)

        result.append(
            _part(
                f"A5_plate_{label}",
                f"{label.capitalize()} caster mounting plate",
                plate,
                "laser",
                thickness=8.0,
                weld=True,
                note="Drill 80 x 105 pattern; keep caster swivel envelope unobstructed.",
                touches=("A1", "A5", "A12_caster"),
            )
        )

        z = 198.0 if label == "front" else 198.0
        shim = box(x - 55.0, x + 55.0, -70.0, 70.0, z, z + 10.0)
        shim = drill(shim, "z", _caster_holes(x, z + 5.0), 11.0, 14.0)

        result.append(
            _part(
                f"A5_shim10_{label}",
                f"{label.capitalize()} caster 10 mm shim",
                shim,
                "laser",
                thickness=10.0,
                note="Loose bolted shim; deburr mating faces.",
                touches=("A5_plate", "A12_caster"),
            )
        )

        if label == "front":
            thin = box(x - 55.0, x + 55.0, -70.0, 70.0, 190.0, 198.0)
            thin = drill(thin, "z", _caster_holes(x, 194.0), 11.0, 12.0)
            result.append(
                _part(
                    "A5_shim8_front",
                    "Front caster additional shim",
                    thin,
                    "laser",
                    thickness=8.0,
                    note="Additional front shim establishes the 8 mm rear caster clearance.",
                    touches=("A5_shim10_front", "A12_caster"),
                )
            )

    return result


def a6() -> list[Part]:
    """Establish the mast bolt pattern once for both portal sides."""
    result: list[Part] = []

    for z, label in ((95.0, "lower"), (231.0, "upper")):
        result.extend(
            _paired(
                _tube(
                    f"A6_stub_{label}",
                    f"Mast outrigger {label}",
                    "y",
                    (OUTRIGGER_X, OUTRIGGER_Y0, z),
                    OUTRIGGER_Y1 - OUTRIGGER_Y0,
                    note="Square the stub to the mast flange before welding.",
                    touches=("A4", "A6", "B1"),
                )
            )
        )

    flange = box(180.0, 220.0, 440.0, 446.0, 80.0, 270.0)
    flange = drill(
        flange,
        "y",
        [(OUTRIGGER_X, 443.0, z) for z in MAST_FLANGE_HOLES],
        9.0,
        10.0,
    )

    result.extend(
        _paired(
            _part(
                "A6_flange",
                "Mast mounting flange",
                flange,
                "laser",
                thickness=6.0,
                weld=True,
                note="Four 9 mm clearance holes; match B1 mast T-nut positions.",
                touches=("A6_stub", "B1"),
            )
        )
    )

    return result


def a7() -> list[Part]:
    """Provide the rear brace attachment without changing mast geometry."""
    result = _paired(
        _tube(
            "A7_stub",
            "Rear brace outrigger",
            "y",
            (REAR_BRACE_X, 350.0, 231.0),
            90.0,
            note="Align with rear upper-ring corner.",
            touches=("A1", "A7", "B3"),
        )
    )

    flange = box(-355.0, -315.0, 440.0, 446.0, 186.0, 276.0)
    flange = drill(
        flange,
        "y",
        [(REAR_BRACE_X, 443.0, z) for z in REAR_FLANGE_HOLES],
        9.0,
        10.0,
    )

    result.extend(
        _paired(
            _part(
                "A7_flange",
                "Rear brace flange",
                flange,
                "laser",
                thickness=6.0,
                weld=True,
                note="Two 9 mm clearance holes; match B3 brace lugs.",
                touches=("A7_stub", "B3"),
            )
        )
    )
    return result


def a8() -> list[Part]:
    """Locate lift-shaft bearings from one shared bore centre."""
    plate = box(110.0, 215.0, 297.0, 303.0, 246.0, 345.0)
    plate = drill(
        plate,
        "y",
        [(PEDESTAL_BORE_X, 300.0, PEDESTAL_BORE_Z)],
        PEDESTAL_BORE_DIAMETER,
        10.0,
    )
    plate = drill(plate, "y", _pedestal_holes(300.0), 7.0, 10.0)

    return _paired(
        _part(
            "A8_pedestal",
            "Lift shaft bearing pedestal",
            plate,
            "laser",
            thickness=6.0,
            weld=True,
            note="Bore 32 and two 7 mm holes at 53 pitch; line-check both bearings after welding.",
            touches=("A1_cross_front_inner", "B5", "B5_bearing"),
        )
    )


def a9() -> list[Part]:
    """Keep the battery tray removable for service."""
    tray = box(-130.0, 130.0, -150.0, 150.0, 77.0, 80.0)

    mounting = [
        (x, y, 78.5)
        for x in (-110.0, 110.0)
        for y in (-125.0, 125.0)
    ]
    tray = drill(tray, "z", mounting, 6.6, 8.0)

    for x in (-95.0, 95.0):
        for y in (-105.0, 105.0):
            slot = box(x - 12.0, x + 12.0, y - 3.5, y + 3.5, 76.0, 81.0)
            tray = tray.cut(slot)

    return [
        _part(
            "A9_battery_tray",
            "Removable battery tray",
            tray,
            "sheet",
            thickness=3.0,
            note="Deburr four strap slots; use M6 fixings and isolate the battery from steel.",
            touches=("A2", "A12_battery"),
        )
    ]


def a10() -> list[Part]:
    """Make a removable deck with access to the battery and lift pedestals."""
    deck = box(-350.0, 350.0, -320.0, 320.0, DECK_Z, DECK_Z + DECK_THICKNESS)

    openings = (
        (-70.0, 110.0, -136.0, 136.0),
        (105.0, 225.0, 285.0, 315.0),
        (105.0, 225.0, -315.0, -285.0),
        (235.0, 275.0, 285.0, 320.0),
        (235.0, 275.0, -320.0, -285.0),
    )
    for x0, x1, y0, y1 in openings:
        deck = deck.cut(box(x0, x1, y0, y1, 245.0, 250.0))

    mounting = [
        (x, y, 247.5)
        for x in (-300.0, -150.0, 0.0, 150.0, 300.0)
        for y in (-305.0, 305.0)
        if not (105.0 <= x <= 225.0)
    ]
    mounting.extend(
        (x, y, 247.5)
        for x in (-300.0, 300.0)
        for y in (-225.0, -75.0, 75.0, 225.0)
    )
    deck = drill(deck, "z", mounting, 5.5, 8.0)

    return [
        _part(
            "A10_deck",
            "Removable aluminium service deck",
            deck,
            "sheet",
            material="aluminium",
            thickness=DECK_THICKNESS,
            note="M5 clearance holes; verify mast, pedestal and belt access before cutting.",
            touches=("A1", "A8", "B5", "A12_electronics"),
        )
    ]


def a11() -> list[Part]:
    """Position the lidar ahead of the frame with an unobstructed scan."""
    arm = box(335.0, 410.0, -30.0, 30.0, 202.0, 205.0)
    upright = box(392.0, 395.0, -30.0, 30.0, 160.0, 205.0)
    bracket = arm.union(upright)

    return [
        _part(
            "A11_lidar_bracket",
            "Front lidar support",
            bracket,
            "sheet",
            thickness=3.0,
            note="Bend and fasten to front cross tube; confirm lidar cable and scan clearance.",
            touches=("A1_cross_front", "A12_lidar"),
        )
    ]


def _gearbox(side: str) -> Part:
    """Represent the worm gearbox as a drillable purchased envelope."""
    sign = 1.0 if side == "L" else -1.0
    cy = sign * 311.0
    body = box(-50.0, 50.0, cy - 39.0, cy + 39.0, 80.0, 201.5)
    body = drill(body, "y", [(0.0, cy, DRIVE_Z)], 18.0, 90.0)

    return _part(
        f"A12_gearbox_{side}",
        f"{side} NMRV040 worm gearbox",
        body,
        "bought",
        mass=GEARBOX_MASS,
        note="Envelope only; confirm output face, bore and 75 mm bolt circle on actual gearbox.",
        touches=("A4", "A12_shaft", "A12_motor"),
    )


def _gear_motor(side: str) -> Part:
    """Draw the gearbox input motor separately for mass accounting."""
    sign = 1.0 if side == "L" else -1.0
    motor = cylinder("x", (-140.0, sign * 311.0, 170.0), 70.0, 180.0)

    return _part(
        f"A12_motor_{side}",
        f"{side} worm drive motor",
        motor,
        "bought",
        mass=GEAR_MOTOR_MASS,
        note="70 diameter by 180 long; motor points toward negative x.",
        touches=("A12_gearbox",),
    )


def _wheel(side: str) -> Part:
    """Place the drive-wheel envelope on the specified track."""
    sign = 1.0 if side == "L" else -1.0
    wheel = cylinder(
        "y",
        (0.0, sign * DRIVE_WHEEL_Y, DRIVE_Z),
        DRIVE_WHEEL_DIAMETER,
        DRIVE_WHEEL_WIDTH,
    )
    wheel = drill(
        wheel,
        "y",
        [(0.0, sign * DRIVE_WHEEL_Y, DRIVE_Z)],
        18.0,
        90.0,
    )

    return _part(
        f"A12_wheel_{side}",
        f"{side} 3.00-4 drive wheel",
        wheel,
        "bought",
        mass=WHEEL_MASS,
        note="260 diameter, 85 wide; verify hub fit and tyre-to-frame clearance.",
        touches=("A12_shaft",),
    )


def _wheel_shaft(side: str) -> Part:
    """Bridge the gearbox output and wheel hub with an 18 mm shaft."""
    sign = 1.0 if side == "L" else -1.0
    shaft = cylinder(
        "y",
        (0.0, sign * 373.0, DRIVE_Z),
        18.0,
        100.0,
    )

    return _part(
        f"A12_shaft_{side}",
        f"{side} wheel drive shaft",
        shaft,
        "machined",
        note="18 mm shaft; confirm gearbox keyway, hub retention and actual engagement.",
        touches=("A12_gearbox", "A12_wheel"),
    )


def _caster(label: str, x: float, top_z: float) -> Part:
    """Use one envelope for each purchased swivel caster assembly."""
    plate = box(x - 55.0, x + 55.0, -70.0, 70.0, top_z - 8.0, top_z)
    swivel = cylinder(
        "z",
        (x, 0.0, top_z - 45.0),
        55.0,
        74.0,
    )
    wheel = cylinder(
        "y",
        (x + CASTER_SWIVEL_OFFSET, 0.0, top_z - CASTER_HEIGHT + 75.0),
        CASTER_WHEEL_DIAMETER,
        CASTER_WHEEL_WIDTH,
    )
    solid = plate.union(swivel).union(wheel)

    return _part(
        f"A12_caster_{label}",
        f"{label.capitalize()} 150 mm swivel caster",
        solid,
        "bought",
        mass=CASTER_MASS,
        note="Swivel offset 54; confirm mounting orientation and full swept clearance.",
        touches=("A5_plate", "A5_shim"),
    )


def a12() -> list[Part]:
    """Include every base-mounted purchased item as a mass-carrying envelope."""
    result: list[Part] = []

    for side in ("L", "R"):
        result.extend(
            (
                _gearbox(side),
                _gear_motor(side),
                _wheel(side),
                _wheel_shaft(side),
            )
        )

    result.append(_caster("front", CASTER_X, 190.0))
    result.append(_caster("rear", -CASTER_X, 198.0))

    battery = box(
        BATTERY_X - BATTERY_SIZE[0] / 2.0,
        BATTERY_X + BATTERY_SIZE[0] / 2.0,
        -BATTERY_SIZE[1] / 2.0,
        BATTERY_SIZE[1] / 2.0,
        80.0,
        80.0 + BATTERY_SIZE[2],
    )
    result.append(
        _part(
            "A12_battery",
            "51.2 V 20 Ah LiFePO4 battery",
            battery,
            "bought",
            mass=BATTERY_MASS,
            note="Strap to tray; protect terminals and provide a service disconnect.",
            touches=("A9", "A10"),
        )
    )

    lidar = cylinder("z", (LIDAR_X, 0.0, 182.5), 77.0, 45.0)
    result.append(
        _part(
            "A12_lidar",
            "2D navigation lidar",
            lidar,
            "bought",
            mass=LIDAR_MASS,
            note="77 diameter, 45 high; keep the horizontal scan plane unobstructed.",
            touches=("A11",),
        )
    )

    electronics = box(-340.0, -80.0, -250.0, 250.0, 249.0, 359.0)
    result.append(
        _part(
            "A12_electronics",
            "Electronics enclosure",
            electronics,
            "bought",
            mass=0.0,
            note="260 x 500 x 110 envelope; replace zero placeholder with measured catalogue mass.",
            touches=("A10",),
        )
    )

    return result


def parts() -> list[Part]:
    """Return the complete base in stable item order for assembly and export."""
    result: list[Part] = []
    for build in (a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12):
        result.extend(build())
    return result
