"""D5 rolling cherry gripper and D6 fixed D405 camera mount, in millimetres."""

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, both_sides


HEAD_START = 238.0
HEAD_END = 262.0
HEAD_SIZE = 25.0
SHAFT_DIAMETER = 12.0
ROD_DIAMETER = 4.0

PIVOT_X = 250.0
PIVOT_Y = 8.5
PIVOT_DIAMETER = 3.0
FINGER_END_X = 317.0
FINGER_THICKNESS = 3.0
FINGER_HEIGHT = 8.0

OPEN_GAP = 32.0
CLOSED_GAP = 8.0
CONTACT_X = 310.0
CHERRY_DIAMETER = 14.0

PAD_LENGTH = 12.0
PAD_THICKNESS = 1.5
PAD_HEIGHT = 8.0
PAD_CUP_DEPTH = 0.6

ROD_PULL = 60.0
MAX_STROKE = 6.0
LEVER_RADIUS = 12.0
LINK_LENGTH = 14.0
LINK_PIN_DIAMETER = 3.0
CROSS_PIN_DIAMETER = 3.0

HEAD_BORE_DEPTH = 12.0
HEAD_CLAMP_DIAMETER = 3.2

D405_SIZE = (42.0, 42.0, 23.0)
D405_MASS = 0.058
D405_LENS = (288.0, 0.0, 58.0)
D405_TILT = 27.0

BRACKET_THICKNESS = 3.0
BRACKET_WIDTH = 20.0

# The open tip is at y=16; the closed tip is at y=4.
# The fingers rotate symmetrically about their z-axis pivot pins.
FINGER_LENGTH = FINGER_END_X - PIVOT_X
OPEN_ANGLE = math.degrees(math.asin((OPEN_GAP / 2 - PIVOT_Y) / FINGER_LENGTH))
CLOSED_ANGLE = math.degrees(math.asin((CLOSED_GAP / 2 - PIVOT_Y) / FINGER_LENGTH))
ANGLE_TRAVEL = math.radians(OPEN_ANGLE - CLOSED_ANGLE)

# A symmetric toggle linkage converts axial rod travel into finger rotation.
# The effective lever arm is chosen to remain within the specified stroke.
LINKAGE_STROKE = 2.0 * LEVER_RADIUS * math.sin(ANGLE_TRAVEL / 2)
GRIP_FORCE = ROD_PULL * LINKAGE_STROKE / (OPEN_GAP - CLOSED_GAP)


def _rotate_about_pivot(solid: cq.Workplane, angle_deg: float) -> cq.Workplane:
    """Rotate a left finger about its fixed pivot without moving the pin."""
    return solid.rotate(
        (PIVOT_X, PIVOT_Y, 0),
        (PIVOT_X, PIVOT_Y, 1),
        angle_deg,
    )


def finger(angle_deg: float) -> cq.Workplane:
    """Draw one left finger at the requested angle; zero points along +x."""
    root_x = PIVOT_X
    tip_x = FINGER_END_X

    body = box(
        root_x,
        tip_x,
        PIVOT_Y - FINGER_THICKNESS / 2,
        PIVOT_Y + FINGER_THICKNESS / 2,
        -FINGER_HEIGHT / 2,
        FINGER_HEIGHT / 2,
    )

    body = drill(
        body,
        "z",
        [(PIVOT_X, PIVOT_Y, 0)],
        PIVOT_DIAMETER + 0.2,
        FINGER_HEIGHT + 2,
    )

    return _rotate_about_pivot(body, angle_deg)


def _finger_pair() -> list[Part]:
    """Use mirrored fingers so that both jaws move symmetrically."""
    left = Part(
        id="D5_finger",
        name="Pivoting cherry finger",
        group="roll",
        solid=finger(OPEN_ANGLE),
        process="machined",
        material="aluminium",
        thickness=FINGER_THICKNESS,
        note=(
            f"Open angle {OPEN_ANGLE:.2f} deg; closed angle "
            f"{CLOSED_ANGLE:.2f} deg. Ream pivot for 3 mm pin; "
            "deburr all cherry-facing edges."
        ),
        touches=("D5_pivot", "D5_pad", "D5_lever"),
    )
    return both_sides(left)


def _head() -> Part:
    """Carry the two jaw pivots and clamp onto the rolling shaft."""
    solid = box(
        HEAD_START,
        HEAD_END,
        -HEAD_SIZE / 2,
        HEAD_SIZE / 2,
        -HEAD_SIZE / 2,
        HEAD_SIZE / 2,
    )

    solid = drill(
        solid,
        "x",
        [(HEAD_START + HEAD_BORE_DEPTH / 2, 0, 0)],
        SHAFT_DIAMETER + 0.1,
        HEAD_BORE_DEPTH,
    )

    solid = drill(
        solid,
        "x",
        [((HEAD_START + HEAD_END) / 2, 0, 0)],
        ROD_DIAMETER + 0.4,
        HEAD_END - HEAD_START + 2,
    )

    solid = drill(
        solid,
        "z",
        [(PIVOT_X, PIVOT_Y, 0), (PIVOT_X, -PIVOT_Y, 0)],
        PIVOT_DIAMETER + 0.1,
        HEAD_SIZE + 2,
    )

    solid = drill(
        solid,
        "z",
        [(HEAD_START + 5, 0, 0)],
        HEAD_CLAMP_DIAMETER,
        HEAD_SIZE + 2,
    )

    return Part(
        id="D5_head",
        name="Rolling gripper head",
        group="roll",
        solid=solid,
        process="machined",
        material="aluminium",
        note=(
            f"Head {HEAD_SIZE:g} square, x={HEAD_START:g}..{HEAD_END:g}. "
            f"Tip gap {OPEN_GAP:g} mm open, {CLOSED_GAP:g} mm closed; "
            f"linkage stroke {LINKAGE_STROKE:.2f} mm "
            f"(maximum {MAX_STROKE:g} mm). "
            f"Ideal total closing force at {ROD_PULL:g} N rod pull: "
            f"{GRIP_FORCE:.2f} N, or {GRIP_FORCE / 2:.2f} N per jaw; "
            "actual force depends on linkage losses and contact position. "
            "Ream pivot bores together; split-clamp shaft after alignment."
        ),
        touches=("D4_roll_shaft", "D4_pull_rod", "D5_pivot", "D5_finger"),
    )


def _pivot_pins() -> list[Part]:
    """Provide removable pins for the two independent finger pivots."""
    pin = Part(
        id="D5_pivot",
        name="Finger pivot pin",
        group="roll",
        solid=cylinder(
            "z",
            (PIVOT_X, PIVOT_Y, 0),
            PIVOT_DIAMETER,
            FINGER_HEIGHT + 2,
        ),
        process="machined",
        material="steel",
        length=FINGER_HEIGHT + 2,
        note="3 mm ground pin; retain axially without clamping the finger.",
        touches=("D5_head", "D5_finger"),
    )
    return both_sides(pin)


def _pads() -> list[Part]:
    """Add compliant contact pads with shallow cherry-facing cups."""
    pad_x0 = CONTACT_X - PAD_LENGTH / 2
    pad_x1 = CONTACT_X + PAD_LENGTH / 2
    pad_y0 = OPEN_GAP / 2 - PAD_THICKNESS
    pad_y1 = OPEN_GAP / 2

    pad = box(
        pad_x0,
        pad_x1,
        pad_y0,
        pad_y1,
        -PAD_HEIGHT / 2,
        PAD_HEIGHT / 2,
    )

    cup = cylinder(
        "y",
        (CONTACT_X, pad_y0, 0),
        CHERRY_DIAMETER,
        2 * PAD_CUP_DEPTH,
    )
    pad = pad.cut(cup)

    left = Part(
        id="D5_pad",
        name="Soft cherry contact pad",
        group="roll",
        solid=pad,
        process="print",
        material="tpu",
        thickness=PAD_THICKNESS,
        note=(
            f"Print in soft TPU; {PAD_CUP_DEPTH:g} mm shallow cup. "
            "Bond to finger after machining; verify cherry contact force."
        ),
        touches=("D5_finger",),
    )
    return both_sides(left)


def _levers() -> list[Part]:
    """Connect each finger to the central rod through a short lever."""
    lever_x0 = PIVOT_X - LEVER_RADIUS
    lever_x1 = PIVOT_X
    lever_y0 = PIVOT_Y - 2
    lever_y1 = PIVOT_Y + 2

    lever = box(
        lever_x0,
        lever_x1,
        lever_y0,
        lever_y1,
        -2,
        2,
    )

    lever = drill(
        lever,
        "z",
        [
            (PIVOT_X, PIVOT_Y, 0),
            (lever_x0 + 2, PIVOT_Y, 0),
        ],
        LINK_PIN_DIAMETER + 0.2,
        6,
    )

    left = Part(
        id="D5_lever",
        name="Finger actuation lever",
        group="roll",
        solid=lever,
        process="machined",
        material="aluminium",
        thickness=4,
        note=(
            f"Nominal lever radius {LEVER_RADIUS:g} mm; "
            "ream 3 mm pin holes and verify linkage clearance."
        ),
        touches=("D5_finger", "D5_pivot", "D5_link"),
    )
    return both_sides(left)


def _links() -> list[Part]:
    """Transmit motion from the cross pin to both jaw levers."""
    link = box(
        PIVOT_X - LINK_LENGTH,
        PIVOT_X,
        PIVOT_Y - 1.5,
        PIVOT_Y + 1.5,
        -1.5,
        1.5,
    )

    link = drill(
        link,
        "z",
        [
            (PIVOT_X - LINK_LENGTH + 2, PIVOT_Y, 0),
            (PIVOT_X - 2, PIVOT_Y, 0),
        ],
        LINK_PIN_DIAMETER + 0.2,
        5,
    )

    left = Part(
        id="D5_link",
        name="Jaw connecting link",
        group="roll",
        solid=link,
        process="machined",
        material="steel",
        thickness=3,
        note="Use reamed 3 mm joints; verify full 32-to-8 mm jaw travel.",
        touches=("D5_lever", "D5_cross_pin"),
    )
    return both_sides(left)


def _cross_pin() -> Part:
    """Provide a common transverse joint for the two actuation links."""
    return Part(
        id="D5_cross_pin",
        name="Common actuation cross pin",
        group="roll",
        solid=cylinder(
            "y",
            (PIVOT_X - LINK_LENGTH + 2, 0, 0),
            CROSS_PIN_DIAMETER,
            2 * PIVOT_Y,
        ),
        process="machined",
        material="steel",
        length=2 * PIVOT_Y,
        note="3 mm ground pin; connect to pull rod with a swivelling clevis.",
        touches=("D4_pull_rod", "D5_link"),
    )


def _d405_bracket() -> Part:
    """Support the camera above the stationary boom without rolling."""
    foot = box(
        238,
        258,
        -BRACKET_WIDTH / 2,
        BRACKET_WIDTH / 2,
        30,
        30 + BRACKET_THICKNESS,
    )

    upright = box(
        255,
        255 + BRACKET_THICKNESS,
        -BRACKET_WIDTH / 2,
        BRACKET_WIDTH / 2,
        30,
        58,
    )

    bracket = foot.union(upright)

    bracket = drill(
        bracket,
        "z",
        [(245, -6, 31.5), (245, 6, 31.5)],
        3.2,
        5,
    )

    return Part(
        id="D6_D405_bracket",
        name="Fixed nose camera bracket",
        group="reach",
        solid=bracket,
        process="sheet",
        material="aluminium",
        thickness=BRACKET_THICKNESS,
        note=(
            "3 mm aluminium bracket on stationary nose block. "
            "Keep rolling head clear; set lens to 27 degrees downward. "
            "Verify mounting holes against the actual D405 housing."
        ),
        touches=("D4_nose_block", "D6_D405"),
    )


def _d405() -> Part:
    """Draw the purchased D405 as a tilted rectangular envelope."""
    sx, sy, sz = D405_SIZE

    camera = box(
        D405_LENS[0] - sx / 2,
        D405_LENS[0] + sx / 2,
        D405_LENS[1] - sy / 2,
        D405_LENS[1] + sy / 2,
        D405_LENS[2] - sz / 2,
        D405_LENS[2] + sz / 2,
    )

    camera = camera.rotate(
        D405_LENS,
        (D405_LENS[0], D405_LENS[1] + 1, D405_LENS[2]),
        D405_TILT,
    )

    return Part(
        id="D6_D405",
        name="Intel RealSense D405 camera",
        group="reach",
        solid=camera,
        process="bought",
        material="aluminium",
        mass=D405_MASS,
        note=(
            f"Purchased D405 envelope {sx:g} x {sy:g} x {sz:g} mm; "
            f"lens at {D405_LENS}, tilted {D405_TILT:g} degrees down. "
            "Confirm actual lens offset and mounting pattern before drilling."
        ),
        touches=("D6_D405_bracket",),
    )


def parts() -> list[Part]:
    """Return the rolling gripper and stationary nose camera assembly."""
    result = [
        _head(),
        *_finger_pair(),
        *_pivot_pins(),
        *_pads(),
        *_levers(),
        *_links(),
        _cross_pin(),
        _d405_bracket(),
        _d405(),
    ]
    return result
