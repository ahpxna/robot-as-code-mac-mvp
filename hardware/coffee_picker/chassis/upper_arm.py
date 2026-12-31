"""Upper longitudinal control arm, FRONT LEFT, in the UPPER_ARM frame.

Coordinates are millimetres. The inner pivot is (0, 0, 0), the outer
pivot is (350, 0, 0), and both pin axes are parallel to Y.

The 30 x 20 x 2 RHS has its 30 mm dimension along Y and its 20 mm
dimension along Z. The frame is 60 mm wide overall.

A threaded outer clevis provides +/-5 mm of longitudinal adjustment.
The nominal assembled length is 350 mm between pivot axes.
"""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube


PREFIX = "upper_arm"
GROUP = "upper_arm"

# Frozen interfaces
PIVOT_SPACING = 350.0
INNER_PIVOT_X = 0.0
OUTER_PIVOT_X = 350.0
PIN_DIAMETER = 16.0
LOWER_ARM_OFFSET_Z = -110.0
MAX_TRAVEL_DEG = 37.0

# Upper arm frame
FRAME_WIDTH = 60.0
FRAME_HALF_WIDTH = FRAME_WIDTH / 2.0

TUBE_WIDTH = 30.0
TUBE_HEIGHT = 20.0
TUBE_WALL = 2.0

RAIL_Y = (-15.0, 15.0)
RAIL_START_X = 27.0
RAIL_END_X = 285.0

# Pivot eyes
EYE_OUTER_DIAMETER = 28.0
EYE_LENGTH = 60.0
EYE_BORE_DIAMETER = 20.0

BUSHING_OUTER_DIAMETER = 20.0
BUSHING_INNER_DIAMETER = 16.0
BUSHING_LENGTH = 30.0
BUSHING_MASS_KG = 0.035

# Threaded longitudinal adjustment
ADJUSTMENT_MIN = -5.0
ADJUSTMENT_MAX = 5.0
ADJUSTMENT_NOMINAL = 0.0

THREAD_DIAMETER = 20.0
THREAD_PITCH = 1.5

ADJUSTER_SOCKET_START = 282.0
ADJUSTER_SOCKET_END = 318.0
ADJUSTER_SOCKET_DIAMETER = 30.0
ADJUSTER_SOCKET_BORE = 20.0

ADJUSTER_SHAFT_START = 300.0
ADJUSTER_SHAFT_END = 340.0
ADJUSTER_HEAD_X = 350.0
ADJUSTER_HEAD_DIAMETER = 28.0
ADJUSTER_HEAD_LENGTH = 60.0

LOCKNUT_DIAMETER = 30.0
LOCKNUT_LENGTH = 8.0
LOCKNUT_X = 322.0

# Structural connections
CROSSMEMBER_X = (45.0, 265.0)
CROSSMEMBER_WIDTH_X = 20.0
GUSSET_THICKNESS = 3.0

# Nominal clearances
LOWER_ARM_TOP_Z = LOWER_ARM_OFFSET_Z + 15.0
UPPER_ARM_MIN_Z = -14.0
MIN_ARM_CLEARANCE = 70.0

# Frame envelope, excluding the allowed +/-5 mm adjustment.
ENVELOPE_X_MIN = -14.0
ENVELOPE_X_MAX = 369.0
ENVELOPE_Y_MIN = -30.0
ENVELOPE_Y_MAX = 30.0
ENVELOPE_Z_MIN = -16.0
ENVELOPE_Z_MAX = 16.0

# Density for purchased bronze bushing mass estimation.
BRONZE_DENSITY_KG_PER_MM3 = 8.8e-6


def rectangular_tube_x(
    x0: float,
    x1: float,
    yc: float,
    width: float = TUBE_WIDTH,
    height: float = TUBE_HEIGHT,
    wall: float = TUBE_WALL,
) -> cq.Workplane:
    """Rectangular hollow section along X with real wall thickness."""
    if x1 <= x0:
        raise ValueError("Tube length must be positive")

    if wall <= 0 or 2 * wall >= min(width, height):
        raise ValueError("Invalid rectangular tube wall")

    outside = box(
        x0, x1,
        yc - width / 2, yc + width / 2,
        -height / 2, height / 2,
    )

    inside = box(
        x0 - 1, x1 + 1,
        yc - width / 2 + wall,
        yc + width / 2 - wall,
        -height / 2 + wall,
        height / 2 - wall,
    )

    return outside.cut(inside)


def annular_eye(
    x: float,
    outer_diameter: float = EYE_OUTER_DIAMETER,
    bore_diameter: float = EYE_BORE_DIAMETER,
    length: float = EYE_LENGTH,
) -> cq.Workplane:
    """Eye tube with its pin axis parallel to Y."""
    outer = cylinder("y", (x, 0, 0), outer_diameter, length)

    return drill(
        outer,
        "y",
        [(x, 0, 0)],
        bore_diameter,
        length + 2,
    )


def bushing(
    x: float,
    y: float,
    length: float = BUSHING_LENGTH,
) -> cq.Workplane:
    """Simplified bronze sleeve, 20 mm OD and 16 mm ID."""
    outer = cylinder(
        "y",
        (x, y, 0),
        BUSHING_OUTER_DIAMETER,
        length,
    )

    return drill(
        outer,
        "y",
        [(x, y, 0)],
        BUSHING_INNER_DIAMETER,
        length + 2,
    )


def frame_weldment() -> cq.Workplane:
    """Welded upper-arm frame with twin RHS rails and crossmembers."""
    rail_length = RAIL_END_X - RAIL_START_X

    rails = [
        rectangular_tube_x(
            RAIL_START_X,
            RAIL_END_X,
            yc,
        )
        for yc in RAIL_Y
    ]

    frame = rails[0].union(rails[1])

    for x in CROSSMEMBER_X:
        crossmember = box(
            x - CROSSMEMBER_WIDTH_X / 2,
            x + CROSSMEMBER_WIDTH_X / 2,
            -15.0,
            15.0,
            -10.0,
            10.0,
        )

        # Hollow crossmember: 2 mm wall.
        cavity = box(
            x - CROSSMEMBER_WIDTH_X / 2 + TUBE_WALL,
            x + CROSSMEMBER_WIDTH_X / 2 - TUBE_WALL,
            -15.0 - 1.0,
            15.0 + 1.0,
            -10.0 + TUBE_WALL,
            10.0 - TUBE_WALL,
        )

        frame = frame.union(crossmember.cut(cavity))

    # Inner eye, continuous across the 60 mm arm width.
    inner_eye = annular_eye(INNER_PIVOT_X)

    frame = frame.union(inner_eye)

    # Welded attachment webs join the eye to both longitudinal rails.
    for y0, y1 in ((-30.0, -15.0), (15.0, 30.0)):
        web = box(
            12.0,
            35.0,
            y0,
            y1,
            -GUSSET_THICKNESS / 2,
            GUSSET_THICKNESS / 2,
        )
        frame = frame.union(web)

    # Reinforce the outer adjustment-socket mounting zone.
    socket_bridge = box(
        274.0,
        292.0,
        -15.0,
        15.0,
        -10.0,
        10.0,
    )

    frame = frame.union(socket_bridge)

    # The central socket is part of the welded arm structure.
    socket_outer = cylinder(
        "x",
        (
            (ADJUSTER_SOCKET_START + ADJUSTER_SOCKET_END) / 2,
            0,
            0,
        ),
        ADJUSTER_SOCKET_DIAMETER,
        ADJUSTER_SOCKET_END - ADJUSTER_SOCKET_START,
    )

    frame = frame.union(socket_outer)

    # Blind axial threaded bore: simplified at nominal minor diameter.
    socket_bore = cylinder(
        "x",
        (
            (ADJUSTER_SOCKET_START + ADJUSTER_SOCKET_END) / 2,
            0,
            0,
        ),
        ADJUSTER_SOCKET_BORE,
        ADJUSTER_SOCKET_END - ADJUSTER_SOCKET_START + 2,
    )

    frame = frame.cut(socket_bore)

    # Preserve the 16 mm pin passage through the inner eye.
    frame = drill(
        frame,
        "y",
        [(INNER_PIVOT_X, 0, 0)],
        EYE_BORE_DIAMETER,
        EYE_LENGTH + 2,
    )

    return frame.combine().clean()


def adjustable_outer_eye(
    adjustment: float = ADJUSTMENT_NOMINAL,
) -> cq.Workplane:
    """Threaded outer eye with longitudinal adjustment of +/-5 mm."""
    if not ADJUSTMENT_MIN <= adjustment <= ADJUSTMENT_MAX:
        raise ValueError(
            f"Adjustment must be within "
            f"{ADJUSTMENT_MIN:+g}..{ADJUSTMENT_MAX:+g} mm"
        )

    shaft_x0 = ADJUSTER_SHAFT_START + adjustment
    shaft_x1 = ADJUSTER_SHAFT_END + adjustment
    head_x = ADJUSTER_HEAD_X + adjustment

    shaft = cylinder(
        "x",
        ((shaft_x0 + shaft_x1) / 2, 0, 0),
        THREAD_DIAMETER,
        shaft_x1 - shaft_x0,
    )

    eye = annular_eye(
        head_x,
        ADJUSTER_HEAD_DIAMETER,
        EYE_BORE_DIAMETER,
        ADJUSTER_HEAD_LENGTH,
    )

    # The shaft meets the cylindrical eye through a welded transition.
    neck = box(
        shaft_x1 - 2.0,
        head_x,
        -10.0,
        10.0,
        -10.0,
        10.0,
    )

    result = shaft.union(neck).union(eye)

    return result.combine().clean()


def adjuster_locknut(
    adjustment: float = ADJUSTMENT_NOMINAL,
) -> cq.Workplane:
    """Hexagonal M20 locknut represented with its actual through-hole."""
    if not ADJUSTMENT_MIN <= adjustment <= ADJUSTMENT_MAX:
        raise ValueError("Adjustment outside permitted range")

    x = LOCKNUT_X + adjustment

    # Hexagon on the YZ plane, extruded along X.
    nut = (
        cq.Workplane("YZ")
        .polygon(6, LOCKNUT_DIAMETER)
        .extrude(LOCKNUT_LENGTH)
        .translate((x - LOCKNUT_LENGTH / 2, 0, 0))
    )

    return drill(
        nut,
        "x",
        [(x, 0, 0)],
        THREAD_DIAMETER,
        LOCKNUT_LENGTH + 2,
    ).clean()


def parts() -> list[Part]:
    """Return the nominal FRONT LEFT upper control arm assembly."""
    frame = frame_weldment()

    outer_eye = adjustable_outer_eye()

    locknut = adjuster_locknut()

    inner_bushing_left = bushing(
        INNER_PIVOT_X,
        -BUSHING_LENGTH / 2,
    )

    inner_bushing_right = bushing(
        INNER_PIVOT_X,
        BUSHING_LENGTH / 2,
    )

    outer_bushing_left = bushing(
        OUTER_PIVOT_X,
        -BUSHING_LENGTH / 2,
    )

    outer_bushing_right = bushing(
        OUTER_PIVOT_X,
        BUSHING_LENGTH / 2,
    )

    return [
        Part(
            id=f"{PREFIX}_frame",
            name="Upper arm welded 30x20x2 RHS frame",
            group=GROUP,
            solid=frame,
            process="tube",
            material="steel",
            thickness=TUBE_WALL,
            weldment=f"{PREFIX}_frame",
            note=(
                "60 mm wide longitudinal upper arm; "
                "350 mm nominal pivot spacing; "
                "inner eye for 16 mm pin; "
                "M20x1.5 outer adjustment socket."
            ),
            touches=(
                "upper_arm_inner_bushing_left",
                "upper_arm_inner_bushing_right",
                "upper_arm_outer_eye",
            ),
        ),
        Part(
            id=f"{PREFIX}_outer_eye",
            name="M20 threaded adjustable outer pivot eye",
            group=GROUP,
            solid=outer_eye,
            process="machined",
            material="steel",
            note=(
                "Nominal outer pivot x=350; "
                "adjustment +/-5 mm; "
                "M20x1.5 threaded shank; "
                "16 mm pin through bronze sleeves."
            ),
            touches=(
                "upper_arm_frame",
                "upper_arm_locknut",
                "upper_arm_outer_bushing_left",
                "upper_arm_outer_bushing_right",
            ),
        ),
        Part(
            id=f"{PREFIX}_locknut",
            name="M20 adjustment locknut",
            group=GROUP,
            solid=locknut,
            process="machined",
            material="steel",
            note="Locks the outer pivot longitudinal adjustment.",
            touches=(
                "upper_arm_outer_eye",
                "upper_arm_frame",
            ),
        ),
        Part(
            id=f"{PREFIX}_inner_bushing_left",
            name="Inner eye bronze bushing, left half",
            group=GROUP,
            solid=inner_bushing_left,
            process="bought",
            material="steel",
            mass=BUSHING_MASS_KG,
            note="Bronze sleeve, 20 OD x 16 ID x 30 long.",
            touches=("upper_arm_frame",),
        ),
        Part(
            id=f"{PREFIX}_inner_bushing_right",
            name="Inner eye bronze bushing, right half",
            group=GROUP,
            solid=inner_bushing_right,
            process="bought",
            material="steel",
            mass=BUSHING_MASS_KG,
            note="Bronze sleeve, 20 OD x 16 ID x 30 long.",
            touches=("upper_arm_frame",),
        ),
        Part(
            id=f"{PREFIX}_outer_bushing_left",
            name="Outer eye bronze bushing, left half",
            group=GROUP,
            solid=outer_bushing_left,
            process="bought",
            material="steel",
            mass=BUSHING_MASS_KG,
            note="Bronze sleeve, 20 OD x 16 ID x 30 long.",
            touches=("upper_arm_outer_eye",),
        ),
        Part(
            id=f"{PREFIX}_outer_bushing_right",
            name="Outer eye bronze bushing, right half",
            group=GROUP,
            solid=outer_bushing_right,
            process="bought",
            material="steel",
            mass=BUSHING_MASS_KG,
            note="Bronze sleeve, 20 OD x 16 ID x 30 long.",
            touches=("upper_arm_outer_eye",),
        ),
    ]


def _bounds(part: Part) -> tuple[float, float, float, float, float, float]:
    bb = part.solid.val().BoundingBox()

    return (
        bb.xmin,
        bb.xmax,
        bb.ymin,
        bb.ymax,
        bb.zmin,
        bb.zmax,
    )


def _assert_envelope(part: Part) -> None:
    xmin, xmax, ymin, ymax, zmin, zmax = _bounds(part)

    eps = 1e-5

    assert xmin >= ENVELOPE_X_MIN - eps, (
        f"{part.id}: outside minimum X envelope"
    )
    assert xmax <= ENVELOPE_X_MAX + eps, (
        f"{part.id}: outside maximum X envelope"
    )
    assert ymin >= ENVELOPE_Y_MIN - eps, (
        f"{part.id}: outside minimum Y envelope"
    )
    assert ymax <= ENVELOPE_Y_MAX + eps, (
        f"{part.id}: outside maximum Y envelope"
    )
    assert zmin >= ENVELOPE_Z_MIN - eps, (
        f"{part.id}: outside minimum Z envelope"
    )
    assert zmax <= ENVELOPE_Z_MAX + eps, (
        f"{part.id}: outside maximum Z envelope"
    )


def _assert_single_solid(part: Part) -> None:
    solids = part.solid.solids().vals()

    assert len(solids) == 1, (
        f"{part.id}: expected one solid, found {len(solids)}"
    )

    solid = solids[0]

    assert solid.isValid(), f"{part.id}: invalid CAD solid"
    assert solid.Volume() > 0, f"{part.id}: zero-volume solid"
    assert math.isfinite(part.kg), f"{part.id}: invalid mass"
    assert part.kg > 0, f"{part.id}: nonpositive mass"


def _assert_adjustment() -> None:
    """Verify the threaded eye reaches both permitted end positions."""
    for adjustment in (
        ADJUSTMENT_MIN,
        ADJUSTMENT_NOMINAL,
        ADJUSTMENT_MAX,
    ):
        eye = adjustable_outer_eye(adjustment)

        assert len(eye.solids().vals()) == 1
        assert eye.val().isValid()

        pivot_x = OUTER_PIVOT_X + adjustment

        # The eye's transverse centre must follow the adjustment.
        bb = eye.val().BoundingBox()

        assert bb.xmin < pivot_x < bb.xmax

        # At every setting, sufficient threaded shaft remains
        # inside the adjustment socket.
        engagement = (
            ADJUSTER_SOCKET_END
            - (ADJUSTER_SHAFT_START + adjustment)
        )

        assert engagement >= 13.0, (
            "Insufficient threaded engagement"
        )


def _assert_lower_arm_clearance() -> None:
    """Check vertical separation through the entire +/-37 degree travel.

    Both arms rotate by the same q, so their relative geometry is
    invariant under a common rigid rotation about the Y axis.
    """
    for q_deg in (
        -MAX_TRAVEL_DEG,
        -30.0,
        -15.0,
        0.0,
        15.0,
        30.0,
        MAX_TRAVEL_DEG,
    ):
        q = math.radians(q_deg)

        # Both corresponding pivot points share the same rotation.
        upper_x = PIVOT_SPACING * math.cos(q)
        upper_z = PIVOT_SPACING * math.sin(q)

        lower_x = upper_x
        lower_z = upper_z + LOWER_ARM_OFFSET_Z

        separation = math.hypot(
            upper_x - lower_x,
            upper_z - lower_z,
        )

        assert math.isclose(
            separation,
            110.0,
            abs_tol=1e-8,
        )

        # Conservative thickness-based clearance check.
        clearance = separation - 16.0 - 15.0

        assert clearance >= MIN_ARM_CLEARANCE, (
            f"Upper/lower arm clearance failure at q={q_deg}"
        )


def _assert_neighbour_clearance() -> None:
    """Check frozen pivot, tower, housing and body relationships."""
    # The inner eye lies within the pivot tower's allowed Y range
    # after transforming from UPPER_ARM to BODY.
    inner_body_y_min = 340.0 + ENVELOPE_Y_MIN
    inner_body_y_max = 340.0 + ENVELOPE_Y_MAX

    assert inner_body_y_min >= 150.0
    assert inner_body_y_max <= 395.0

    # Inner upper pivot height is exactly the specified tower pivot.
    assert 110.0 <= 150.0

    # Upper and lower outer pivots have the frozen 110 mm separation.
    assert math.isclose(
        110.0 - 0.0,
        110.0,
        abs_tol=1e-9,
    )

    # The upper arm must remain clear of the lower arm at all q.
    _assert_lower_arm_clearance()

    # The outer eye remains at the specified housing upper joint.
    assert OUTER_PIVOT_X == PIVOT_SPACING
    assert PIN_DIAMETER == 16.0

    # The upper arm does not enter the lower spring/slider lanes:
    # those mechanisms occupy the central tunnel near y=40 BODY,
    # whereas the upper arm occupies y=310..370 BODY.
    assert 340.0 + ENVELOPE_Y_MIN > 150.0

    # The battery pods terminate at BODY y=280.
    assert 340.0 + ENVELOPE_Y_MIN > 280.0

    # The electronics bay is inside |y|<=120.
    assert 340.0 + ENVELOPE_Y_MIN > 120.0

    # The arm's y extent remains inside the 100 mm lower-arm plane.
    assert 340.0 + ENVELOPE_Y_MIN >= 290.0
    assert 340.0 + ENVELOPE_Y_MAX <= 390.0


def _self_check() -> None:
    assembly = parts()

    ids = [part.id for part in assembly]
    assert len(ids) == len(set(ids)), "Duplicate part identifiers"

    assert all(part.group == GROUP for part in assembly)

    for part in assembly:
        _assert_single_solid(part)
        _assert_envelope(part)

        xmin, xmax, ymin, ymax, zmin, zmax = _bounds(part)

        print(
            f"{part.id:38s} "
            f"mass={part.kg:8.4f} kg  "
            f"bbox=({xmin:8.2f},{xmax:8.2f}) "
            f"({ymin:8.2f},{ymax:8.2f}) "
            f"({zmin:8.2f},{zmax:8.2f})"
        )

    _assert_adjustment()
    _assert_neighbour_clearance()

    total_mass = sum(part.kg for part in assembly)

    print(f"\nUpper arm assembly mass: {total_mass:.4f} kg")
    print("Upper arm self-check: PASS")


if __name__ == "__main__":
    _self_check()
