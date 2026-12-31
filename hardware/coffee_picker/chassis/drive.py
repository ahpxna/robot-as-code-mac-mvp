"""Wheel-axis drive assembly, FRONT LEFT corner, STEER frame (millimetres).

STEER origin is the wheel centre. +y points outboard; the body is -y.
The assembly steers with the fork but does not spin with the wheel.

The motor and gearbox are purchased envelopes. The axle carrier is a
machined aluminium plate with a bearing seat and a six-bolt fork interface.
"""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube


# ---------------------------------------------------------------------------
# Frozen interfaces
# ---------------------------------------------------------------------------

WHEEL_RADIUS = 205.0
WHEEL_WIDTH = 110.0
WHEEL_HALF_WIDTH = WHEEL_WIDTH / 2.0
RIM_DIAMETER = 203.2

OUTPUT_SHAFT_DIAMETER = 25.0
OUTPUT_SHAFT_KEY_WIDTH = 8.0

FORK_BOLT_COUNT = 6
FORK_BOLT_CIRCLE = 110.0
FORK_BOLT_DIAMETER = 8.0
FORK_BOLT_CLEARANCE = 8.5

CARRIER_THICKNESS = 12.0
CARRIER_DIAMETER = 150.0
CARRIER_BORE_DIAMETER = 52.0

MOTOR_VOLTAGE = 48.0
MOTOR_POWER_W = 500.0
MOTOR_DIAMETER = 90.0
MOTOR_CONTINUOUS_TORQUE_NM = 80.0
MOTOR_PEAK_TORQUE_NM = 160.0
MOTOR_TOP_SPEED_RPM = 39.0

MAX_INBOARD_REACH = 215.0

# Axial layout, measured from the wheel centre plane.
#
# The wheel occupies y = -55 .. +55.
# The fork and axle carrier attach on the inboard side.
# The gearbox output and shaft extend toward the wheel hub.
#
# The motor assembly must not extend past y = -215.

CARRIER_Y0 = -78.0
CARRIER_Y1 = CARRIER_Y0 + CARRIER_THICKNESS

BEARING_SEAT_Y0 = -90.0
BEARING_SEAT_Y1 = CARRIER_Y0

GEARBOX_Y0 = -140.0
GEARBOX_Y1 = -90.0
GEARBOX_DIAMETER = 90.0

MOTOR_Y0 = -195.0
MOTOR_Y1 = GEARBOX_Y0
MOTOR_BODY_DIAMETER = 90.0

BRAKE_Y0 = -215.0
BRAKE_Y1 = MOTOR_Y0
BRAKE_DIAMETER = 88.0

SHAFT_Y0 = GEARBOX_Y1
SHAFT_Y1 = 35.0

SEAL_Y0 = -66.0
SEAL_Y1 = -60.0
SEAL_OUTER_DIAMETER = 54.0
SEAL_INNER_DIAMETER = 25.5

BEARING_OUTER_DIAMETER = 52.0
BEARING_INNER_DIAMETER = 25.0
BEARING_WIDTH = 15.0
BEARING_Y0 = -87.0
BEARING_Y1 = BEARING_Y0 + BEARING_WIDTH

# Simplified purchased-item catalogue masses.
# These are preliminary design assumptions, not supplier-verified data.

GEARBOX_MASS_KG = 3.2
MOTOR_MASS_KG = 3.8
BRAKE_MASS_KG = 0.9
BEARING_MASS_KG = 0.18
SEAL_MASS_KG = 0.045

# Conservative manufacturing clearances.

AXIAL_TOLERANCE = 1e-5
RADIAL_TOLERANCE = 1e-5


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def annulus_y(
    outer_diameter: float,
    inner_diameter: float,
    y0: float,
    y1: float,
) -> cq.Workplane:
    """One annular solid coaxial with the wheel's y axis."""
    if not 0.0 < inner_diameter < outer_diameter:
        raise ValueError("Invalid annulus diameters")
    if y1 <= y0:
        raise ValueError("Invalid annulus length")

    outer = cylinder(
        "y",
        (0.0, (y0 + y1) / 2.0, 0.0),
        outer_diameter,
        y1 - y0,
    )
    inner = cylinder(
        "y",
        (0.0, (y0 + y1) / 2.0, 0.0),
        inner_diameter,
        y1 - y0 + 2.0,
    )
    return outer.cut(inner)


def bolt_circle_points(
    count: int,
    diameter: float,
    y: float,
) -> list[tuple[float, float, float]]:
    """Bolt positions in the x-z plane around the wheel axis."""
    radius = diameter / 2.0
    return [
        (
            radius * math.cos(2.0 * math.pi * i / count),
            y,
            radius * math.sin(2.0 * math.pi * i / count),
        )
        for i in range(count)
    ]


def axial_cylinder(
    diameter: float,
    y0: float,
    y1: float,
) -> cq.Workplane:
    """Solid cylinder on the wheel axis."""
    if y1 <= y0:
        raise ValueError("Invalid axial cylinder length")

    return cylinder(
        "y",
        (0.0, (y0 + y1) / 2.0, 0.0),
        diameter,
        y1 - y0,
    )


def carrier_plate() -> cq.Workplane:
    """Machined 12 mm aluminium plate with central bearing clearance."""
    plate = annulus_y(
        CARRIER_DIAMETER,
        CARRIER_BORE_DIAMETER,
        CARRIER_Y0,
        CARRIER_Y1,
    )

    holes = bolt_circle_points(
        FORK_BOLT_COUNT,
        FORK_BOLT_CIRCLE,
        (CARRIER_Y0 + CARRIER_Y1) / 2.0,
    )

    return drill(
        plate,
        "y",
        holes,
        FORK_BOLT_CLEARANCE,
        CARRIER_THICKNESS + 2.0,
    )


def bearing_seat() -> cq.Workplane:
    """Integral-style carrier boss, represented as a separate machined piece.

    The seat has a 52 mm bearing pocket and a 68 mm outer diameter.
    Its outer face meets the carrier plate at y = -78.
    """
    return annulus_y(
        68.0,
        BEARING_OUTER_DIAMETER,
        BEARING_SEAT_Y0,
        BEARING_SEAT_Y1,
    )


def output_shaft() -> cq.Workplane:
    """25 mm keyed output shaft, extending into the wheel hub."""
    shaft = axial_cylinder(
        OUTPUT_SHAFT_DIAMETER,
        SHAFT_Y0,
        SHAFT_Y1,
    )

    # An 8 mm parallel keyway, approximately 4 mm deep, on the +z side.
    # The keyway occupies the outboard hub engagement region.
    keyway_start = -10.0
    keyway_end = SHAFT_Y1 + 1.0
    keyway_floor_z = OUTPUT_SHAFT_DIAMETER / 2.0 - 4.0

    keyway = box(
        -OUTPUT_SHAFT_KEY_WIDTH / 2.0,
        OUTPUT_SHAFT_KEY_WIDTH / 2.0,
        keyway_start,
        keyway_end,
        keyway_floor_z,
        OUTPUT_SHAFT_DIAMETER / 2.0 + 1.0,
    )

    return shaft.cut(keyway)


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------

def parts() -> list[Part]:
    """Return the complete drive assembly in STEER coordinates."""

    result: list[Part] = []

    result.append(
        Part(
            id="drive_carrier",
            name="12 mm aluminium axle carrier plate",
            group="steer",
            solid=carrier_plate(),
            process="machined",
            material="aluminium",
            thickness=CARRIER_THICKNESS,
            note=(
                "150 mm OD; 52 mm bearing clearance; "
                "six M8 clearance holes on 110 mm PCD; "
                "bolts to the steering fork side plate."
            ),
            touches=("fork", "drive_bearing_seat"),
        )
    )

    result.append(
        Part(
            id="drive_bearing_seat",
            name="Axle bearing seat boss",
            group="steer",
            solid=bearing_seat(),
            process="machined",
            material="aluminium",
            length=BEARING_SEAT_Y1 - BEARING_SEAT_Y0,
            note=(
                "68 mm OD, 52 mm bore; coaxial with the wheel axis. "
                "Separate CAD piece representing a carrier-mounted boss."
            ),
            touches=("drive_carrier", "drive_bearing"),
        )
    )

    result.append(
        Part(
            id="drive_bearing",
            name="52 x 25 x 15 axle bearing envelope",
            group="steer",
            solid=annulus_y(
                BEARING_OUTER_DIAMETER,
                BEARING_INNER_DIAMETER,
                BEARING_Y0,
                BEARING_Y1,
            ),
            process="bought",
            material="steel",
            mass=BEARING_MASS_KG,
            note=(
                "Simplified purchased bearing envelope; "
                "final bearing selection must verify radial, axial "
                "and moment loads."
            ),
            touches=("drive_bearing_seat", "drive_output_shaft"),
        )
    )

    result.append(
        Part(
            id="drive_gearbox",
            name="Planetary reduction gearbox envelope",
            group="steer",
            solid=axial_cylinder(
                GEARBOX_DIAMETER,
                GEARBOX_Y0,
                GEARBOX_Y1,
            ),
            process="bought",
            material="steel",
            mass=GEARBOX_MASS_KG,
            note=(
                "48 V drive system; planetary reduction gearbox. "
                "80 Nm continuous and 160 Nm peak specified at wheel. "
                "Simplified 90 mm diameter envelope; catalogue "
                "dimensions and mass require supplier confirmation."
            ),
            touches=("drive_motor", "drive_output_shaft"),
        )
    )

    result.append(
        Part(
            id="drive_motor",
            name="48 V 500 W BLDC motor envelope",
            group="steer",
            solid=axial_cylinder(
                MOTOR_BODY_DIAMETER,
                MOTOR_Y0,
                MOTOR_Y1,
            ),
            process="bought",
            material="steel",
            mass=MOTOR_MASS_KG,
            note=(
                "500 W BLDC motor; 39 rpm nominal maximum wheel speed "
                "after reduction. Preliminary purchased envelope."
            ),
            touches=("drive_gearbox", "drive_brake"),
        )
    )

    result.append(
        Part(
            id="drive_brake",
            name="Fail-safe spring-applied brake envelope",
            group="steer",
            solid=axial_cylinder(
                BRAKE_DIAMETER,
                BRAKE_Y0,
                BRAKE_Y1,
            ),
            process="bought",
            material="steel",
            mass=BRAKE_MASS_KG,
            note=(
                "Normally engaged, electrically released brake. "
                "Brake holding torque and gearbox backdrivability "
                "must be verified for the 30 degree slope requirement. "
                "Inboard end is exactly 215 mm from wheel centre plane."
            ),
            touches=("drive_motor",),
        )
    )

    result.append(
        Part(
            id="drive_output_shaft",
            name="25 mm keyed gearbox output shaft",
            group="steer",
            solid=output_shaft(),
            process="machined",
            material="steel",
            length=SHAFT_Y1 - SHAFT_Y0,
            note=(
                "25 mm diameter shaft with 8 mm parallel keyway. "
                "Extends into the wheel hub; shaft and gearbox output "
                "are modelled separately for assembly inspection."
            ),
            touches=(
                "drive_gearbox",
                "drive_bearing",
                "drive_dust_seal",
                "wheel",
            ),
        )
    )

    result.append(
        Part(
            id="drive_dust_seal",
            name="Wheel-side dust seal ring",
            group="steer",
            solid=annulus_y(
                SEAL_OUTER_DIAMETER,
                SEAL_INNER_DIAMETER,
                SEAL_Y0,
                SEAL_Y1,
            ),
            process="bought",
            material="tpu",
            mass=SEAL_MASS_KG,
            note=(
                "54 mm OD, 25.5 mm ID, 6 mm axial width. "
                "Simplified rotary dust-seal envelope."
            ),
            touches=("drive_output_shaft", "drive_carrier"),
        )
    )

    return result


# ---------------------------------------------------------------------------
# Geometry and frozen-interface verification
# ---------------------------------------------------------------------------

def bounds(
    solid: cq.Workplane,
) -> tuple[float, float, float, float, float, float]:
    """Return (xmin, xmax, ymin, ymax, zmin, zmax)."""
    bb = solid.val().BoundingBox()
    return (
        bb.xmin,
        bb.xmax,
        bb.ymin,
        bb.ymax,
        bb.zmin,
        bb.zmax,
    )


def assert_inside_drive_envelope(items: list[Part]) -> None:
    """Check radial and inboard limits of the drive assembly."""
    for part in items:
        xmin, xmax, ymin, ymax, zmin, zmax = bounds(part.solid)

        assert ymin >= -MAX_INBOARD_REACH - AXIAL_TOLERANCE, (
            f"{part.id}: exceeds 215 mm inboard drive envelope"
        )

        assert ymax <= WHEEL_HALF_WIDTH + AXIAL_TOLERANCE, (
            f"{part.id}: exceeds outboard wheel envelope"
        )

        assert max(abs(xmin), abs(xmax), abs(zmin), abs(zmax)) <= (
            WHEEL_RADIUS - RADIAL_TOLERANCE
        ), f"{part.id}: exceeds tyre radial envelope"


def assert_neighbour_clearance(items: list[Part]) -> None:
    """Check the specified tyre, rim, fork and steering interfaces.

    The tyre carcass occupies the wheel-width band outside the rim.
    Components within the wheel-width band must remain inside the
    nominal 8-inch rim diameter.

    The carrier uses the fork's six-hole, 110 mm PCD interface.
    The shaft must stay on the wheel axis and engage the hub.

    The frozen specification does not define the fork plate's exact
    axial position or the rim's internal barrel profile. Those
    interfaces therefore require an assembly-level collision check.
    """
    by_id = {part.id: part for part in items}

    assert len(by_id) == len(items), "Duplicate drive part IDs"

    assert FORK_BOLT_COUNT == 6
    assert FORK_BOLT_CIRCLE == 110.0
    assert FORK_BOLT_DIAMETER == 8.0
    assert CARRIER_THICKNESS == 12.0

    assert OUTPUT_SHAFT_DIAMETER == 25.0
    assert OUTPUT_SHAFT_KEY_WIDTH == 8.0

    assert GEARBOX_DIAMETER <= 90.0
    assert MOTOR_BODY_DIAMETER <= 90.0
    assert BRAKE_DIAMETER <= 90.0

    # All rotating-wheel-band components must fit inside the nominal
    # rim diameter. The actual rim inner bore remains supplier-specific.
    for part in items:
        xmin, xmax, ymin, ymax, zmin, zmax = bounds(part.solid)

        overlaps_wheel_band = (
            ymin < WHEEL_HALF_WIDTH
            and ymax > -WHEEL_HALF_WIDTH
        )

        if overlaps_wheel_band:
            radial_extent = max(
                abs(xmin), abs(xmax), abs(zmin), abs(zmax)
            )
            assert radial_extent < RIM_DIAMETER / 2.0, (
                f"{part.id}: intrudes into the tyre region "
                "outside the nominal 8-inch rim"
            )

    # Fork plate interface: six mounting holes remain inside the
    # carrier and outside the central bearing clearance.
    bolt_radius = FORK_BOLT_CIRCLE / 2.0
    hole_radius = FORK_BOLT_CLEARANCE / 2.0

    assert bolt_radius + hole_radius < CARRIER_DIAMETER / 2.0
    assert bolt_radius - hole_radius > CARRIER_BORE_DIAMETER / 2.0

    # The fork's 110 mm PCD interface is concentric with the wheel axis.
    points = bolt_circle_points(
        FORK_BOLT_COUNT,
        FORK_BOLT_CIRCLE,
        (CARRIER_Y0 + CARRIER_Y1) / 2.0,
    )

    assert len(points) == FORK_BOLT_COUNT

    for x, _, z in points:
        assert math.isclose(
            math.hypot(x, z),
            bolt_radius,
            abs_tol=1e-9,
        )

    # Motor and brake are behind the gearbox, not in the wheel.
    assert BRAKE_Y1 == MOTOR_Y0
    assert MOTOR_Y1 == GEARBOX_Y0
    assert GEARBOX_Y1 <= -WHEEL_HALF_WIDTH

    # Bearing seat is immediately behind the carrier.
    assert BEARING_SEAT_Y1 == CARRIER_Y0

    # The shaft passes through the bearing and reaches the hub.
    assert SHAFT_Y0 <= BEARING_Y0
    assert SHAFT_Y1 > 0.0
    assert SHAFT_Y1 <= WHEEL_HALF_WIDTH

    # Dust seal lies in the wheel-side portion of the assembly.
    assert SEAL_Y0 >= CARRIER_Y1
    assert SEAL_Y1 <= -WHEEL_HALF_WIDTH

    # Bearing envelope must overlap its supporting seat axially.
    assert BEARING_Y0 < BEARING_SEAT_Y1
    assert BEARING_Y1 > BEARING_SEAT_Y0

    # The carrier and seat must remain outside the nominal tyre band.
    for part_id in ("drive_carrier", "drive_bearing_seat"):
        _, _, ymin, ymax, _, _ = bounds(by_id[part_id].solid)
        assert ymax <= -WHEEL_HALF_WIDTH
        assert ymin < ymax

    # Drive assembly remains below the steering housing and kingpin.
    # In STEER coordinates, the housing lower pivot is at z = +265,
    # while the kingpin axis is at the wheel centre x/z = (0, 0).
    housing_lower_pivot_z = 265.0
    housing_lowest_z = housing_lower_pivot_z - 30.0

    for part in items:
        _, _, _, _, _, zmax = bounds(part.solid)
        assert zmax < housing_lowest_z, (
            f"{part.id}: intrudes into steering housing region"
        )

    # The motor is coaxial with the steering-axis projection and
    # cannot be certified clear of the complete rotating fork using
    # only the frozen interfaces. No unprovided fork geometry is
    # assumed here.


def assert_valid_solids(items: list[Part]) -> None:
    """Require one valid solid per physical part."""
    for part in items:
        solids = part.solid.solids().vals()

        assert len(solids) == 1, (
            f"{part.id}: expected one solid, got {len(solids)}"
        )

        solid = solids[0]

        assert solid.isValid(), f"{part.id}: invalid solid"
        assert solid.Volume() > 0.0, f"{part.id}: zero volume"
        assert part.kg > 0.0, f"{part.id}: invalid mass"

        assert part.id.startswith("drive_"), (
            f"{part.id}: invalid module prefix"
        )
        assert part.group == "steer", (
            f"{part.id}: must be in STEER group"
        )


def self_check() -> None:
    """Validate geometry, interfaces and the available neighbour limits."""
    items = parts()

    assert len(items) == 8, "Unexpected drive assembly part count"

    assert_valid_solids(items)
    assert_inside_drive_envelope(items)
    assert_neighbour_clearance(items)

    total_mass = 0.0

    for part in items:
        xmin, xmax, ymin, ymax, zmin, zmax = bounds(part.solid)
        total_mass += part.kg

        print(
            f"{part.id:24s} "
            f"mass={part.kg:7.3f} kg  "
            f"bbox=({xmin:8.2f}, {ymin:8.2f}, {zmin:8.2f})"
            f" .. ({xmax:8.2f}, {ymax:8.2f}, {zmax:8.2f})"
        )

    print(f"\nDrive assembly mass: {total_mass:.3f} kg")
    print(f"Maximum inboard reach: {MAX_INBOARD_REACH:.1f} mm")
    print("Drive envelope and defined interface checks: PASS")
    print(
        "Assembly-level fork/rim collision verification: "
        "requires actual mating CAD geometry."
    )


if __name__ == "__main__":
    self_check()
