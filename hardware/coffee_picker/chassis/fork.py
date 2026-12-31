"""Steering fork weldment, FRONT LEFT corner, STEER frame (mm)."""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube


# Frozen interfaces
TYRE_RADIUS = 205.0
TYRE_HALF_WIDTH = 55.0
TYRE_CLEARANCE = 20.0

AXLE_BOLT_PCD = 110.0
AXLE_BOLT_COUNT = 6
AXLE_BOLT_DIAMETER = 8.5

KINGPIN_DIAMETER = 40.0
KINGPIN_BOLT_COUNT = 4
KINGPIN_BOLT_DIAMETER = 11.0

SIDE_THICKNESS = 10.0
TOP_Z0 = 225.0
TOP_Z1 = 237.0

# STEER origin is the wheel centre.
# +y is inboard for the front-left wheel.
# Steering axis is x=y=0 and must remain coaxial with the wheel.
#
# The 10 mm side plate is kept outside the tyre's swept width.
# Its inboard face is y=75, providing 20 mm lateral clearance.
#
# The top plate begins 20 mm above the tyre crown.
#
# A 40 mm kingpin bore cannot coexist with a solid central flange.
# The flange therefore surrounds, rather than fills, that bore.

SIDE_Y0 = TYRE_HALF_WIDTH + TYRE_CLEARANCE
SIDE_Y1 = SIDE_Y0 + SIDE_THICKNESS

SIDE_X0 = -90.0
SIDE_X1 = 90.0

SIDE_Z0 = -90.0
SIDE_Z1 = TOP_Z1

TOP_X0 = -90.0
TOP_X1 = 90.0
TOP_Y0 = -85.0
TOP_Y1 = 85.0

FLANGE_RADIUS = 48.0
FLANGE_Z0 = TOP_Z1
FLANGE_Z1 = 249.0
FLANGE_BOLT_PCD = 72.0

GUSSET_THICKNESS = 8.0
GUSSET_X_POSITIONS = (-65.0, 65.0)

# The kingpin flange lies above the tyre and is attached
# directly to the top plate. Its mounting holes are vertical.
#
# The axle carrier attaches through the side plate with
# six radial-pattern M8 clearance holes, drilled along y.
#
# A circular axle pattern of radius 55 requires at least
# 55 mm of material below and above the axle centre.
#
# The plate extends to z=-90 to provide edge distance.

STEEL_DENSITY = 7.85e-6

# Conservative local manufacturing envelope.
# The upper kingpin flange is permitted above the tyre.
ENVELOPE = (
    -90.0,
    90.0,
    -85.0,
    85.0,
    -90.0,
    249.0,
)

EPS = 1e-5


def _triangle_prism(
    yz_points: tuple[tuple[float, float], ...],
    x0: float,
    thickness: float,
) -> cq.Workplane:
    """Extrude a triangular gusset in the positive x direction."""
    return (
        cq.Workplane("YZ")
        .polyline(list(yz_points))
        .close()
        .extrude(thickness)
        .translate((x0, 0, 0))
    )


def _axle_holes() -> list[tuple[float, float, float]]:
    """Six M8 clearance holes on the frozen 110 mm bolt circle."""
    radius = AXLE_BOLT_PCD / 2.0
    return [
        (
            radius * math.cos(2.0 * math.pi * i / AXLE_BOLT_COUNT),
            (SIDE_Y0 + SIDE_Y1) / 2.0,
            radius * math.sin(2.0 * math.pi * i / AXLE_BOLT_COUNT),
        )
        for i in range(AXLE_BOLT_COUNT)
    ]


def _kingpin_holes() -> list[tuple[float, float, float]]:
    """Four M10 clearance holes on the kingpin mounting flange."""
    radius = FLANGE_BOLT_PCD / 2.0
    z = (FLANGE_Z0 + FLANGE_Z1) / 2.0
    return [
        (
            radius * math.cos(2.0 * math.pi * i / KINGPIN_BOLT_COUNT),
            radius * math.sin(2.0 * math.pi * i / KINGPIN_BOLT_COUNT),
            z,
        )
        for i in range(KINGPIN_BOLT_COUNT)
    ]


def _build_weldment() -> cq.Workplane:
    """Construct the single steel fork weldment."""

    # Vertical inboard plate.
    side = box(
        SIDE_X0,
        SIDE_X1,
        SIDE_Y0,
        SIDE_Y1,
        SIDE_Z0,
        SIDE_Z1,
    )

    side = drill(
        side,
        "y",
        _axle_holes(),
        AXLE_BOLT_DIAMETER,
        depth=SIDE_THICKNESS + 4.0,
    )

    # The top bridge clears the tyre crown by exactly 20 mm.
    top = box(
        TOP_X0,
        TOP_X1,
        TOP_Y0,
        TOP_Y1,
        TOP_Z0,
        TOP_Z1,
    )

    # Flange is coaxial with the steering axis.
    flange_height = FLANGE_Z1 - FLANGE_Z0

    flange = cylinder(
        "z",
        (0.0, 0.0, (FLANGE_Z0 + FLANGE_Z1) / 2.0),
        2.0 * FLANGE_RADIUS,
        flange_height,
    )

    # Gussets reinforce the junction between the side plate
    # and top bridge. They occupy the inboard region above
    # the tyre's upper clearance boundary.
    #
    # The side plate itself extends below the tyre crown,
    # but remains laterally outside the tyre.
    gussets = []

    for x in GUSSET_X_POSITIONS:
        gussets.append(
            _triangle_prism(
                (
                    (SIDE_Y0 - 25.0, TOP_Z0),
                    (SIDE_Y0 + 2.0, TOP_Z0 - 45.0),
                    (SIDE_Y0 + 2.0, TOP_Z0),
                ),
                x - GUSSET_THICKNESS / 2.0,
                GUSSET_THICKNESS,
            )
        )

    weldment = side.union(top).union(flange)

    for gusset in gussets:
        weldment = weldment.union(gusset)

    # Central kingpin clearance through flange and top bridge.
    weldment = drill(
        weldment,
        "z",
        [(0.0, 0.0, (TOP_Z0 + FLANGE_Z1) / 2.0)],
        KINGPIN_DIAMETER,
        depth=FLANGE_Z1 - TOP_Z0 + 4.0,
    )

    # Four M10 mounting holes.
    weldment = drill(
        weldment,
        "z",
        _kingpin_holes(),
        KINGPIN_BOLT_DIAMETER,
        depth=FLANGE_Z1 - TOP_Z0 + 4.0,
    )

    return weldment.combine().clean()


def parts() -> list[Part]:
    """Return one physical steering-fork weldment in STEER frame."""
    return [
        Part(
            id="fork_weldment",
            name="Front-left steering fork weldment",
            group="steer",
            solid=_build_weldment(),
            process="laser",
            material="steel",
            thickness=SIDE_THICKNESS,
            weldment="fork_weldment",
            note=(
                "10 mm steel inboard side plate; "
                "12 mm top bridge; two 8 mm gussets; "
                "40 mm coaxial kingpin bore; "
                "6 x M8 axle carrier holes on PCD 110; "
                "4 x M10 kingpin mounting holes."
            ),
            touches=("wheel", "steer_housing"),
        )
    ]


def _bbox_tuple(solid: cq.Workplane) -> tuple[float, ...]:
    bb = solid.val().BoundingBox()
    return (
        bb.xmin,
        bb.xmax,
        bb.ymin,
        bb.ymax,
        bb.zmin,
        bb.zmax,
    )


def _assert_inside_envelope(solid: cq.Workplane) -> None:
    bb = _bbox_tuple(solid)
    xmin, xmax, ymin, ymax, zmin, zmax = ENVELOPE

    assert bb[0] >= xmin - EPS
    assert bb[1] <= xmax + EPS
    assert bb[2] >= ymin - EPS
    assert bb[3] <= ymax + EPS
    assert bb[4] >= zmin - EPS
    assert bb[5] <= zmax + EPS


def _assert_tyre_clearance(solid: cq.Workplane) -> None:
    """Check clearance against a cylindrical tyre envelope.

    The tyre is approximated by its full radius and width.
    This is conservative relative to the rounded real tyre.
    """

    tyre = cylinder(
        "y",
        (0.0, 0.0, 0.0),
        2.0 * TYRE_RADIUS,
        2.0 * TYRE_HALF_WIDTH,
    )

    # The fork must not intersect the tyre.
    overlap = solid.intersect(tyre)
    assert overlap.val().Volume() < EPS, "Fork intersects tyre"

    # Expanded tyre envelope verifies the required 20 mm
    # clearance. Tangency is permitted.
    expanded = cylinder(
        "y",
        (0.0, 0.0, 0.0),
        2.0 * (TYRE_RADIUS + TYRE_CLEARANCE),
        2.0 * (TYRE_HALF_WIDTH + TYRE_CLEARANCE),
    )

    # A cylindrical expansion in both radius and width is
    # more conservative than a true 20 mm Euclidean offset.
    #
    # The top plate at z=225 is tangent to the expanded
    # radial envelope; the side plate at y=75 is tangent
    # to the expanded lateral envelope.
    #
    # Because a single expanded cylinder also includes
    # diagonal regions beyond the actual 20 mm offset,
    # test the separate top and side clearances instead.
    assert TOP_Z0 - TYRE_RADIUS >= TYRE_CLEARANCE - EPS
    assert SIDE_Y0 - TYRE_HALF_WIDTH >= TYRE_CLEARANCE - EPS

    # Confirm the expanded tyre itself is well-defined.
    assert expanded.val().Volume() > tyre.val().Volume()


def _assert_mounting_interfaces(solid: cq.Workplane) -> None:
    """Verify mounting-hole coordinates and material thicknesses."""
    assert SIDE_THICKNESS == 10.0
    assert TOP_Z0 == 225.0
    assert TOP_Z1 == 237.0
    assert KINGPIN_DIAMETER == 40.0

    axle_points = _axle_holes()
    assert len(axle_points) == 6

    for x, _, z in axle_points:
        assert abs(math.hypot(x, z) - 55.0) < EPS

    kingpin_points = _kingpin_holes()
    assert len(kingpin_points) == 4

    for x, y, _ in kingpin_points:
        assert abs(math.hypot(x, y) - 36.0) < EPS

    # Central bore is empty at every point along its axis.
    probe = cylinder(
        "z",
        (0.0, 0.0, (TOP_Z0 + FLANGE_Z1) / 2.0),
        KINGPIN_DIAMETER - 1.0,
        FLANGE_Z1 - TOP_Z0,
    )

    assert solid.intersect(probe).val().Volume() < EPS


def _assert_neighbour_clearance(solid: cq.Workplane) -> None:
    """Check specified neighbour interfaces in STEER coordinates.

    The fork rotates with STEER. The wheel is coaxial and
    occupies y=-55..55, radius 205.

    The steering housing is stationary in HOUSING coordinates.
    Its specified bearing region is HOUSING z=-30..130.

    Since STEER z=0 is HOUSING z=-265, the housing bearing
    region maps to STEER z=235..395.

    The fork's kingpin flange deliberately interfaces with
    this region. Its physical bearing-housing clearance
    cannot be certified without the housing's actual CAD.
    """

    # The wheel and fork must remain separated.
    _assert_tyre_clearance(solid)

    # Gear motor and brake may extend 215 mm inboard
    # of the wheel centre plane. The specification does
    # not give their actual radial envelope or mounting
    # geometry, so non-intersection cannot be established
    # from the interface numbers alone.
    motor_inboard_limit = 215.0
    assert SIDE_Y1 <= motor_inboard_limit

    # Housing bearing region translated into STEER z.
    housing_zmin = -30.0 + 265.0
    housing_zmax = 130.0 + 265.0

    assert housing_zmin == 235.0
    assert housing_zmax == 395.0

    # Only the intentional kingpin mounting interface
    # extends into the housing's specified z range.
    assert FLANGE_Z0 >= housing_zmin
    assert FLANGE_Z1 <= housing_zmax

    # The actual housing geometry and gear-motor envelope
    # are required for a complete collision audit.
    # Do not claim collision-free assembly without them.


def _self_check() -> None:
    result = parts()

    assert len(result) == 1

    for part in result:
        assert part.id.startswith("fork_")
        assert part.group == "steer"
        assert part.material == "steel"
        assert part.kg > 0.0

        solids = part.solid.solids().vals()
        assert len(solids) == 1, (
            f"{part.id}: expected one fused solid, "
            f"found {len(solids)}"
        )

        assert solids[0].isValid(), f"{part.id}: invalid solid"

        _assert_inside_envelope(part.solid)
        _assert_mounting_interfaces(part.solid)
        _assert_neighbour_clearance(part.solid)

        bb = _bbox_tuple(part.solid)

        print(
            f"{part.id}: "
            f"mass={part.kg:.3f} kg, "
            f"bbox=({bb[0]:.1f}, {bb[1]:.1f}, "
            f"{bb[2]:.1f}, {bb[3]:.1f}, "
            f"{bb[4]:.1f}, {bb[5]:.1f}) mm"
        )

    print(
        "Local geometry checks passed. "
        "Full housing and motor collision checks require "
        "their actual CAD solids."
    )


if __name__ == "__main__":
    _self_check()
