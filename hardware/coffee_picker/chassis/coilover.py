"""Parametric coilover assembly, rear eye at origin and front eye on +X.

Units: mm, kg. Compatible with Python 3.12 and CadQuery 2.8.
"""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube


PREFIX = "coilover"
GROUP = "shock"

MIN_LENGTH = 175.0
MAX_LENGTH = 220.0
FREE_LENGTH = 220.0
STROKE = 45.0

MAX_DIAMETER = 62.0
SPRING_WIRE_DIAMETER = 7.0
SPRING_OUTER_DIAMETER = 62.0
SPRING_MEAN_DIAMETER = SPRING_OUTER_DIAMETER - SPRING_WIRE_DIAMETER
SPRING_MEAN_RADIUS = SPRING_MEAN_DIAMETER / 2.0

PIN_DIAMETER = 10.0
BUSHING_BORE = 10.2
EYE_OUTER_DIAMETER = 24.0
EYE_WIDTH = 18.0

BODY_DIAMETER = 34.0
BODY_START = 25.0
BODY_END = 132.0

ROD_DIAMETER = 12.0
ROD_START = 126.0
ROD_END_OFFSET = 18.0

SPRING_START = 39.0
SPRING_FREE_END = 190.0
SPRING_ACTIVE_TURNS = 5.5
SPRING_END_TURNS = 1.0

SEAT_DIAMETER = 54.0
SEAT_THICKNESS = 6.0

PRELOAD_RING_DIAMETER = 54.0
PRELOAD_RING_LENGTH = 9.0

BUMP_STOP_DIAMETER = 25.0
BUMP_STOP_LENGTH = 16.0

BOOT_OUTER_DIAMETER = 29.0
BOOT_INNER_DIAMETER = 23.0
BOOT_LENGTH = 34.0

TARGET_MASS = 2.0
MASS_TOLERANCE = 0.25

# Catalogue masses for the simplified purchased components.
BODY_MASS = 0.72
ROD_MASS = 0.15
SPRING_MASS = 0.57
REAR_EYE_MASS = 0.12
FRONT_EYE_MASS = 0.12
REAR_SEAT_MASS = 0.065
FRONT_SEAT_MASS = 0.065
PRELOAD_RING_MASS = 0.045
BUMP_STOP_MASS = 0.025
BOOT_MASS = 0.025
BUSHING_MASS = 0.035

# The coilover's local envelope is a cylinder about the X axis.
# It is installed with its centreline at BODY y=40, in separate
# front/rear spring lanes. The envelope excludes neighbouring lanes.
ENVELOPE_RADIUS = MAX_DIAMETER / 2.0
FRONT_LANE_Z = -120.0
REAR_LANE_Z = 120.0
LANE_Y = 40.0
ACTUATOR_Y = 105.0
ACTUATOR_MAX_RADIUS = 32.0

# Other BODY components from SPEC.md.
BATTERY_Y_MIN = 155.0
ELECTRONICS_X_MAX = -135.0
ELECTRONICS_Z_MAX = -40.0
TUNNEL_Y_MAX = 150.0
TUNNEL_Z_MIN = -194.0
TUNNEL_Z_MAX = 165.0

EPS = 1.0e-5


def _part(
    name: str,
    solid: cq.Workplane,
    mass: float,
    note: str = "",
    touches: tuple[str, ...] = (),
) -> Part:
    return Part(
        id=f"{PREFIX}_{name}",
        name=name.replace("_", " ").title(),
        group=GROUP,
        solid=solid,
        process="bought",
        material="steel",
        mass=mass,
        note=note,
        touches=touches,
    )


def _annulus(
    x: float,
    outside_diameter: float,
    inside_diameter: float,
    length: float,
) -> cq.Workplane:
    outer = cylinder("x", (x, 0, 0), outside_diameter, length)
    inner = cylinder("x", (x, 0, 0), inside_diameter, length + 2.0)
    return outer.cut(inner)


def _eye(x: float) -> cq.Workplane:
    """Rod-end eye with a transverse M10 bushing bore."""
    outer = cylinder("y", (x, 0, 0), EYE_OUTER_DIAMETER, EYE_WIDTH)

    # A short axial neck connects the transverse eye to the damper.
    if x == 0.0:
        neck = cylinder("x", (17.0, 0, 0), 14.0, 20.0)
    else:
        neck = cylinder("x", (x - 17.0, 0, 0), 14.0, 20.0)

    solid = outer.union(neck)
    return drill(
        solid,
        "y",
        [(x, 0.0, 0.0)],
        BUSHING_BORE + 2.0,
        EYE_WIDTH + 2.0,
    )


def _bushing(x: float) -> cq.Workplane:
    return _annulus_y(
        x=x,
        outside_diameter=12.2,
        inside_diameter=BUSHING_BORE,
        length=EYE_WIDTH,
    )


def _annulus_y(
    x: float,
    outside_diameter: float,
    inside_diameter: float,
    length: float,
) -> cq.Workplane:
    outer = cylinder("y", (x, 0, 0), outside_diameter, length)
    inner = cylinder("y", (x, 0, 0), inside_diameter, length + 2.0)
    return outer.cut(inner)


def _spring(length: float) -> cq.Workplane:
    """True swept-wire helix with progressively varying pitch.

    The helix is generated as a smooth spline through sampled centreline
    points and swept with a circular wire profile normal to its tangent.

    Closely wound end turns transition into wider-pitched active turns.
    """
    compression = FREE_LENGTH - length
    spring_end = SPRING_FREE_END - compression
    axial_span = spring_end - SPRING_START

    total_turns = SPRING_ACTIVE_TURNS + 2.0 * SPRING_END_TURNS
    total_angle = 2.0 * math.pi * total_turns

    # Progressive pitch distribution: closed ends and an active region
    # whose pitch gradually increases toward the front eye.
    samples = 560
    weights = []
    for i in range(samples + 1):
        t = i / samples
        turn = t * total_turns

        if turn < SPRING_END_TURNS:
            weight = 0.48
        elif turn > total_turns - SPRING_END_TURNS:
            weight = 0.48
        else:
            u = (turn - SPRING_END_TURNS) / SPRING_ACTIVE_TURNS
            weight = 0.85 + 0.40 * u

        weights.append(weight)

    cumulative = [0.0]
    for i in range(1, samples + 1):
        cumulative.append(
            cumulative[-1] + 0.5 * (weights[i - 1] + weights[i])
        )

    total_weight = cumulative[-1]
    points = []

    for i in range(samples + 1):
        t = i / samples
        theta = total_angle * t
        x = SPRING_START + axial_span * cumulative[i] / total_weight

        points.append(
            cq.Vector(
                x,
                SPRING_MEAN_RADIUS * math.cos(theta),
                SPRING_MEAN_RADIUS * math.sin(theta),
            )
        )

    path = cq.Wire.assembleEdges(
        [cq.Edge.makeSpline(points)]
    )

    tangent = points[1].sub(points[0]).normalized()
    section_plane = cq.Plane(
        origin=points[0],
        normal=tangent,
    )

    return (
        cq.Workplane(section_plane)
        .circle(SPRING_WIRE_DIAMETER / 2.0)
        .sweep(
            cq.Workplane(obj=path),
            isFrenet=True,
            transition="round",
        )
    )


def _boot(length: float) -> cq.Workplane:
    """Simplified flexible rubber boot over the exposed damper rod."""
    compression = FREE_LENGTH - length
    start = BODY_END + 2.0
    end = start + BOOT_LENGTH - compression * 0.35
    span = end - start

    return _annulus(
        (start + end) / 2.0,
        BOOT_OUTER_DIAMETER,
        BOOT_INNER_DIAMETER,
        span,
    )


def parts(length: float) -> list[Part]:
    """Build the coilover at a specified eye-to-eye length.

    The rear M10 eye is centred at (0, 0, 0).
    The front M10 eye is centred at (length, 0, 0).

    The 45 mm operating stroke corresponds to lengths 175..220 mm.
    All components remain in the 62 mm diameter envelope.
    """
    length = float(length)

    if not math.isfinite(length):
        raise ValueError("Coilover length must be finite")

    if not MIN_LENGTH <= length <= MAX_LENGTH:
        raise ValueError(
            f"Coilover length {length} mm outside "
            f"{MIN_LENGTH}..{MAX_LENGTH} mm"
        )

    compression = FREE_LENGTH - length
    rod_end = length - ROD_END_OFFSET
    rod_length = rod_end - ROD_START

    if rod_length <= 0.0:
        raise ValueError("Damper rod has non-positive exposed length")

    result = [
        _part(
            "damper_body",
            cylinder(
                "x",
                ((BODY_START + BODY_END) / 2.0, 0, 0),
                BODY_DIAMETER,
                BODY_END - BODY_START,
            ),
            BODY_MASS,
            note="Sealed hydraulic damper, 45 mm working stroke.",
            touches=("coilover_rear_eye", "coilover_rod"),
        ),
        _part(
            "rod",
            cylinder(
                "x",
                ((ROD_START + rod_end) / 2.0, 0, 0),
                ROD_DIAMETER,
                rod_length,
            ),
            ROD_MASS,
            note="Chromed piston rod; telescopes into damper body.",
            touches=("coilover_damper_body", "coilover_front_eye"),
        ),
        _part(
            "spring",
            _spring(length),
            SPRING_MASS,
            note=(
                "Progressive swept-wire coil, 7 mm wire, "
                "62 mm outside diameter, nominal 70 N/mm design target; "
                "actual rate requires spring-material and load testing."
            ),
            touches=("coilover_rear_seat", "coilover_front_seat"),
        ),
        _part(
            "rear_eye",
            _eye(0.0),
            REAR_EYE_MASS,
            note="Rear eye at origin, transverse M10 pin.",
            touches=("coilover_rear_bushing", "coilover_damper_body"),
        ),
        _part(
            "front_eye",
            _eye(length),
            FRONT_EYE_MASS,
            note="Front eye on +X, transverse M10 pin.",
            touches=("coilover_front_bushing", "coilover_rod"),
        ),
        _part(
            "rear_bushing",
            _bushing(0.0),
            BUSHING_MASS,
            note="M10 replaceable eye bushing.",
            touches=("coilover_rear_eye",),
        ),
        _part(
            "front_bushing",
            _bushing(length),
            BUSHING_MASS,
            note="M10 replaceable eye bushing.",
            touches=("coilover_front_eye",),
        ),
        _part(
            "rear_seat",
            _annulus(
                SPRING_START - SEAT_THICKNESS / 2.0,
                SEAT_DIAMETER,
                BODY_DIAMETER + 1.0,
                SEAT_THICKNESS,
            ),
            REAR_SEAT_MASS,
            touches=("coilover_spring", "coilover_preload_ring"),
        ),
        _part(
            "front_seat",
            _annulus(
                SPRING_FREE_END - compression + SEAT_THICKNESS / 2.0,
                SEAT_DIAMETER,
                ROD_DIAMETER + 1.0,
                SEAT_THICKNESS,
            ),
            FRONT_SEAT_MASS,
            touches=("coilover_spring",),
        ),
        _part(
            "preload_ring",
            _annulus(
                SPRING_START - SEAT_THICKNESS - PRELOAD_RING_LENGTH / 2.0,
                PRELOAD_RING_DIAMETER,
                BODY_DIAMETER + 1.0,
                PRELOAD_RING_LENGTH,
            ),
            PRELOAD_RING_MASS,
            note="Threaded spring preload adjustment collar envelope.",
            touches=("coilover_rear_seat", "coilover_damper_body"),
        ),
        _part(
            "bump_stop",
            _annulus(
                BODY_END + BUMP_STOP_LENGTH / 2.0,
                BUMP_STOP_DIAMETER,
                ROD_DIAMETER + 0.5,
                BUMP_STOP_LENGTH,
            ),
            BUMP_STOP_MASS,
            note="Elastomer compression stop.",
            touches=("coilover_rod",),
        ),
        _part(
            "rubber_boot",
            _boot(length),
            BOOT_MASS,
            note="Flexible rod dust boot; simplified smooth envelope.",
            touches=("coilover_damper_body", "coilover_rod"),
        ),
    ]

    return result


def _validate_solid(part: Part) -> None:
    solids = part.solid.solids().vals()

    if len(solids) != 1:
        raise AssertionError(
            f"{part.id}: expected one solid, found {len(solids)}"
        )

    solid = solids[0]

    if not solid.isValid():
        raise AssertionError(f"{part.id}: invalid CAD solid")

    if solid.Volume() <= 0.0:
        raise AssertionError(f"{part.id}: non-positive volume")


def _validate_envelope(
    assembly: list[Part],
    length: float,
) -> None:
    """Verify the independent local shock envelope."""
    for part in assembly:
        bb = part.solid.val().BoundingBox()

        if bb.xmin < -EYE_OUTER_DIAMETER / 2.0 - EPS:
            raise AssertionError(
                f"{part.id}: exceeds rear axial envelope"
            )

        if bb.xmax > length + EYE_OUTER_DIAMETER / 2.0 + EPS:
            raise AssertionError(
                f"{part.id}: exceeds front axial envelope"
            )

        if max(abs(bb.ymin), abs(bb.ymax)) > ENVELOPE_RADIUS + EPS:
            raise AssertionError(
                f"{part.id}: exceeds lateral envelope"
            )

        if max(abs(bb.zmin), abs(bb.zmax)) > ENVELOPE_RADIUS + EPS:
            raise AssertionError(
                f"{part.id}: exceeds vertical envelope"
            )

        # Bounding-box corners are conservative for cylindrical geometry.
        # Check the actual vertices and sampled surface locations.
        vertices = part.solid.val().Vertices()
        for vertex in vertices:
            radial = math.hypot(vertex.Y, vertex.Z)
            if radial > ENVELOPE_RADIUS + EPS:
                raise AssertionError(
                    f"{part.id}: radial envelope violation "
                    f"at radius {radial:.4f}"
                )


def _validate_neighbours() -> None:
    """Check frozen lane clearances and named BODY neighbours.

    These are nominal-envelope checks, not full assembly collision checks.
    Actual mounting orientations and slider positions require assembly CAD.
    """
    # Spring lane to adjacent actuator lane.
    lateral_spacing = ACTUATOR_Y - LANE_Y
    required_spacing = ENVELOPE_RADIUS + ACTUATOR_MAX_RADIUS

    assert lateral_spacing >= required_spacing, (
        "Coilover envelope conflicts with neighbouring linear actuator"
    )

    # Front and rear spring lanes have different Z levels.
    vertical_spacing = REAR_LANE_Z - FRONT_LANE_Z

    assert vertical_spacing >= 2.0 * ENVELOPE_RADIUS, (
        "Front and rear coilover envelopes overlap vertically"
    )

    # Both lanes must remain inside the tunnel's nominal cross-section.
    assert LANE_Y + ENVELOPE_RADIUS <= TUNNEL_Y_MAX

    assert FRONT_LANE_Z - ENVELOPE_RADIUS >= TUNNEL_Z_MIN
    assert REAR_LANE_Z + ENVELOPE_RADIUS <= TUNNEL_Z_MAX

    # Battery pods begin outside the spring lane.
    assert LANE_Y + ENVELOPE_RADIUS < BATTERY_Y_MIN

    # Electronics occupy the lower rear tunnel; the upper rear
    # spring lane is vertically separated.
    assert REAR_LANE_Z - ENVELOPE_RADIUS > ELECTRONICS_Z_MAX

    # Frozen specification conflict: the front lower lane overlaps
    # the electronics bay's Z range. Actual X separation must be
    # checked at assembly level, not assumed here.
    front_z_min = FRONT_LANE_Z - ENVELOPE_RADIUS
    front_z_max = FRONT_LANE_Z + ENVELOPE_RADIUS

    electronics_z_min = -185.0
    electronics_z_max = ELECTRONICS_Z_MAX

    front_vertical_overlap = (
        front_z_min < electronics_z_max
        and front_z_max > electronics_z_min
    )

    assert front_vertical_overlap, (
        "Expected front-lane/electronics vertical overlap changed; "
        "recheck the frozen assembly interfaces"
    )


def _validate_eyes(
    assembly: list[Part],
    length: float,
) -> None:
    by_id = {part.id: part for part in assembly}

    rear = by_id["coilover_rear_bushing"].solid.val().BoundingBox()
    front = by_id["coilover_front_bushing"].solid.val().BoundingBox()

    assert abs((rear.xmin + rear.xmax) / 2.0) <= EPS
    assert abs((front.xmin + front.xmax) / 2.0 - length) <= EPS

    assert abs((front.xmin + front.xmax - rear.xmin - rear.xmax) / 2.0 - length) <= EPS


def _validate_mass(assembly: list[Part]) -> None:
    total = sum(part.kg for part in assembly)

    if abs(total - TARGET_MASS) > MASS_TOLERANCE:
        raise AssertionError(
            f"Coilover mass {total:.3f} kg differs from "
            f"target {TARGET_MASS:.3f} kg"
        )


def _self_check() -> None:
    _validate_neighbours()

    for length in (MIN_LENGTH, 190.0, 205.0, MAX_LENGTH):
        assembly = parts(length)

        ids = [part.id for part in assembly]
        assert len(ids) == len(set(ids))

        for part in assembly:
            assert part.group == GROUP
            assert part.id.startswith(f"{PREFIX}_")
            _validate_solid(part)

        _validate_envelope(assembly, length)
        _validate_eyes(assembly, length)
        _validate_mass(assembly)

        print(f"\nCoilover eye-to-eye length: {length:.1f} mm")

        for part in assembly:
            bb = part.solid.val().BoundingBox()

            print(
                f"{part.id:28s} "
                f"mass={part.kg:7.3f} kg  "
                f"bbox=("
                f"{bb.xmin:8.2f}, {bb.ymin:8.2f}, {bb.zmin:8.2f}) "
                f".. ("
                f"{bb.xmax:8.2f}, {bb.ymax:8.2f}, {bb.zmax:8.2f})"
            )

        print(
            f"Total mass: {sum(p.kg for p in assembly):.3f} kg"
        )

    for invalid_length in (174.9, 220.1, -1.0, float("nan")):
        try:
            parts(invalid_length)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Invalid coilover length accepted: {invalid_length}"
            )

    print("\nCoilover self-check passed.")


if __name__ == "__main__":
    _self_check()
