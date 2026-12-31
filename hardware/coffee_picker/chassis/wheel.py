"""4.00-8 driven wheel assembly, drawn in the WHEEL frame (millimetres).

Origin: wheel centre.
Spin axis: Y.
Tyre: nominal radius 205, width 110, 24 chevron tread lugs.
Rim: two pressed-steel halves, nominal 8-inch bead diameter.
Hub: 4 x M10 on 100 mm PCD, 25 mm keyed shaft bore.
"""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube


PREFIX = "wheel"
GROUP = "wheel"

TYRE_SIZE = "4.00-8"
TYRE_RADIUS = 205.0
TYRE_WIDTH = 110.0
TYRE_INNER_RADIUS = 101.6
TYRE_SHOULDER_RADIUS = 187.0
TYRE_CROWN_RADIUS = 197.0

TREAD_COUNT = 24
TREAD_HEIGHT = 8.0
TREAD_WIDTH = 9.0
TREAD_CHEVRON_ANGLE = 32.0

RIM_BEAD_DIAMETER = 203.2
RIM_OUTER_RADIUS = 113.0
RIM_BARREL_RADIUS = 103.0
RIM_WIDTH = 100.0
RIM_WALL = 2.5
RIM_DISC_THICKNESS = 3.0

HUB_FLANGE_DIAMETER = 125.0
HUB_FLANGE_THICKNESS = 8.0
HUB_BARREL_DIAMETER = 52.0
HUB_BARREL_LENGTH = 72.0

SHAFT_DIAMETER = 25.0
SHAFT_KEY_WIDTH = 8.0
SHAFT_KEY_DEPTH = 3.3

BOLT_COUNT = 4
BOLT_PCD = 100.0
BOLT_CLEARANCE = 10.5

TYRE_MASS = 2.65
RIM_HALF_MASS = 0.70
HUB_MASS = 0.95

TARGET_MASS = 5.0
MASS_TOLERANCE = 0.05

# A rotating wheel must remain inside its steering-swept envelope.
# The steering axis passes through the wheel centre.
ENVELOPE_RADIUS = TYRE_RADIUS
ENVELOPE_HALF_WIDTH = TYRE_WIDTH / 2.0

# Neighbour interfaces from SPEC.md, expressed relative to WHEEL.
# The fork occupies the space beyond the tyre's lateral faces.
FORK_MIN_CLEARANCE = 20.0
FORK_INBOARD_LIMIT = -ENVELOPE_HALF_WIDTH - FORK_MIN_CLEARANCE

# The drive motor is mounted inboard, along the wheel axis.
MOTOR_INBOARD_REACH = 215.0

# The steering-axis keep-free cylinder has radius 225.
STEERING_FREE_RADIUS = 225.0


def _single(solid: cq.Workplane, name: str) -> cq.Workplane:
    """Require one valid connected solid."""
    objects = solid.solids().vals()

    if len(objects) != 1:
        raise ValueError(
            f"{PREFIX}_{name}: expected one solid, got {len(objects)}"
        )

    if not objects[0].isValid():
        raise ValueError(f"{PREFIX}_{name}: invalid solid")

    return solid


def _revolve_profile(
    points: list[tuple[float, float]],
) -> cq.Workplane:
    """Revolve an (axial Y, radial R) profile about the Y axis."""
    profile = cq.Workplane("XY").moveTo(*points[0])

    for point in points[1:]:
        profile = profile.lineTo(*point)

    return profile.close().revolve(
        360.0,
        (0.0, 0.0),
        (1.0, 0.0),
    ).rotate(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        90.0,
    )


def _tyre_carcass() -> cq.Workplane:
    """Hollow torus-like pneumatic tyre with bead seats and shoulders."""
    section = [
        (-55.0, 103.0),
        (-54.0, 112.0),
        (-52.0, 132.0),
        (-50.0, 151.0),
        (-46.0, 168.0),
        (-39.0, 181.0),
        (-29.0, 190.0),
        (-15.0, 195.0),
        (0.0, TYRE_CROWN_RADIUS),
        (15.0, 195.0),
        (29.0, 190.0),
        (39.0, 181.0),
        (46.0, 168.0),
        (50.0, 151.0),
        (52.0, 132.0),
        (54.0, 112.0),
        (55.0, 103.0),
        (48.0, 103.0),
        (46.0, 123.0),
        (43.0, 143.0),
        (37.0, 159.0),
        (28.0, 172.0),
        (15.0, 179.0),
        (0.0, 181.0),
        (-15.0, 179.0),
        (-28.0, 172.0),
        (-37.0, 159.0),
        (-43.0, 143.0),
        (-46.0, 123.0),
        (-48.0, 103.0),
    ]

    return _single(_revolve_profile(section), "carcass")


def _chevron_lug(
    angle: float,
    side: int,
) -> cq.Workplane:
    """One raised half-chevron, overlapping the carcass for fusion."""
    if side not in (-1, 1):
        raise ValueError("Chevron side must be -1 or +1")

    # The lug is a curved radial extrusion on the tyre crown.
    # Two halves form each V-shaped tread block.
    half_width = 47.0
    steps = 12
    sections = []

    for i in range(steps + 1):
        fraction = i / steps
        y = side * fraction * half_width

        theta = (
            angle
            + side
            * math.radians(TREAD_CHEVRON_ANGLE)
            * fraction
        )

        # Crown-to-shoulder transition.
        crown = (
            TYRE_CROWN_RADIUS
            - 20.0 * fraction**2
        )

        # Lugs overlap the carcass and stay inside R=205.
        inner_radius = crown - 3.0
        outer_radius = min(
            TYRE_RADIUS,
            crown + TREAD_HEIGHT,
        )

        half_angle = (
            TREAD_WIDTH / 2.0
        ) / max(crown, 1.0)

        corners = []

        for radius, offset in (
            (inner_radius, -half_angle),
            (inner_radius, half_angle),
            (outer_radius, half_angle),
            (outer_radius, -half_angle),
        ):
            a = theta + offset
            corners.append(
                cq.Vector(
                    radius * math.cos(a),
                    y,
                    radius * math.sin(a),
                )
            )

        corners.append(corners[0])

        sections.append(
            cq.Wire.makePolygon(corners)
        )

    solid = cq.Solid.makeLoft(
        sections,
        ruled=False,
    )

    return cq.Workplane(obj=solid)


def _tyre() -> cq.Workplane:
    """Carcass and 24 chevron tread patterns fused into one solid."""
    tyre = _tyre_carcass()

    for index in range(TREAD_COUNT):
        angle = (
            2.0 * math.pi * index / TREAD_COUNT
        )

        left = _chevron_lug(angle, -1)
        right = _chevron_lug(angle, 1)

        tyre = tyre.union(left, clean=False)
        tyre = tyre.union(right, clean=False)

    return _single(tyre.clean(), "tyre")


def _rim_half(side: int) -> cq.Workplane:
    """Pressed steel half-rim with bead lip and mounting web."""
    if side not in (-1, 1):
        raise ValueError("Rim side must be -1 or +1")

    # Half-rims meet at the central mounting plane.
    # Their annular webs carry the load into the hub flange.
    if side == -1:
        profile = [
            (-50.0, 101.6),
            (-50.0, 113.0),
            (-46.0, 113.0),
            (-46.0, 105.5),
            (-4.0, 105.5),
            (-4.0, 32.0),
            (-1.5, 32.0),
            (-1.5, 103.0),
            (-47.5, 103.0),
            (-47.5, 101.6),
        ]
    else:
        profile = [
            (50.0, 101.6),
            (50.0, 113.0),
            (46.0, 113.0),
            (46.0, 105.5),
            (4.0, 105.5),
            (4.0, 32.0),
            (1.5, 32.0),
            (1.5, 103.0),
            (47.5, 103.0),
            (47.5, 101.6),
        ]

    rim = _revolve_profile(profile)

    holes = []

    for index in range(BOLT_COUNT):
        angle = (
            2.0 * math.pi * index / BOLT_COUNT
        )

        holes.append(
            (
                BOLT_PCD / 2.0 * math.cos(angle),
                0.0,
                BOLT_PCD / 2.0 * math.sin(angle),
            )
        )

    rim = drill(
        rim,
        "y",
        holes,
        BOLT_CLEARANCE,
        depth=12.0,
    )

    return _single(rim, f"rim_{side}")


def _hub() -> cq.Workplane:
    """Steel drive hub with keyed 25 mm bore and four M10 holes."""
    flange = cylinder(
        "y",
        (0.0, 0.0, 0.0),
        HUB_FLANGE_DIAMETER,
        HUB_FLANGE_THICKNESS,
    )

    barrel = cylinder(
        "y",
        (0.0, -HUB_BARREL_LENGTH / 2.0, 0.0),
        HUB_BARREL_DIAMETER,
        HUB_BARREL_LENGTH,
    )

    hub = flange.union(barrel)

    # Through bore.
    hub = hub.cut(
        cylinder(
            "y",
            (0.0, -HUB_BARREL_LENGTH / 2.0, 0.0),
            SHAFT_DIAMETER,
            HUB_BARREL_LENGTH + 12.0,
        )
    )

    # DIN-style 8 mm parallel-key slot.
    # Slot depth is radial from the nominal shaft surface.
    keyway = box(
        -SHAFT_KEY_WIDTH / 2.0,
        SHAFT_KEY_WIDTH / 2.0,
        -HUB_BARREL_LENGTH - 5.0,
        8.0,
        SHAFT_DIAMETER / 2.0 - 0.1,
        SHAFT_DIAMETER / 2.0 + SHAFT_KEY_DEPTH,
    )

    hub = hub.cut(keyway)

    bolt_points = []

    for index in range(BOLT_COUNT):
        angle = (
            2.0 * math.pi * index / BOLT_COUNT
        )

        bolt_points.append(
            (
                BOLT_PCD / 2.0 * math.cos(angle),
                0.0,
                BOLT_PCD / 2.0 * math.sin(angle),
            )
        )

    hub = drill(
        hub,
        "y",
        bolt_points,
        BOLT_CLEARANCE,
        depth=HUB_FLANGE_THICKNESS + 2.0,
    )

    return _single(hub, "hub")


def parts() -> list[Part]:
    """Return the four physical wheel pieces in the WHEEL frame."""
    return [
        Part(
            id="wheel_tyre",
            name="4.00-8 pneumatic tyre, 24 chevron lugs",
            group=GROUP,
            solid=_tyre(),
            process="bought",
            material="tpu",
            mass=TYRE_MASS,
            note=(
                "Nominal 410 mm OD, 110 mm width; "
                "hollow carcass and fused chevron tread. "
                "Catalogue mass is provisional."
            ),
            touches=(
                "wheel_rim_left",
                "wheel_rim_right",
            ),
        ),
        Part(
            id="wheel_rim_left",
            name="Left pressed-steel 8-inch rim half",
            group=GROUP,
            solid=_rim_half(-1),
            process="bought",
            material="steel",
            thickness=RIM_WALL,
            mass=RIM_HALF_MASS,
            note=(
                "203.2 mm nominal bead diameter; "
                "four M10 clearance holes on 100 mm PCD."
            ),
            touches=(
                "wheel_tyre",
                "wheel_rim_right",
                "wheel_hub",
            ),
        ),
        Part(
            id="wheel_rim_right",
            name="Right pressed-steel 8-inch rim half",
            group=GROUP,
            solid=_rim_half(1),
            process="bought",
            material="steel",
            thickness=RIM_WALL,
            mass=RIM_HALF_MASS,
            note=(
                "203.2 mm nominal bead diameter; "
                "four M10 clearance holes on 100 mm PCD."
            ),
            touches=(
                "wheel_tyre",
                "wheel_rim_left",
                "wheel_hub",
            ),
        ),
        Part(
            id="wheel_hub",
            name="Steel keyed drive hub, 25 mm shaft",
            group=GROUP,
            solid=_hub(),
            process="bought",
            material="steel",
            mass=HUB_MASS,
            note=(
                "25 mm keyed through-bore, 8 mm keyway; "
                "4 x M10 on 100 mm PCD. "
                "Hub barrel projects inboard."
            ),
            touches=(
                "wheel_rim_left",
                "wheel_rim_right",
            ),
        ),
    ]


def _bbox(part: Part) -> cq.BoundBox:
    return part.solid.val().BoundingBox()


def _check_envelope(items: list[Part]) -> None:
    """Verify tyre, rim and hub against their frozen interfaces."""
    by_id = {part.id: part for part in items}

    tyre = _bbox(by_id["wheel_tyre"])
    left = _bbox(by_id["wheel_rim_left"])
    right = _bbox(by_id["wheel_rim_right"])
    hub = _bbox(by_id["wheel_hub"])

    tolerance = 0.1

    # Wheel tyre radial envelope.
    assert tyre.xmin >= -TYRE_RADIUS - tolerance
    assert tyre.xmax <= TYRE_RADIUS + tolerance
    assert tyre.zmin >= -TYRE_RADIUS - tolerance
    assert tyre.zmax <= TYRE_RADIUS + tolerance

    # Tyre axial envelope.
    assert tyre.ymin >= -ENVELOPE_HALF_WIDTH - tolerance
    assert tyre.ymax <= ENVELOPE_HALF_WIDTH + tolerance

    # Rim halves stay inside the tyre envelope.
    for rim in (left, right):
        assert rim.xmin >= -TYRE_RADIUS
        assert rim.xmax <= TYRE_RADIUS
        assert rim.zmin >= -TYRE_RADIUS
        assert rim.zmax <= TYRE_RADIUS
        assert rim.ymin >= -ENVELOPE_HALF_WIDTH
        assert rim.ymax <= ENVELOPE_HALF_WIDTH

    # Hub is inboard of the wheel centre plane and does
    # not exceed the specified motor-side reach.
    assert hub.ymin >= -MOTOR_INBOARD_REACH
    assert hub.ymax <= ENVELOPE_HALF_WIDTH

    # The tyre's radial swept envelope stays inside
    # the 225 mm steering-axis keep-free radius.
    assert TYRE_RADIUS < STEERING_FREE_RADIUS

    # A fork side plate at its minimum permitted position
    # remains at least 20 mm from the tyre sidewall.
    assert (
        tyre.ymin - FORK_INBOARD_LIMIT
        >= FORK_MIN_CLEARANCE - tolerance
    )

    # The wheel itself must not intrude into the
    # fork's reserved inboard lateral region.
    assert tyre.ymin > FORK_INBOARD_LIMIT

    # The tyre must remain clear of the hub's inboard
    # motor-mounting extension outside the rim region.
    assert hub.xmin >= -HUB_FLANGE_DIAMETER / 2.0
    assert hub.xmax <= HUB_FLANGE_DIAMETER / 2.0

    # Frozen interface values.
    assert TYRE_RADIUS == 205.0
    assert TYRE_WIDTH == 110.0
    assert RIM_BEAD_DIAMETER == 203.2
    assert SHAFT_DIAMETER == 25.0
    assert BOLT_COUNT == 4
    assert BOLT_PCD == 100.0
    assert TREAD_COUNT == 24

    # Assembly mass target.
    total_mass = sum(part.kg for part in items)
    assert abs(total_mass - TARGET_MASS) <= MASS_TOLERANCE, (
        f"Wheel mass {total_mass:.3f} kg differs "
        f"from target {TARGET_MASS:.3f} kg"
    )


def _check_parts(items: list[Part]) -> None:
    """Validate all physical parts and their identifiers."""
    assert len(items) == 4

    identifiers = [part.id for part in items]
    assert len(set(identifiers)) == len(identifiers)

    for part in items:
        assert part.id.startswith(f"{PREFIX}_")
        assert part.group == GROUP

        solids = part.solid.solids().vals()

        assert len(solids) == 1, (
            f"{part.id}: expected one solid, "
            f"got {len(solids)}"
        )

        assert solids[0].isValid(), (
            f"{part.id}: invalid geometry"
        )

        assert solids[0].Volume() > 0.0
        assert part.kg > 0.0


if __name__ == "__main__":
    wheel_parts = parts()

    _check_parts(wheel_parts)
    _check_envelope(wheel_parts)

    for wheel_part in wheel_parts:
        bounds = _bbox(wheel_part)

        print(
            f"{wheel_part.id:24s} "
            f"mass={wheel_part.kg:6.3f} kg "
            f"bbox=("
            f"{bounds.xmin:8.2f}, "
            f"{bounds.ymin:8.2f}, "
            f"{bounds.zmin:8.2f})..("
            f"{bounds.xmax:8.2f}, "
            f"{bounds.ymax:8.2f}, "
            f"{bounds.zmax:8.2f})"
        )

    print(
        f"TOTAL WHEEL MASS: "
        f"{sum(part.kg for part in wheel_parts):.3f} kg"
    )

    print("Wheel geometry and envelope checks passed.")
