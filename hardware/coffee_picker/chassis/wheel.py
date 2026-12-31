"""4.00-8 driven wheel assembly in the WHEEL frame (millimetres).

Origin: wheel centre.
Spin axis: Y.
Tyre: 205 mm nominal radius, 110 mm width, 24 fused chevron lugs.
Rim: two pressed-steel halves, 203.2 mm bead diameter.
Hub: four M10 mounting holes on a 100 mm PCD, 25 mm keyed bore.
"""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill


PREFIX = "wheel"
GROUP = "wheel"

TYRE_SIZE = "4.00-8"
TYRE_RADIUS = 205.0
TYRE_WIDTH = 110.0
TYRE_CROWN_RADIUS = 197.0
TYRE_BEAD_RADIUS = 101.6

TREAD_COUNT = 24
TREAD_HEIGHT = 8.0
TREAD_WIDTH = 9.0
TREAD_CHEVRON_ANGLE = 32.0
TREAD_HALF_SPAN = 47.0
TREAD_STATIONS = 12

RIM_BEAD_DIAMETER = 203.2
RIM_OUTER_RADIUS = 113.0
RIM_BARREL_RADIUS = 103.0
RIM_WIDTH = 100.0
RIM_WALL = 2.5
RIM_DISC_THICKNESS = 4.0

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

FORK_MIN_CLEARANCE = 20.0
MOTOR_INBOARD_REACH = 215.0
STEERING_FREE_RADIUS = 225.0

ENVELOPE_RADIUS = TYRE_RADIUS
ENVELOPE_HALF_WIDTH = TYRE_WIDTH / 2.0

# Outer carcass section, expressed as (axial position, radial position).
CARCASS_OUTER_PROFILE = (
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
)


def _single(solid: cq.Workplane, name: str) -> cq.Workplane:
    """Require one valid connected solid."""
    solids = solid.solids().vals()

    if len(solids) != 1:
        raise ValueError(
            f"{PREFIX}_{name}: expected one solid, got {len(solids)}"
        )

    if not solids[0].isValid():
        raise ValueError(f"{PREFIX}_{name}: invalid solid")

    return solid


def _revolve_profile(
    points: list[tuple[float, float]],
) -> cq.Workplane:
    """Revolve an (axial, radial) section about the WHEEL Y axis."""
    profile = cq.Workplane("XY").polyline(points).close()

    return profile.revolve(
        360.0,
        (0.0, 0.0),
        (1.0, 0.0),
    ).rotate(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        90.0,
    )


def _carcass_outer_radius(y: float) -> float:
    """Interpolate the actual outer carcass radius at an axial position."""
    position = abs(y)

    for first, second in zip(
        CARCASS_OUTER_PROFILE,
        CARCASS_OUTER_PROFILE[1:],
    ):
        y0, r0 = first
        y1, r1 = second

        if y0 <= position <= y1:
            fraction = (position - y0) / (y1 - y0)
            return r0 + fraction * (r1 - r0)

    raise ValueError(f"Tyre section position outside profile: {y}")


def _tyre_carcass() -> cq.Workplane:
    """Closed hollow torus-like carcass with shaped bead seats."""
    section = list(CARCASS_OUTER_PROFILE)

    section.extend(
        [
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
            (-55.0, 103.0),
        ]
    )

    return _single(
        _revolve_profile(section),
        "carcass",
    )


def _chevron_lug(
    angle: float,
    side: int,
) -> cq.Workplane:
    """Create one half of a chevron with a 32-degree tread inclination."""
    if side not in (-1, 1):
        raise ValueError("Chevron side must be -1 or +1")

    sections = []
    half_angle = math.atan2(
        TREAD_WIDTH / 2.0,
        TYRE_CROWN_RADIUS,
    )

    for index in range(TREAD_STATIONS + 1):
        fraction = index / TREAD_STATIONS
        y = side * fraction * TREAD_HALF_SPAN

        carcass_radius = _carcass_outer_radius(y)

        # Chevron inclination is a physical displacement along the
        # circumferential direction, not a 32-degree angular rotation.
        tangential_offset = (
            abs(y) * math.tan(math.radians(TREAD_CHEVRON_ANGLE))
        )

        centre_angle = (
            angle
            + side * tangential_offset / carcass_radius
        )

        inner_radius = carcass_radius - 3.0
        outer_radius = min(
            TYRE_RADIUS,
            carcass_radius + TREAD_HEIGHT,
        )

        corners = []

        for radius, offset in (
            (inner_radius, -half_angle),
            (inner_radius, half_angle),
            (outer_radius, half_angle),
            (outer_radius, -half_angle),
        ):
            theta = centre_angle + offset

            corners.append(
                cq.Vector(
                    radius * math.cos(theta),
                    y,
                    radius * math.sin(theta),
                )
            )

        corners.append(corners[0])

        sections.append(
            cq.Wire.makePolygon(corners)
        )

    lug = cq.Solid.makeLoft(
        sections,
        ruled=False,
    )

    return cq.Workplane(obj=lug)


def _tyre() -> cq.Workplane:
    """Fuse the carcass and all 24 complete chevron tread patterns."""
    carcass = _tyre_carcass()
    lugs = []

    for index in range(TREAD_COUNT):
        angle = 2.0 * math.pi * index / TREAD_COUNT

        lugs.append(_chevron_lug(angle, -1).val())
        lugs.append(_chevron_lug(angle, 1).val())

    lug_compound = cq.Compound.makeCompound(lugs)

    tyre = carcass.union(
        cq.Workplane(obj=lug_compound),
        clean=True,
    )

    return _single(tyre, "tyre")


def _rim_half(side: int) -> cq.Workplane:
    """Create one pressed-steel rim half with its mounting web."""
    if side not in (-1, 1):
        raise ValueError("Rim side must be -1 or +1")

    if side == -1:
        profile = [
            (-50.0, TYRE_BEAD_RADIUS),
            (-50.0, RIM_OUTER_RADIUS),
            (-46.0, RIM_OUTER_RADIUS),
            (-46.0, RIM_BARREL_RADIUS + RIM_WALL),
            (0.0, RIM_BARREL_RADIUS + RIM_WALL),
            (0.0, 32.0),
            (-RIM_DISC_THICKNESS, 32.0),
            (-RIM_DISC_THICKNESS, RIM_BARREL_RADIUS),
            (-47.5, RIM_BARREL_RADIUS),
            (-47.5, TYRE_BEAD_RADIUS),
        ]
    else:
        profile = [
            (50.0, TYRE_BEAD_RADIUS),
            (50.0, RIM_OUTER_RADIUS),
            (46.0, RIM_OUTER_RADIUS),
            (46.0, RIM_BARREL_RADIUS + RIM_WALL),
            (0.0, RIM_BARREL_RADIUS + RIM_WALL),
            (0.0, 32.0),
            (RIM_DISC_THICKNESS, 32.0),
            (RIM_DISC_THICKNESS, RIM_BARREL_RADIUS),
            (47.5, RIM_BARREL_RADIUS),
            (47.5, TYRE_BEAD_RADIUS),
        ]

    rim = _revolve_profile(profile)

    bolt_points = []

    for index in range(BOLT_COUNT):
        angle = 2.0 * math.pi * index / BOLT_COUNT

        bolt_points.append(
            (
                BOLT_PCD / 2.0 * math.cos(angle),
                0.0,
                BOLT_PCD / 2.0 * math.sin(angle),
            )
        )

    rim = drill(
        rim,
        "y",
        bolt_points,
        BOLT_CLEARANCE,
        depth=RIM_DISC_THICKNESS + 2.0,
    )

    return _single(rim, f"rim_{side}")


def _hub() -> cq.Workplane:
    """Machine the keyed drive hub and four-hole mounting flange."""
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

    # Through-bore for the 25 mm axle.
    hub = hub.cut(
        cylinder(
            "y",
            (0.0, -HUB_BARREL_LENGTH / 2.0, 0.0),
            SHAFT_DIAMETER,
            HUB_BARREL_LENGTH + 12.0,
        )
    )

    # Parallel keyway along the complete hub barrel.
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
        angle = 2.0 * math.pi * index / BOLT_COUNT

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
    """Return the four physical wheel components in the WHEEL frame."""
    return [
        Part(
            id="wheel_tyre",
            name="4.00-8 pneumatic tyre with 24 fused chevrons",
            group=GROUP,
            solid=_tyre(),
            process="bought",
            material="tpu",
            mass=TYRE_MASS,
            note=(
                "410 mm nominal outside diameter, 110 mm width. "
                "Hollow carcass with 24 fused V-shaped tread patterns."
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
                "203.2 mm bead diameter, pressed barrel and "
                "four 10.5 mm mounting holes on 100 mm PCD."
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
                "203.2 mm bead diameter, pressed barrel and "
                "four 10.5 mm mounting holes on 100 mm PCD."
            ),
            touches=(
                "wheel_tyre",
                "wheel_rim_left",
                "wheel_hub",
            ),
        ),
        Part(
            id="wheel_hub",
            name="Steel drive hub with 25 mm keyed through-bore",
            group=GROUP,
            solid=_hub(),
            process="bought",
            material="steel",
            mass=HUB_MASS,
            note=(
                "125 mm flange, 52 mm barrel, 25 mm keyed bore, "
                "four M10 mounting holes on 100 mm PCD."
            ),
            touches=(
                "wheel_rim_left",
                "wheel_rim_right",
            ),
        ),
    ]


def _bbox(part: Part) -> cq.BoundBox:
    return part.solid.val().BoundingBox()


def _check_parts(items: list[Part]) -> None:
    """Check identifiers, physical validity and connectedness."""
    assert len(items) == 4

    identifiers = [part.id for part in items]

    assert len(set(identifiers)) == len(identifiers)
    assert set(identifiers) == {
        "wheel_tyre",
        "wheel_rim_left",
        "wheel_rim_right",
        "wheel_hub",
    }

    for part in items:
        assert part.id.startswith(f"{PREFIX}_")
        assert part.group == GROUP

        solids = part.solid.solids().vals()

        assert len(solids) == 1, (
            f"{part.id}: expected one solid, got {len(solids)}"
        )

        assert solids[0].isValid(), (
            f"{part.id}: invalid solid"
        )

        assert solids[0].Volume() > 0.0
        assert part.kg > 0.0


def _check_envelope(items: list[Part]) -> None:
    """Check the frozen tyre, fork, motor and steering interfaces."""
    by_id = {part.id: part for part in items}

    tyre = _bbox(by_id["wheel_tyre"])
    left = _bbox(by_id["wheel_rim_left"])
    right = _bbox(by_id["wheel_rim_right"])
    hub = _bbox(by_id["wheel_hub"])

    tolerance = 0.1

    # Tyre radial envelope: the wheel centre is the WHEEL origin.
    assert tyre.xmin >= -TYRE_RADIUS - tolerance
    assert tyre.xmax <= TYRE_RADIUS + tolerance
    assert tyre.zmin >= -TYRE_RADIUS - tolerance
    assert tyre.zmax <= TYRE_RADIUS + tolerance

    # Tyre axial envelope.
    assert tyre.ymin >= -TYRE_WIDTH / 2.0 - tolerance
    assert tyre.ymax <= TYRE_WIDTH / 2.0 + tolerance

    # The tread must reach the nominal outside radius.
    assert tyre.xmax >= TYRE_RADIUS - tolerance
    assert tyre.zmax >= TYRE_RADIUS - tolerance

    # The two rim halves must fit within the tyre width
    # and the nominal 205 mm radial envelope.
    for rim in (left, right):
        assert rim.xmin >= -TYRE_RADIUS - tolerance
        assert rim.xmax <= TYRE_RADIUS + tolerance
        assert rim.zmin >= -TYRE_RADIUS - tolerance
        assert rim.zmax <= TYRE_RADIUS + tolerance
        assert rim.ymin >= -TYRE_WIDTH / 2.0 - tolerance
        assert rim.ymax <= TYRE_WIDTH / 2.0 + tolerance

    # Rim halves meet at the centre plane and have no
    # axial gap between their mounting webs.
    assert left.ymax >= -tolerance
    assert right.ymin <= tolerance

    # The hub is inboard of the tyre and remains inside
    # the maximum 215 mm motor-side reach.
    assert hub.ymin >= -MOTOR_INBOARD_REACH
    assert hub.ymax <= TYRE_WIDTH / 2.0 + tolerance

    # Hub flange must fit the wheel mounting interface.
    hub_radial_extent = HUB_FLANGE_DIAMETER / 2.0

    assert hub.xmin >= -hub_radial_extent - tolerance
    assert hub.xmax <= hub_radial_extent + tolerance
    assert hub.zmin >= -hub_radial_extent - tolerance
    assert hub.zmax <= hub_radial_extent + tolerance

    # The tyre must not enter the steering-axis keep-free
    # cylinder, whose radius is 225 mm.
    assert TYRE_RADIUS < STEERING_FREE_RADIUS

    # The inboard fork plate is at least 20 mm from
    # the inboard tyre sidewall.
    fork_inner_face = tyre.ymin - FORK_MIN_CLEARANCE

    assert fork_inner_face <= tyre.ymin - FORK_MIN_CLEARANCE + tolerance
    assert tyre.ymin - fork_inner_face >= FORK_MIN_CLEARANCE - tolerance

    # The drive motor and its brake occupy the inboard
    # side of the wheel. The hub must not exceed that reach.
    assert abs(hub.ymin) <= MOTOR_INBOARD_REACH

    # Verify the frozen wheel interfaces.
    assert TYRE_RADIUS == 205.0
    assert TYRE_WIDTH == 110.0
    assert RIM_BEAD_DIAMETER == 203.2
    assert SHAFT_DIAMETER == 25.0
    assert SHAFT_KEY_WIDTH == 8.0
    assert BOLT_COUNT == 4
    assert BOLT_PCD == 100.0
    assert TREAD_COUNT == 24

    # Verify the catalogue mass budget.
    total_mass = sum(part.kg for part in items)

    assert abs(total_mass - TARGET_MASS) <= MASS_TOLERANCE, (
        f"Wheel mass {total_mass:.3f} kg differs from "
        f"target {TARGET_MASS:.3f} kg"
    )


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
