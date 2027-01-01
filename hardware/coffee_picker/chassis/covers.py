"""BODY-frame protective covers, skid plates, spring guards, bumpers and lighting."""

from __future__ import annotations

import cadquery as cq

from .common import Part, box, cylinder, drill, mirror_y


# ---------------------------------------------------------------------------
# Frozen interfaces and fabrication dimensions (mm)
# ---------------------------------------------------------------------------

SKID_THICKNESS = 3.0
SKID_BOTTOM = -194.0
SKID_FLAT_X0 = -135.0
SKID_FLAT_X1 = 230.0
SKID_HALF_WIDTH = 120.0
SKID_REAR_X0 = -300.0
SKID_REAR_RAMP_END = -230.0
SKID_RISE = 35.0
SKID_FRONT_END = 300.0

SIDE_THICKNESS = 1.5
SIDE_Y_INNER = 123.0
SIDE_Y_OUTER = 124.5
SIDE_X_END = 298.0
SIDE_BOTTOM = -185.0
SIDE_TOP = -35.0
SIDE_REAR_END = SKID_REAR_RAMP_END + 10.0
SHAFT_CLEARANCE_DIAMETER = 52.0

TOP_THICKNESS = 1.5
TOP_Z = 162.0
TOP_HALF_X = 230.0
TOP_HALF_Y = 145.0

GUARD_THICKNESS = 1.5
GUARD_X0 = -134.0
GUARD_END_X = 295.0
GUARD_FRONT_Z = -78.0
GUARD_REAR_Z = 157.0
GUARD_WIDTH = 22.0
GUARD_Y = 69.0

BUMPER_DIAMETER = 25.0
BUMPER_WALL = 2.0
BUMPER_X = 610.0
BUMPER_HALF_WIDTH = 145.0
BUMPER_Z = 65.0

TOW_EYE_OUTER_DIAMETER = 40.0
TOW_EYE_INNER_DIAMETER = 20.0
TOW_EYE_THICKNESS = 12.0
TOW_EYE_REQUIRED_LOAD = 5000.0

LIGHT_BAR_LENGTH = 220.0
LIGHT_BAR_HEIGHT = 18.0
LIGHT_BAR_DEPTH = 18.0

# Tunnel envelope.
TUNNEL_X_LIMIT = 300.0
TUNNEL_CENTRE_X_LIMIT = 230.0
TUNNEL_END_Y_LIMIT = 125.0
TUNNEL_Z_MIN = -194.0
TUNNEL_Z_MAX = 165.0

# Battery envelope.
BATTERY_X_LIMIT = 150.0
BATTERY_Y_MIN = 155.0
BATTERY_Y_MAX = 280.0
BATTERY_Z_MIN = -194.0
BATTERY_Z_MAX = -35.0

# Electronics envelope.
ELECTRONICS_X0 = -290.0
ELECTRONICS_X1 = -135.0
ELECTRONICS_Y_LIMIT = 108.0
ELECTRONICS_Z0 = -185.0
ELECTRONICS_Z1 = -40.0

# Pivot tower envelope.
PIVOT_X_LIMIT = 75.0
PIVOT_Y0 = 150.0
PIVOT_Y1 = 402.0
PIVOT_Z0 = -30.0
PIVOT_Z1 = 150.0
ARM_CORRIDOR_Y0 = 290.0
ARM_CORRIDOR_Y1 = 390.0
OUTER_CHEEK_Y0 = 396.0

# Payload deck.
DECK_HALF_X = 280.0
DECK_HALF_Y = 150.0
DECK_TOP = 175.0
DECK_THICKNESS = 5.0

EPS = 1e-5


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _part(
    identifier: str,
    name: str,
    solid: cq.Workplane,
    process: str,
    *,
    material: str = "steel",
    thickness: float | None = None,
    mass: float | None = None,
    note: str = "",
    touches: tuple[str, ...] = (),
) -> Part:
    return Part(
        id=f"covers_{identifier}",
        name=name,
        group="body",
        solid=solid,
        process=process,
        material=material,
        thickness=thickness,
        mass=mass,
        note=note,
        touches=touches,
    )


def _polygon_xz(
    points: list[tuple[float, float]],
    y0: float,
    y1: float,
) -> cq.Workplane:
    """Create a plate from an XZ polygon extruded along positive Y."""
    vertices = [cq.Vector(x, y0, z) for x, z in points]
    vertices.append(vertices[0])
    wire = cq.Wire.makePolygon(vertices)
    face = cq.Face.makeFromWires(wire)

    return cq.Workplane(
        obj=cq.Solid.extrudeLinear(
            face,
            cq.Vector(0.0, y1 - y0, 0.0),
        )
    )


def _tube_y(
    x: float,
    y0: float,
    y1: float,
    z: float,
    outside: float,
    wall: float,
) -> cq.Workplane:
    """Hollow circular steel tube along the Y axis."""
    length = y1 - y0
    centre = (x, (y0 + y1) / 2.0, z)

    outer = cylinder("y", centre, outside, length)
    inner = cylinder("y", centre, outside - 2.0 * wall, length + 2.0)

    return outer.cut(inner)


def _tow_eye(x: float, z: float) -> cq.Workplane:
    """Machined towing lug with a through-hole."""
    lug = cylinder(
        "y",
        (x, 0.0, z),
        TOW_EYE_OUTER_DIAMETER,
        TOW_EYE_THICKNESS,
    )

    return drill(
        lug,
        "y",
        [(x, 0.0, z)],
        TOW_EYE_INNER_DIAMETER,
        TOW_EYE_THICKNESS + 2.0,
    )


def _bbox(
    solid: cq.Workplane,
) -> tuple[float, float, float, float, float, float]:
    bb = solid.val().BoundingBox()
    return (
        bb.xmin, bb.xmax,
        bb.ymin, bb.ymax,
        bb.zmin, bb.zmax,
    )


def _overlap_volume(
    first: cq.Workplane,
    second: cq.Workplane,
) -> float:
    return first.intersect(second).val().Volume()


def _rear_skid_ramp(y0: float, y1: float) -> cq.Workplane:
    """Rear skid rail with a 35 mm rising approach ramp."""
    return _polygon_xz(
        [
            (SKID_REAR_X0, SKID_BOTTOM + SKID_RISE),
            (SKID_REAR_RAMP_END, SKID_BOTTOM),
            (SKID_FLAT_X0, SKID_BOTTOM),
            (SKID_FLAT_X0, SKID_BOTTOM + SKID_THICKNESS),
            (SKID_REAR_RAMP_END, SKID_BOTTOM + SKID_THICKNESS),
            (
                SKID_REAR_X0,
                SKID_BOTTOM + SKID_RISE + SKID_THICKNESS,
            ),
        ],
        y0,
        y1,
    )


def _rear_side_covers() -> tuple[cq.Workplane, cq.Workplane]:
    """Create the rear side cover once and mirror it across the BODY XZ plane."""
    left = box(
        SIDE_REAR_END,
        -151.0,
        SIDE_Y_INNER,
        SIDE_Y_INNER + SIDE_THICKNESS,
        SIDE_BOTTOM,
        SIDE_TOP,
    )

    right = mirror_y(left)

    return left, right


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------

def parts() -> list[Part]:
    result: list[Part] = []

    # Central skid plate.
    skid = box(
        SKID_FLAT_X0,
        SKID_FLAT_X1,
        -SKID_HALF_WIDTH,
        SKID_HALF_WIDTH,
        SKID_BOTTOM,
        SKID_BOTTOM + SKID_THICKNESS,
    )

    result.append(_part(
        "skid_flat",
        "Central 3 mm steel skid plate",
        skid,
        "sheet",
        thickness=SKID_THICKNESS,
        note="Central tunnel skid, clear of the electronics bay.",
        touches=("tunnel",),
    ))

    # Two narrow rear skid rails.
    rear_rails = (
        ("left", 120.0, 125.0),
        ("right", -125.0, -120.0),
    )

    for side, y0, y1 in rear_rails:
        result.append(_part(
            f"skid_rear_ramp_{side}",
            f"Rear {side} sloped skid rail",
            _rear_skid_ramp(y0, y1),
            "sheet",
            thickness=SKID_THICKNESS,
            note="3 mm steel rear ramp outside the electronics bay.",
            touches=("tunnel",),
        ))

    # Front ramp within the stepped tunnel envelope.
    front_ramp = _polygon_xz(
        [
            (SKID_FLAT_X1, SKID_BOTTOM),
            (SKID_FRONT_END, SKID_BOTTOM + SKID_RISE),
            (
                SKID_FRONT_END,
                SKID_BOTTOM + SKID_RISE + SKID_THICKNESS,
            ),
            (SKID_FLAT_X1, SKID_BOTTOM + SKID_THICKNESS),
        ],
        -SKID_HALF_WIDTH,
        SKID_HALF_WIDTH,
    )

    result.append(_part(
        "skid_front_ramp",
        "Front full-width sloped skid",
        front_ramp,
        "sheet",
        thickness=SKID_THICKNESS,
        note="3 mm steel front approach ramp.",
        touches=("tunnel", "covers_skid_flat"),
    ))

    # Rear covers share one geometry; the right cover is its Y mirror.
    rear_left, rear_right = _rear_side_covers()
    rear_panels = {
        "left": rear_left,
        "right": rear_right,
    }

    # Tunnel side covers with shaft clearance.
    for side, y0 in (
        ("left", SIDE_Y_INNER),
        ("right", -SIDE_Y_OUTER),
    ):
        for position, x0, x1 in (
            ("front", 151.0, SIDE_X_END),
            ("rear", -SIDE_X_END, -151.0),
        ):
            if position == "rear":
                panel = rear_panels[side]
            else:
                panel = box(
                    x0,
                    x1,
                    y0,
                    y0 + SIDE_THICKNESS,
                    SIDE_BOTTOM,
                    SIDE_TOP,
                )

            shaft_x = 151.0 if position == "front" else -151.0

            shaft_clearance = cylinder(
                "y",
                (
                    shaft_x,
                    y0 + SIDE_THICKNESS / 2.0,
                    0.0,
                ),
                SHAFT_CLEARANCE_DIAMETER,
                SIDE_THICKNESS + 4.0,
            )

            panel = panel.cut(shaft_clearance)

            result.append(_part(
                f"side_{side}_{position}",
                f"{side.title()} {position} shaft-access cover",
                panel,
                "sheet",
                thickness=SIDE_THICKNESS,
                note="Removable 1.5 mm cover with shaft access.",
                touches=("tunnel",),
            ))

    # Top cover below the payload deck.
    top = box(
        -TOP_HALF_X,
        TOP_HALF_X,
        -TOP_HALF_Y,
        TOP_HALF_Y,
        TOP_Z,
        TOP_Z + TOP_THICKNESS,
    )

    top = top.cut(box(
        -105.0,
        105.0,
        -42.0,
        42.0,
        TOP_Z - 1.0,
        TOP_Z + TOP_THICKNESS + 1.0,
    ))

    result.append(_part(
        "top",
        "Removable upper tunnel cover",
        top,
        "sheet",
        thickness=TOP_THICKNESS,
        note="1.5 mm cover beneath payload deck.",
        touches=("tunnel",),
    ))

    # Finger guards over the two spring lanes.
    for lane, x0, x1, z in (
        ("front", GUARD_X0, GUARD_END_X, GUARD_FRONT_Z),
        ("rear", GUARD_X0, GUARD_END_X, GUARD_REAR_Z),
    ):
        for side, y0 in (
            ("left", GUARD_Y),
            ("right", -GUARD_Y - GUARD_WIDTH),
        ):
            if lane == "front":
                x_start = max(x0, ELECTRONICS_X1)
            else:
                x_start = x0

            guard = box(
                x_start,
                x1,
                y0,
                y0 + GUARD_WIDTH,
                z,
                z + GUARD_THICKNESS,
            )

            result.append(_part(
                f"spring_guard_{lane}_{side}",
                f"{lane.title()} {side} spring finger guard",
                guard,
                "sheet",
                thickness=GUARD_THICKNESS,
                note=(
                    "Fixed overhead finger guard; dynamic linkage "
                    "clearance requires complete assembly validation."
                ),
                touches=("tunnel",),
            ))

    # Front and rear hollow tubular bumpers and towing eyes.
    for end, sign in (
        ("front", 1.0),
        ("rear", -1.0),
    ):
        x = sign * BUMPER_X

        bumper = _tube_y(
            x,
            -BUMPER_HALF_WIDTH,
            BUMPER_HALF_WIDTH,
            BUMPER_Z,
            BUMPER_DIAMETER,
            BUMPER_WALL,
        )

        result.append(_part(
            f"bumper_{end}",
            f"{end.title()} 25 mm OD tubular bumper",
            bumper,
            "tube",
            thickness=BUMPER_WALL,
            note="25 mm OD x 2 mm wall steel tube.",
            touches=(f"covers_tow_eye_{end}",),
        ))

        eye_x = x + sign * 27.0

        result.append(_part(
            f"tow_eye_{end}",
            f"{end.title()} machined towing eye",
            _tow_eye(eye_x, BUMPER_Z),
            "machined",
            thickness=TOW_EYE_THICKNESS,
            note=(
                f"Required design load {TOW_EYE_REQUIRED_LOAD:.0f} N. "
                "5 kN capacity requires separate structural validation "
                "of the lug, welds, mounting and load path."
            ),
            touches=(f"covers_bumper_{end}",),
        ))

    # Purchased front LED light bar.
    light = box(
        BUMPER_X - LIGHT_BAR_DEPTH / 2.0,
        BUMPER_X + LIGHT_BAR_DEPTH / 2.0,
        -LIGHT_BAR_LENGTH / 2.0,
        LIGHT_BAR_LENGTH / 2.0,
        BUMPER_Z + 25.0,
        BUMPER_Z + 25.0 + LIGHT_BAR_HEIGHT,
    )

    result.append(_part(
        "front_light_bar",
        "Front LED light bar",
        light,
        "bought",
        material="aluminium",
        mass=0.35,
        note="220 x 18 x 18 mm purchased lighting envelope.",
        touches=("covers_bumper_front",),
    ))

    return result


# ---------------------------------------------------------------------------
# Assembly and interface validation
# ---------------------------------------------------------------------------

def _validate() -> None:
    built = parts()
    by_id: dict[str, Part] = {}

    for part in built:
        assert part.id.startswith("covers_"), part.id
        assert part.id not in by_id, f"Duplicate ID: {part.id}"
        by_id[part.id] = part

        assert part.group == "body", part.id

        solids = part.solid.solids().vals()

        assert len(solids) == 1, (
            f"{part.id}: expected one solid, got {len(solids)}"
        )

        solid = solids[0]

        assert solid.isValid(), f"{part.id}: invalid solid"
        assert solid.Volume() > EPS, f"{part.id}: zero volume"
        assert part.kg > 0.0, f"{part.id}: invalid mass"

        bb = solid.BoundingBox()

        print(
            f"{part.id:38s} "
            f"mass={part.kg:8.4f} kg  "
            f"bbox=({bb.xmin:8.2f},{bb.xmax:8.2f}) "
            f"({bb.ymin:8.2f},{bb.ymax:8.2f}) "
            f"({bb.zmin:8.2f},{bb.zmax:8.2f})"
        )

    # Central body components must stay inside the stepped tunnel envelope.
    tunnel_parts = (
        "covers_skid_flat",
        "covers_skid_rear_ramp_left",
        "covers_skid_rear_ramp_right",
        "covers_skid_front_ramp",
        "covers_top",
    )

    for identifier in tunnel_parts:
        solid = by_id[identifier].solid

        x0, x1, y0, y1, z0, z1 = _bbox(solid)

        assert x0 >= -TUNNEL_X_LIMIT - EPS, identifier
        assert x1 <= TUNNEL_X_LIMIT + EPS, identifier
        assert z0 >= TUNNEL_Z_MIN - EPS, identifier
        assert z1 <= TUNNEL_Z_MAX + EPS, identifier

        for x in (x0, x1):
            if abs(x) > TUNNEL_CENTRE_X_LIMIT + EPS:
                assert max(abs(y0), abs(y1)) <= (
                    TUNNEL_END_Y_LIMIT + EPS
                ), f"{identifier}: exceeds stepped tunnel width"

    # Side covers must remain inside the applicable tunnel envelope.
    for identifier, part in by_id.items():
        if not identifier.startswith("covers_side_"):
            continue

        x0, x1, y0, y1, z0, z1 = _bbox(part.solid)

        assert x0 >= -TUNNEL_X_LIMIT - EPS, identifier
        assert x1 <= TUNNEL_X_LIMIT + EPS, identifier
        assert z0 >= TUNNEL_Z_MIN - EPS, identifier

        if max(abs(x0), abs(x1)) > TUNNEL_CENTRE_X_LIMIT:
            assert max(abs(y0), abs(y1)) <= (
                TUNNEL_END_Y_LIMIT + EPS
            ), f"{identifier}: violates stepped width"

    # Electronics bay: no skid, cover or guard may intersect it.
    electronics = box(
        ELECTRONICS_X0,
        ELECTRONICS_X1,
        -ELECTRONICS_Y_LIMIT,
        ELECTRONICS_Y_LIMIT,
        ELECTRONICS_Z0,
        ELECTRONICS_Z1,
    )

    electronics_excluded = (
        "covers_skid_flat",
        "covers_skid_rear_ramp_left",
        "covers_skid_rear_ramp_right",
        "covers_skid_front_ramp",
        "covers_top",
        "covers_side_left_front",
        "covers_side_left_rear",
        "covers_side_right_front",
        "covers_side_right_rear",
        "covers_spring_guard_front_left",
        "covers_spring_guard_front_right",
        "covers_spring_guard_rear_left",
        "covers_spring_guard_rear_right",
    )

    for identifier in electronics_excluded:
        volume = _overlap_volume(
            by_id[identifier].solid,
            electronics,
        )

        assert volume <= EPS, (
            f"{identifier} intersects electronics: {volume:.3f} mm^3"
        )

    # Battery pods.
    batteries = (
        box(
            -BATTERY_X_LIMIT,
            BATTERY_X_LIMIT,
            BATTERY_Y_MIN,
            BATTERY_Y_MAX,
            BATTERY_Z_MIN,
            BATTERY_Z_MAX,
        ),
        box(
            -BATTERY_X_LIMIT,
            BATTERY_X_LIMIT,
            -BATTERY_Y_MAX,
            -BATTERY_Y_MIN,
            BATTERY_Z_MIN,
            BATTERY_Z_MAX,
        ),
    )

    # Pivot towers.
    towers = (
        box(
            -PIVOT_X_LIMIT,
            PIVOT_X_LIMIT,
            PIVOT_Y0,
            PIVOT_Y1,
            PIVOT_Z0,
            PIVOT_Z1,
        ),
        box(
            -PIVOT_X_LIMIT,
            PIVOT_X_LIMIT,
            -PIVOT_Y1,
            -PIVOT_Y0,
            PIVOT_Z0,
            PIVOT_Z1,
        ),
    )

    # Payload deck.
    deck = box(
        -DECK_HALF_X,
        DECK_HALF_X,
        -DECK_HALF_Y,
        DECK_HALF_Y,
        DECK_TOP - DECK_THICKNESS,
        DECK_TOP,
    )

    protected = (
        ("battery_left", batteries[0]),
        ("battery_right", batteries[1]),
        ("pivot_left", towers[0]),
        ("pivot_right", towers[1]),
        ("electronics", electronics),
        ("payload_deck", deck),
    )

    for part in built:
        for name, obstacle in protected:
            volume = _overlap_volume(part.solid, obstacle)

            assert volume <= EPS, (
                f"{part.id} intersects {name}: {volume:.3f} mm^3"
            )

    # Finger guards and side covers must not intrude into the arm corridor
    # or the reserved outer tower-cheek space.
    for part in built:
        if not (
            part.id.startswith("covers_spring_guard_")
            or part.id.startswith("covers_side_")
        ):
            continue

        for y0, y1, name in (
            (ARM_CORRIDOR_Y0, ARM_CORRIDOR_Y1, "arm corridor left"),
            (-ARM_CORRIDOR_Y1, -ARM_CORRIDOR_Y0, "arm corridor right"),
            (OUTER_CHEEK_Y0, PIVOT_Y1, "outer cheek left"),
            (-PIVOT_Y1, -OUTER_CHEEK_Y0, "outer cheek right"),
        ):
            obstacle = box(
                -PIVOT_X_LIMIT,
                PIVOT_X_LIMIT,
                y0,
                y1,
                PIVOT_Z0,
                PIVOT_Z1,
            )

            volume = _overlap_volume(part.solid, obstacle)

            assert volume <= EPS, (
                f"{part.id} intersects {name}: {volume:.3f} mm^3"
            )

    # No unintended positive-volume collisions between modeled parts.
    for index, first in enumerate(built):
        for second in built[index + 1:]:
            if (
                second.id in first.touches
                or first.id in second.touches
            ):
                continue

            volume = _overlap_volume(
                first.solid,
                second.solid,
            )

            assert volume <= EPS, (
                f"Unexpected collision: {first.id} / {second.id}: "
                f"{volume:.3f} mm^3"
            )

    # Verify payload deck clearance and electronics boundaries.
    assert TOP_Z + TOP_THICKNESS < DECK_TOP - DECK_THICKNESS

    assert ELECTRONICS_Z0 <= ELECTRONICS_Z1 <= -40.0

    assert (
        abs(SKID_REAR_X0) <= TUNNEL_X_LIMIT
        and abs(SKID_FRONT_END) <= TUNNEL_X_LIMIT
    )

    print(f"Validated {len(built)} covers parts.")
    print(f"Total covers mass: {sum(p.kg for p in built):.3f} kg")
    print(
        "Towing-eye 5 kN capacity, weld sizing, bumper mounting, "
        "and moving suspension clearances require separate "
        "structural and assembly verification."
    )


if __name__ == "__main__":
    _validate()
