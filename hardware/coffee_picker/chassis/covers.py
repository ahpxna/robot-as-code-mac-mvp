"""BODY-frame protective covers, guards, bumpers and lighting for the terrain chassis."""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube


# All dimensions are millimetres unless otherwise stated.
SKID_THICKNESS = 3.0
SKID_HALF_WIDTH = 120.0
SKID_FLAT_END = 230.0
SKID_END = 300.0
SKID_BOTTOM = -194.0
SKID_RISE = 35.0

SIDE_THICKNESS = 1.5
SIDE_INNER_Y = 123.0
SIDE_OUTER_Y = 124.5
SIDE_X_END = 298.0
SIDE_BOTTOM = -185.0
SIDE_TOP = -35.0

TOP_THICKNESS = 1.5
TOP_Z = 162.0
TOP_HALF_X = 280.0
TOP_HALF_Y = 145.0

GUARD_THICKNESS = 1.5
GUARD_X0 = -230.0
GUARD_X1 = 295.0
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
TOW_EYE_RATING_N = 5000.0

LIGHT_BAR_LENGTH = 220.0
LIGHT_BAR_HEIGHT = 18.0
LIGHT_BAR_DEPTH = 18.0

MUD_THICKNESS = 2.0
MUD_X0 = 545.0
MUD_X1 = 600.0
MUD_Y0 = 292.0
MUD_Y1 = 388.0
MUD_Z0 = 110.0
MUD_Z1 = 112.0

# Frozen interfaces.
TUNNEL_CENTRE_HALF_WIDTH = 150.0
TUNNEL_END_HALF_WIDTH = 125.0
TUNNEL_HALF_LENGTH = 300.0
TUNNEL_Z_MIN = -194.0
TUNNEL_Z_MAX = 165.0

BATTERY_X_LIMIT = 150.0
BATTERY_Y_MIN = 155.0
BATTERY_Y_MAX = 280.0
BATTERY_Z_MIN = -194.0
BATTERY_Z_MAX = -25.0

ELECTRONICS_X0 = -290.0
ELECTRONICS_X1 = -135.0
ELECTRONICS_Y_LIMIT = 120.0
ELECTRONICS_Z0 = -185.0
ELECTRONICS_Z1 = -40.0

PIVOT_X_LIMIT = 75.0
PIVOT_Y0 = 150.0
PIVOT_Y1 = 395.0
PIVOT_Z0 = -30.0
PIVOT_Z1 = 150.0

DECK_HALF_X = 280.0
DECK_HALF_Y = 150.0
DECK_TOP = 175.0
DECK_PLATE_THICKNESS = 5.0

STEERING_KEEP_RADIUS = 225.0
STEERING_X_MIN = 370.0
STEERING_X_MAX = 440.0

EPS = 1e-5


def _sheet_polygon_xz(
    points: list[tuple[float, float]],
    y0: float,
    thickness: float,
) -> cq.Workplane:
    """Extrude an XZ sheet toward positive Y."""
    vertices = [cq.Vector(x, y0, z) for x, z in points]
    vertices.append(vertices[0])
    wire = cq.Wire.makePolygon(vertices)
    face = cq.Face.makeFromWires(wire)
    return cq.Workplane(obj=cq.Solid.extrudeLinear(
        face, cq.Vector(0, thickness, 0)
    ))


def _tube_y(
    x: float,
    y0: float,
    y1: float,
    z: float,
    outside: float,
    wall: float,
) -> cq.Workplane:
    """A real hollow circular tube running along Y."""
    centre = (x, (y0 + y1) / 2.0, z)
    outer = cylinder("y", centre, outside, y1 - y0)
    inner = cylinder("y", centre, outside - 2.0 * wall, y1 - y0 + 2.0)
    return outer.cut(inner)


def _tow_eye(x: float, z: float) -> cq.Workplane:
    """Vertical towing lug with a through-hole along Y."""
    lug = cylinder("y", (x, 0.0, z), TOW_EYE_OUTER_DIAMETER,
                   TOW_EYE_THICKNESS)
    return drill(
        lug,
        "y",
        [(x, 0.0, z)],
        TOW_EYE_INNER_DIAMETER,
        TOW_EYE_THICKNESS + 2.0,
    )


def _part(
    identifier: str,
    name: str,
    solid: cq.Workplane,
    process: str,
    *,
    material: str = "steel",
    thickness: float | None = None,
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
        note=note,
        touches=touches,
    )


def parts() -> list[Part]:
    result: list[Part] = []

    # Flat skid plate and separately fabricated upward-sloping end plates.
    result.append(_part(
        "skid_flat",
        "Central steel skid plate",
        box(
            -SKID_FLAT_END, SKID_FLAT_END,
            -SKID_HALF_WIDTH, SKID_HALF_WIDTH,
            SKID_BOTTOM, SKID_BOTTOM + SKID_THICKNESS,
        ),
        "sheet",
        thickness=SKID_THICKNESS,
        note="3 mm steel; bottom at the frozen tunnel underside.",
        touches=("tunnel",),
    ))

    front_ramp = _sheet_polygon_xz(
        [
            (SKID_FLAT_END, SKID_BOTTOM),
            (SKID_END, SKID_BOTTOM + SKID_RISE),
            (SKID_END, SKID_BOTTOM + SKID_RISE + SKID_THICKNESS),
            (SKID_FLAT_END, SKID_BOTTOM + SKID_THICKNESS),
        ],
        -SKID_HALF_WIDTH,
        2.0 * SKID_HALF_WIDTH,
    )

    rear_ramp = _sheet_polygon_xz(
        [
            (-SKID_END, SKID_BOTTOM + SKID_RISE),
            (-SKID_FLAT_END, SKID_BOTTOM),
            (-SKID_FLAT_END, SKID_BOTTOM + SKID_THICKNESS),
            (-SKID_END, SKID_BOTTOM + SKID_RISE + SKID_THICKNESS),
        ],
        -SKID_HALF_WIDTH,
        2.0 * SKID_HALF_WIDTH,
    )

    result.extend([
        _part(
            "skid_front_ramp",
            "Front sloped skid",
            front_ramp,
            "sheet",
            thickness=SKID_THICKNESS,
            touches=("tunnel", "covers_skid_flat"),
        ),
        _part(
            "skid_rear_ramp",
            "Rear sloped skid",
            rear_ramp,
            "sheet",
            thickness=SKID_THICKNESS,
            touches=("tunnel", "covers_skid_flat"),
        ),
    ])

    # Side panels terminate before the battery pods and pivot towers.
    # The shaft clearance is represented by open end notches.
    side_segments = (
        ("front", 151.0, SIDE_X_END),
        ("rear", -SIDE_X_END, -151.0),
    )

    for side, y0 in (
        ("left", SIDE_INNER_Y),
        ("right", -SIDE_OUTER_Y),
    ):
        for position, x0, x1 in side_segments:
            panel = box(
                x0, x1,
                y0, y0 + SIDE_THICKNESS,
                SIDE_BOTTOM, SIDE_TOP,
            )

            # Shaft access and service clearance at the inner edge.
            shaft_x = 151.0 if position == "front" else -151.0
            clearance = cylinder(
                "y",
                (shaft_x, y0 + SIDE_THICKNESS / 2.0, 0.0),
                52.0,
                SIDE_THICKNESS + 4.0,
            )
            panel = panel.cut(clearance)

            result.append(_part(
                f"side_{side}_{position}",
                f"{side.title()} {position} tunnel side cover",
                panel,
                "sheet",
                thickness=SIDE_THICKNESS,
                note="Removable 1.5 mm panel with open shaft-access notch.",
                touches=("tunnel",),
            ))

    # Thin top skin sits beneath the 5 mm payload deck.
    # It remains within the tunnel and does not intersect the deck plate.
    top = box(
        -TOP_HALF_X, TOP_HALF_X,
        -TOP_HALF_Y, TOP_HALF_Y,
        TOP_Z, TOP_Z + TOP_THICKNESS,
    )

    # Service opening for cable routing and access to spring lanes.
    top = top.cut(box(
        -105.0, 105.0,
        -42.0, 42.0,
        TOP_Z - 1.0, TOP_Z + TOP_THICKNESS + 1.0,
    ))

    result.append(_part(
        "top",
        "Tunnel top service cover",
        top,
        "sheet",
        thickness=TOP_THICKNESS,
        note="Removable cover below payload deck; central service opening.",
        touches=("tunnel",),
    ))

    # Spring-lane guards are narrow overhead strips, avoiding the moving
    # coilovers, sliders, actuators and their complete swept envelopes.
    for lane, z in (
        ("front", GUARD_FRONT_Z),
        ("rear", GUARD_REAR_Z),
    ):
        for side, y0 in (
            ("left", GUARD_Y),
            ("right", -GUARD_Y - GUARD_WIDTH),
        ):
            guard = box(
                GUARD_X0, GUARD_X1,
                y0, y0 + GUARD_WIDTH,
                z, z + GUARD_THICKNESS,
            )
            result.append(_part(
                f"spring_guard_{lane}_{side}",
                f"{lane.title()} spring lane {side} finger guard",
                guard,
                "sheet",
                thickness=GUARD_THICKNESS,
                note=(
                    "Overhead finger guard; final moving-envelope clearance "
                    "requires assembly-level validation."
                ),
                touches=("tunnel",),
            ))

    # Crosswise hollow bumper tubes. The bumper centreline is outside the
    # tunnel's longitudinal envelope, at a low protective height.
    for end, sign in (("front", 1.0), ("rear", -1.0)):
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
            f"{end.title()} 25 mm tubular bumper",
            bumper,
            "tube",
            thickness=BUMPER_WALL,
            note="25 mm OD x 2 mm wall steel tube.",
            touches=("bumper_mounts",),
        ))

        # The lug is drawn separately so its material and through-hole
        # remain inspectable. A 5 kN rating is a design requirement,
        # not a demonstrated structural certification.
        eye = _tow_eye(x + sign * 27.0, BUMPER_Z)

        result.append(_part(
            f"tow_eye_{end}",
            f"{end.title()} towing eye",
            eye,
            "laser",
            thickness=TOW_EYE_THICKNESS,
            note=(
                f"Required towing rating {TOW_EYE_RATING_N:.0f} N; "
                "weld, mounting and load-path verification outstanding."
            ),
            touches=(f"covers_bumper_{end}",),
        ))

    # Front lighting module is an envelope, with the optical face forward.
    light = box(
        BUMPER_X - LIGHT_BAR_DEPTH / 2.0,
        BUMPER_X + LIGHT_BAR_DEPTH / 2.0,
        -LIGHT_BAR_LENGTH / 2.0,
        LIGHT_BAR_LENGTH / 2.0,
        BUMPER_Z + 25.0,
        BUMPER_Z + 25.0 + LIGHT_BAR_HEIGHT,
    )

    result.append(Part(
        id="covers_front_light_bar",
        name="Front LED light bar",
        group="body",
        solid=light,
        process="bought",
        material="aluminium",
        mass=0.35,
        note="Simplified 220 x 18 x 18 mm purchased lighting envelope.",
        touches=("bumper_mounts",),
    ))

    # Small fixed mud guards. They are outside the steering-axis
    # kept-free cylinders in plan view.
    for end, sx in (("front", 1.0), ("rear", -1.0)):
        for side, sy in (("left", 1.0), ("right", -1.0)):
            xa, xb = (
                (MUD_X0, MUD_X1)
                if sx > 0
                else (-MUD_X1, -MUD_X0)
            )
            ya, yb = (
                (MUD_Y0, MUD_Y1)
                if sy > 0
                else (-MUD_Y1, -MUD_Y0)
            )

            mud = box(xa, xb, ya, yb, MUD_Z0, MUD_Z1)

            result.append(_part(
                f"mudguard_{end}_{side}",
                f"{end.title()} {side} mud guard",
                mud,
                "sheet",
                material="aluminium",
                thickness=MUD_THICKNESS,
                note=(
                    "Small fixed splash deflector; outside the specified "
                    "steering keep-free cylinder in plan."
                ),
                touches=("mudguard_mounts",),
            ))

    return result


def _bbox(part: Part) -> tuple[float, float, float, float, float, float]:
    bb = part.solid.val().BoundingBox()
    return (bb.xmin, bb.xmax, bb.ymin, bb.ymax, bb.zmin, bb.zmax)


def _overlap_volume(a: cq.Workplane, b: cq.Workplane) -> float:
    return a.intersect(b).val().Volume()


def _inside(
    part: Part,
    bounds: tuple[float, float, float, float, float, float],
) -> bool:
    actual = _bbox(part)
    return all(
        actual[i] >= bounds[i] - EPS if i % 2 == 0
        else actual[i] <= bounds[i] + EPS
        for i in range(6)
    )


def _validate() -> None:
    built = parts()
    ids: set[str] = set()

    for part in built:
        assert part.id.startswith("covers_"), part.id
        assert part.id not in ids, f"Duplicate part id: {part.id}"
        ids.add(part.id)

        assert part.group == "body", part.id
        assert part.solid is not None, part.id

        solids = part.solid.solids().vals()
        assert len(solids) == 1, (
            f"{part.id}: expected one solid, got {len(solids)}"
        )

        solid = solids[0]
        assert solid.isValid(), f"{part.id}: invalid CAD solid"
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

    by_id = {part.id: part for part in built}

    # Frozen tunnel envelope for the skid and tunnel covers.
    for identifier in (
        "covers_skid_flat",
        "covers_skid_front_ramp",
        "covers_skid_rear_ramp",
        "covers_top",
    ):
        assert _inside(
            by_id[identifier],
            (
                -TUNNEL_HALF_LENGTH, TUNNEL_HALF_LENGTH,
                -TUNNEL_CENTRE_HALF_WIDTH,
                TUNNEL_CENTRE_HALF_WIDTH,
                TUNNEL_Z_MIN, TUNNEL_Z_MAX,
            ),
        ), f"{identifier}: outside tunnel envelope"

    # Side panels must remain inside the narrow tunnel end envelope.
    for part in built:
        if part.id.startswith("covers_side_"):
            x0, x1, y0, y1, z0, z1 = _bbox(part)
            assert x0 >= -TUNNEL_HALF_LENGTH - EPS
            assert x1 <= TUNNEL_HALF_LENGTH + EPS
            assert max(abs(y0), abs(y1)) <= TUNNEL_END_HALF_WIDTH + EPS
            assert z0 >= TUNNEL_Z_MIN - EPS
            assert z1 <= TUNNEL_Z_MAX + EPS

    # Battery pods are strictly separate from the tunnel covers.
    battery_left = box(
        -BATTERY_X_LIMIT, BATTERY_X_LIMIT,
        BATTERY_Y_MIN, BATTERY_Y_MAX,
        BATTERY_Z_MIN, BATTERY_Z_MAX,
    )
    battery_right = box(
        -BATTERY_X_LIMIT, BATTERY_X_LIMIT,
        -BATTERY_Y_MAX, -BATTERY_Y_MIN,
        BATTERY_Z_MIN, BATTERY_Z_MAX,
    )

    # Electronics envelope is intentionally treated as an occupied volume.
    electronics = box(
        ELECTRONICS_X0, ELECTRONICS_X1,
        -ELECTRONICS_Y_LIMIT, ELECTRONICS_Y_LIMIT,
        ELECTRONICS_Z0, ELECTRONICS_Z1,
    )

    # Pivot tower envelopes.
    pivot_left = box(
        -PIVOT_X_LIMIT, PIVOT_X_LIMIT,
        PIVOT_Y0, PIVOT_Y1,
        PIVOT_Z0, PIVOT_Z1,
    )
    pivot_right = box(
        -PIVOT_X_LIMIT, PIVOT_X_LIMIT,
        -PIVOT_Y1, -PIVOT_Y0,
        PIVOT_Z0, PIVOT_Z1,
    )

    # Payload deck occupies the top 5 mm of its declared envelope.
    deck = box(
        -DECK_HALF_X, DECK_HALF_X,
        -DECK_HALF_Y, DECK_HALF_Y,
        DECK_TOP - DECK_PLATE_THICKNESS,
        DECK_TOP,
    )

    protected = (
        ("battery_left", battery_left),
        ("battery_right", battery_right),
        ("electronics", electronics),
        ("pivot_left", pivot_left),
        ("pivot_right", pivot_right),
        ("payload_deck", deck),
    )

    for part in built:
        for name, obstacle in protected:
            volume = _overlap_volume(part.solid, obstacle)
            assert volume <= EPS, (
                f"{part.id} intersects {name}: {volume:.3f} mm^3"
            )

    # The steering kept-free regions are swept conservatively over the
    # entire frozen X interval, for both sides and both ends.
    # A fixed mudguard must remain outside these regions.
    for part in built:
        if not part.id.startswith("covers_mudguard_"):
            continue

        x0, x1, y0, y1, _, _ = _bbox(part)

        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                cx0 = sx * STEERING_X_MIN
                cx1 = sx * STEERING_X_MAX
                cy = sy * 340.0

                nearest_x = max(
                    min(cx0, cx1) - x1,
                    0.0,
                    x0 - max(cx0, cx1),
                )
                nearest_y = max(
                    y0 - cy,
                    0.0,
                    cy - y1,
                )
                distance = math.hypot(nearest_x, nearest_y)

                assert distance >= STEERING_KEEP_RADIUS - EPS, (
                    f"{part.id}: enters steering keep-free cylinder "
                    f"at ({cx0:.0f}..{cx1:.0f}, {cy:.0f})"
                )

    # No unapproved positive-volume intersections among independently
    # modelled covers. Intended touching is permitted at zero volume.
    for i, first in enumerate(built):
        for second in built[i + 1:]:
            if (
                second.id in first.touches
                or first.id in second.touches
            ):
                continue

            volume = _overlap_volume(first.solid, second.solid)
            assert volume <= EPS, (
                f"Unexpected collision: {first.id} / {second.id}: "
                f"{volume:.3f} mm^3"
            )

    print(f"Validated {len(built)} covers parts.")
    print(f"Total covers mass: {sum(p.kg for p in built):.3f} kg")
    print(
        "Note: towing-eye 5 kN structural rating and dynamic clearances "
        "require physical/assembly-level verification."
    )


if __name__ == "__main__":
    _validate()
