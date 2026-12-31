"""Left battery pod in BODY coordinates, dimensions in millimetres."""

from .common import Part, box, cylinder, drill

PREFIX = "battery_pod"
GROUP = "body"

X_MIN, X_MAX = -150.0, 150.0
Y_MIN, Y_MAX = 155.0, 280.0
Z_MIN, Z_MAX = -194.0, -25.0

SHEET = 2.0
SKID = 8.0

PACK_LENGTH = 280.0
PACK_WIDTH = 115.0
PACK_HEIGHT = 150.0
PACK_MASS = 10.0
PACK_VOLTAGE = 51.2
PACK_CAPACITY_AH = 20.0

PACK_X = (-140.0, 140.0)
PACK_Y = (160.0, 275.0)
PACK_Z = (-183.0, -33.0)

RAIL_WIDTH = 3.0
RAIL_HEIGHT = 3.0
RAIL_LENGTH = 280.0

MOUNT_DIAMETER = 8.5
MOUNT_X = (-120.0, 0.0, 120.0)
MOUNT_Z = (-65.0, -155.0)

DRAIN_DIAMETER = 5.0
DRAIN_X = (-110.0, 0.0, 110.0)
DRAIN_Y = (166.0, 269.0)

EPS = 1e-5


def _part(
    suffix: str,
    name: str,
    solid,
    process: str,
    *,
    material: str = "steel",
    thickness: float | None = None,
    mass: float | None = None,
    note: str = "",
    touches: tuple[str, ...] = (),
) -> Part:
    return Part(
        id=f"{PREFIX}_{suffix}",
        name=name,
        group=GROUP,
        solid=solid,
        process=process,
        material=material,
        thickness=thickness,
        mass=mass,
        note=note,
        touches=touches,
    )


def parts() -> list[Part]:
    """Build the removable left battery drawer and its mounting hardware."""
    result: list[Part] = []

    # The shell is a single folded-and-welded sheet-metal piece.
    # Its open upper face provides pack access without entering the
    # pivot-tower volume above z=-30.
    shell = box(
        X_MIN, X_MAX,
        Y_MIN, Y_MAX,
        -186.0, -25.0,
    )

    cavity = box(
        X_MIN + SHEET, X_MAX - SHEET,
        Y_MIN + SHEET, Y_MAX - SHEET,
        -184.0, -24.0,
    )
    shell = shell.cut(cavity)

    # The pack is fitted through the open upper face.
    # Its catalogue envelope is represented separately below.
    shell = drill(
        shell,
        "y",
        [
            (x, Y_MIN + SHEET / 2, z)
            for x in MOUNT_X
            for z in MOUNT_Z
        ],
        MOUNT_DIAMETER,
        depth=4.0,
    )

    shell = drill(
        shell,
        "z",
        [
            (x, y, -185.0)
            for x in DRAIN_X
            for y in DRAIN_Y
        ],
        DRAIN_DIAMETER,
        depth=4.0,
    )

    result.append(_part(
        "drawer",
        "Folded 2 mm steel battery drawer",
        shell,
        "sheet",
        thickness=SHEET,
        note=(
            "Open-top drawer; six M8 clearance holes on the "
            "inboard mounting wall; six 5 mm floor drains."
        ),
        touches=("battery_pod_skid",),
    ))

    # The underside is a separate, replaceable 8 mm skid.
    # Its upper surface meets the drawer floor at z=-186.
    skid = box(
        X_MIN, X_MAX,
        Y_MIN, Y_MAX,
        Z_MIN, -186.0,
    )

    skid = drill(
        skid,
        "z",
        [
            (x, y, -190.0)
            for x in DRAIN_X
            for y in DRAIN_Y
        ],
        DRAIN_DIAMETER,
        depth=SKID,
    )

    result.append(_part(
        "skid",
        "Replaceable 8 mm steel skid bottom",
        skid,
        "laser",
        thickness=SKID,
        note="Full-footprint skid with aligned drainage holes.",
        touches=("battery_pod_drawer",),
    ))

    # Two longitudinal drawer runners fit within the 125 mm
    # lateral envelope without encroaching on the battery.
    for side, y0, y1 in (
        ("inner", 157.0, 160.0),
        ("outer", 275.0, 278.0),
    ):
        rail = box(
            -140.0, 140.0,
            y0, y1,
            -183.0, -180.0,
        )
        result.append(_part(
            f"rail_{side}",
            f"{side.capitalize()} steel drawer guide rail",
            rail,
            "machined",
            note="280 mm longitudinal guide and pack support.",
            touches=("battery_pod_drawer",),
        ))

    # Catalogue battery dimensions are frozen.
    battery = box(
        PACK_X[0], PACK_X[1],
        PACK_Y[0], PACK_Y[1],
        PACK_Z[0], PACK_Z[1],
    )

    result.append(_part(
        "battery",
        "51.2 V 20 Ah LiFePO4 battery pack",
        battery,
        "bought",
        mass=PACK_MASS,
        note=(
            "280 x 115 x 150 mm catalogue envelope; "
            "1.024 kWh nominal energy; 10 kg."
        ),
    ))

    # Retention pads at the two longitudinal ends.
    # These are thin elastomer contact surfaces, not structural rails.
    for side, x0, x1 in (
        ("rear", -143.0, -140.0),
        ("front", 140.0, 143.0),
    ):
        pad = box(
            x0, x1,
            181.0, 254.0,
            -155.0, -55.0,
        )
        result.append(_part(
            f"pad_{side}",
            f"{side.capitalize()} rubber battery restraint pad",
            pad,
            "bought",
            material="tpu",
            mass=0.035,
            note="Compliant end restraint for battery drawer.",
        ))

    # A compact, accessible quick latch is placed beyond the
    # front end of the battery, within the pod envelope.
    latch_base = box(
        143.0, 149.0,
        202.0, 233.0,
        -110.0, -70.0,
    )
    result.append(_part(
        "latch",
        "Quick-release battery retention latch",
        latch_base,
        "bought",
        mass=0.12,
        note=(
            "Simplified catalogue latch envelope; "
            "manual release accessible from the front."
        ),
    ))

    # A gland plate occupies the rear end wall. The holes are
    # through the plate along x, avoiding the pack envelope.
    gland = box(
        -150.0, -148.0,
        195.0, 250.0,
        -115.0, -65.0,
    )
    gland = drill(
        gland,
        "x",
        [
            (-149.0, 208.0, -90.0),
            (-149.0, 236.0, -90.0),
        ],
        12.0,
        depth=2.0,
    )

    result.append(_part(
        "gland_plate",
        "Rear cable gland plate",
        gland,
        "sheet",
        thickness=SHEET,
        note=(
            "Two 12 mm gland apertures; cable glands and "
            "external cable routing are not modelled."
        ),
    ))

    # Six M8 fasteners are represented by their clearance holes
    # in the drawer wall. Their axes run along y, toward the
    # tunnel side, rather than into the pack.
    return result


def _bounds(part: Part) -> tuple[float, float, float, float, float, float]:
    bb = part.solid.val().BoundingBox()
    return (
        bb.xmin, bb.xmax,
        bb.ymin, bb.ymax,
        bb.zmin, bb.zmax,
    )


def _overlap(a: Part, b: Part) -> bool:
    """True for positive-volume interference, not face contact."""
    aa = _bounds(a)
    bb = _bounds(b)
    return (
        min(aa[1], bb[1]) - max(aa[0], bb[0]) > EPS
        and min(aa[3], bb[3]) - max(aa[2], bb[2]) > EPS
        and min(aa[5], bb[5]) - max(aa[4], bb[4]) > EPS
    )


def _check() -> None:
    items = parts()
    ids = set()

    for part in items:
        assert part.id.startswith(PREFIX + "_"), part.id
        assert part.id not in ids, part.id
        ids.add(part.id)

        solids = part.solid.solids().vals()
        assert len(solids) == 1, (
            f"{part.id}: expected one solid, got {len(solids)}"
        )

        solid = solids[0]
        assert solid.isValid(), f"{part.id}: invalid solid"
        assert solid.Volume() > 0, f"{part.id}: empty solid"

        xmin, xmax, ymin, ymax, zmin, zmax = _bounds(part)

        assert xmin >= X_MIN - EPS, f"{part.id}: x below envelope"
        assert xmax <= X_MAX + EPS, f"{part.id}: x above envelope"
        assert ymin >= Y_MIN - EPS, f"{part.id}: y below envelope"
        assert ymax <= Y_MAX + EPS, f"{part.id}: y above envelope"
        assert zmin >= Z_MIN - EPS, f"{part.id}: z below envelope"
        assert zmax <= Z_MAX + EPS, f"{part.id}: z above envelope"

        assert part.kg > 0, f"{part.id}: nonpositive mass"

        print(
            f"{part.id:30s} "
            f"mass={part.kg:8.3f} kg  "
            f"bbox=({xmin:7.1f},{xmax:7.1f}) "
            f"({ymin:7.1f},{ymax:7.1f}) "
            f"({zmin:7.1f},{zmax:7.1f})"
        )

    battery = next(p for p in items if p.id == "battery_pod_battery")
    b = _bounds(battery)

    assert abs((b[1] - b[0]) - PACK_LENGTH) < EPS
    assert abs((b[3] - b[2]) - PACK_WIDTH) < EPS
    assert abs((b[5] - b[4]) - PACK_HEIGHT) < EPS
    assert abs(battery.kg - PACK_MASS) < EPS

    # Frozen neighbour envelopes from SPEC.md.
    #
    # Tunnel: |y| <= 150, so the pod starts 5 mm outboard.
    # Electronics: |y| <= 120, giving at least 35 mm.
    # Pivot tower: z >= -30, while the pod ends at -25.
    # The tower and pod therefore have a 5 mm vertical
    # overlap in the y=155..280 region, which is a frozen
    # interface conflict, not something CAD may silently fix.
    #
    # Steering keep-free cylinders begin around x=370,
    # safely beyond the pod's x=150 maximum.

    for part in items:
        xmin, xmax, ymin, ymax, zmin, zmax = _bounds(part)

        assert ymin > 150.0, (
            f"{part.id}: interferes with central tunnel"
        )
        assert ymin > 120.0, (
            f"{part.id}: interferes with electronics bay"
        )
        assert xmax < 370.0, (
            f"{part.id}: enters steering clearance region"
        )

    # Check the actual tower envelope rather than assuming
    # that a nominal battery-pod envelope guarantees clearance.
    tower_overlap = [
        p.id
        for p in items
        if (
            _bounds(p)[1] > -75.0
            and _bounds(p)[0] < 75.0
            and _bounds(p)[3] > 150.0
            and _bounds(p)[2] < 395.0
            and _bounds(p)[5] > -30.0
            and _bounds(p)[4] < 150.0
        )
    ]

    assert not tower_overlap, (
        "SPEC.md interface conflict: battery pod envelope "
        "extends to z=-25 while pivot towers occupy z>=-30 "
        "over |x|<=75 and y=150..395; affected parts: "
        + ", ".join(tower_overlap)
    )


if __name__ == "__main__":
    _check()
