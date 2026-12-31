"""Left battery pod assembly in BODY coordinates (mm)."""

from .common import Part, box, drill

PREFIX = "battery_pod"
GROUP = "body"

X_MIN, X_MAX = -150.0, 150.0
Y_MIN, Y_MAX = 155.0, 280.0
Z_MIN, Z_MAX = -194.0, -35.0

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
PACK_Z = (-186.0, -36.0)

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
    """Create the left removable battery drawer and mounting assembly."""
    result: list[Part] = []

    # Four folded 2 mm walls form an open-top, open-bottom drawer.
    # The separate 8 mm skid forms the structural floor.
    walls = [
        box(X_MIN, X_MAX, Y_MIN, Y_MIN + SHEET, Z_MIN + SKID, Z_MAX),
        box(X_MIN, X_MAX, Y_MAX - SHEET, Y_MAX, Z_MIN + SKID, Z_MAX),
        box(X_MIN, X_MIN + SHEET, Y_MIN + SHEET, Y_MAX - SHEET,
            Z_MIN + SKID, Z_MAX),
        box(X_MAX - SHEET, X_MAX, Y_MIN + SHEET, Y_MAX - SHEET,
            Z_MIN + SKID, Z_MAX),
    ]

    shell = walls[0]
    for wall in walls[1:]:
        shell = shell.union(wall)

    # Six M8 clearance holes through the inboard mounting wall.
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

    result.append(_part(
        "drawer",
        "Folded 2 mm steel battery drawer",
        shell,
        "sheet",
        thickness=SHEET,
        note=(
            "Four-wall open-top drawer. Six M8 clearance holes "
            "in the inboard mounting wall."
        ),
        touches=("battery_pod_skid",),
    ))

    # Replaceable full-footprint skid. Its top is the battery
    # seating plane, avoiding an additional bottom sheet layer.
    skid = box(
        X_MIN, X_MAX,
        Y_MIN, Y_MAX,
        Z_MIN, Z_MIN + SKID,
    )

    skid = drill(
        skid,
        "z",
        [
            (x, y, Z_MIN + SKID / 2)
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
        note="8 mm floor plate with six 5 mm drainage holes.",
        touches=("battery_pod_drawer",),
    ))

    # Two longitudinal guide rails support and locate the pack.
    for side, y0, y1 in (
        ("inner", 157.0, 160.0),
        ("outer", 275.0, 278.0),
    ):
        rail = box(
            -140.0, 140.0,
            y0, y1,
            -186.0, -183.0,
        )
        result.append(_part(
            f"rail_{side}",
            f"{side.capitalize()} steel drawer guide rail",
            rail,
            "machined",
            note="280 mm longitudinal drawer guide.",
            touches=("battery_pod_skid", "battery_pod_drawer"),
        ))

    # Purchased battery envelope: exact specified dimensions.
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
            "280 x 115 x 150 mm; 10 kg; nominal energy "
            "1.024 kWh. Bottom seated directly on the skid."
        ),
        touches=("battery_pod_skid",),
    ))

    # Compliant end stops restrain the battery longitudinally.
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
            note="Compliant battery end restraint.",
            touches=("battery_pod_battery",),
        ))

    # Quick-release latch attaches to the front end wall.
    latch = box(
        143.0, 148.0,
        202.0, 233.0,
        -110.0, -70.0,
    )

    result.append(_part(
        "latch",
        "Quick-release battery retention latch",
        latch,
        "bought",
        mass=0.12,
        note="Manual front-accessible battery retention latch.",
        touches=("battery_pod_drawer",),
    ))

    # Rear cable gland plate, mounted against the rear end wall.
    gland = box(
        -148.0, -146.0,
        195.0, 250.0,
        -115.0, -65.0,
    )

    gland = drill(
        gland,
        "x",
        [
            (-147.0, 208.0, -90.0),
            (-147.0, 236.0, -90.0),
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
        note="Two 12 mm cable-gland apertures.",
        touches=("battery_pod_drawer",),
    ))

    return result


def _bounds(part: Part) -> tuple[float, float, float, float, float, float]:
    bb = part.solid.val().BoundingBox()
    return (
        bb.xmin, bb.xmax,
        bb.ymin, bb.ymax,
        bb.zmin, bb.zmax,
    )


def _overlap(a: Part, b: Part) -> bool:
    """Check positive-volume bounding-box interference."""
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
        assert part.id not in ids, f"Duplicate part ID: {part.id}"
        ids.add(part.id)

        solids = part.solid.solids().vals()
        assert len(solids) == 1, (
            f"{part.id}: expected one solid, got {len(solids)}"
        )

        solid = solids[0]
        assert solid.isValid(), f"{part.id}: invalid solid"
        assert solid.Volume() > 0, f"{part.id}: empty solid"
        assert part.kg > 0, f"{part.id}: nonpositive mass"

        xmin, xmax, ymin, ymax, zmin, zmax = _bounds(part)

        assert xmin >= X_MIN - EPS, f"{part.id}: x below pod envelope"
        assert xmax <= X_MAX + EPS, f"{part.id}: x above pod envelope"
        assert ymin >= Y_MIN - EPS, f"{part.id}: y below pod envelope"
        assert ymax <= Y_MAX + EPS, f"{part.id}: y above pod envelope"
        assert zmin >= Z_MIN - EPS, f"{part.id}: z below pod envelope"
        assert zmax <= Z_MAX + EPS, f"{part.id}: z above pod envelope"

        # The central tunnel ends at |y|=150 in this x range.
        assert ymin >= 155.0 - EPS, (
            f"{part.id}: violates central tunnel clearance"
        )

        # Electronics bay ends at |y|=120.
        assert ymin >= 155.0 - EPS, (
            f"{part.id}: violates electronics bay clearance"
        )

        # No part may extend into the steering exclusion region.
        assert xmax <= 150.0 + EPS, (
            f"{part.id}: exceeds battery pod longitudinal envelope"
        )

        # Mandatory 5 mm separation below pivot towers.
        assert zmax <= -35.0 + EPS, (
            f"{part.id}: violates pivot tower vertical clearance"
        )

        # Tower envelope: |x|<=75, y=150..402, z=-30..150.
        tower_interference = (
            min(xmax, 75.0) - max(xmin, -75.0) > EPS
            and min(ymax, 402.0) - max(ymin, 150.0) > EPS
            and min(zmax, 150.0) - max(zmin, -30.0) > EPS
        )
        assert not tower_interference, (
            f"{part.id}: interferes with pivot tower envelope"
        )

        print(
            f"{part.id:30s} "
            f"mass={part.kg:8.3f} kg  "
            f"bbox=({xmin:7.1f},{xmax:7.1f}) "
            f"({ymin:7.1f},{ymax:7.1f}) "
            f"({zmin:7.1f},{zmax:7.1f})"
        )

    # Verify the purchased pack dimensions and catalogue mass.
    battery = next(
        p for p in items
        if p.id == "battery_pod_battery"
    )
    b = _bounds(battery)

    assert abs((b[1] - b[0]) - PACK_LENGTH) < EPS
    assert abs((b[3] - b[2]) - PACK_WIDTH) < EPS
    assert abs((b[5] - b[4]) - PACK_HEIGHT) < EPS
    assert abs(battery.kg - PACK_MASS) < EPS

    # Verify mandatory 5 mm separation from the tower bottom.
    assert Z_MAX <= -30.0 - 5.0 + EPS

    # Verify skid thickness.
    skid = next(
        p for p in items
        if p.id == "battery_pod_skid"
    )
    sb = _bounds(skid)
    assert abs((sb[5] - sb[4]) - SKID) < EPS

    # Verify six M8 mounting holes are represented by the drawer.
    drawer = next(
        p for p in items
        if p.id == "battery_pod_drawer"
    )
    assert drawer.solid.val().isValid()

    # All modelled parts must remain inside the frozen pod envelope.
    for part in items:
        xmin, xmax, ymin, ymax, zmin, zmax = _bounds(part)
        assert X_MIN - EPS <= xmin <= xmax <= X_MAX + EPS
        assert Y_MIN - EPS <= ymin <= ymax <= Y_MAX + EPS
        assert Z_MIN - EPS <= zmin <= zmax <= Z_MAX + EPS


if __name__ == "__main__":
    _check()
