"""BODY-frame linear actuator, dual-rail guided slider and position sensing."""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill


SLIDER_LOAD_N = 6154.0
SLIDER_ECCENTRICITY_MM = 65.0
SLIDER_DESIGN_MOMENT_NMM = 400000.0
SLIDER_APPLIED_MOMENT_NMM = SLIDER_LOAD_N * SLIDER_ECCENTRICITY_MM

RAIL_MODEL = "HGR15"
BLOCK_MODEL = "HGW15CC"
RAIL_START_X = 95.0
RAIL_END_X = 300.0
RAIL_LENGTH = RAIL_END_X - RAIL_START_X
RAIL_WIDTH = 15.0
RAIL_HEIGHT = 15.0
BLOCK_LENGTH = 39.4
BLOCK_WIDTH = 40.0
BLOCK_HEIGHT = 24.0

FRONT_SLIDER_MIN = 175.0
FRONT_SLIDER_MAX = 278.0
REAR_SLIDER_MIN = 115.0
REAR_SLIDER_MAX = 218.0

SLIDER_TRAVEL = 103.0
ACTUATOR_USED_STROKE = 110.0
ACTUATOR_ORDER_STROKE = 150.0
ACTUATOR_RETRACTED_LENGTH = 300.0
ACTUATOR_BODY_DIAMETER = 64.0
ACTUATOR_ROD_DIAMETER = 20.0
ACTUATOR_VOLTAGE = 48.0
ACTUATOR_PULL_N = 5500.0
ACTUATOR_STATIC_HOLD_N = 9000.0

COILOVER_Y = 40.0
ACTUATOR_Y = 105.0
FRONT_Z = -120.0
REAR_Z = 120.0

PIN_DIAMETER = 10.0
PIN_CLEARANCE = 10.5

RAIL_Y_POSITIONS = (45.0, 100.0)

RAIL_PLATE_WIDTH = 30.0
RAIL_PLATE_THICKNESS = 8.0
RAIL_PLATE_Y_POSITIONS = RAIL_Y_POSITIONS

END_STOP_WIDTH = 8.0
END_STOP_HEIGHT = 30.0
END_STOP_DEPTH = 22.0

SENSOR_LENGTH = 160.0
SENSOR_WIDTH = 10.0
SENSOR_HEIGHT = 8.0
SENSOR_Y = 10.0

TUNNEL_X_LIMIT = 300.0
TUNNEL_Y_LIMIT = 150.0
TUNNEL_NARROW_X = 230.0
TUNNEL_NARROW_Y = 125.0
TUNNEL_Z_MIN = -194.0
TUNNEL_Z_MAX = 165.0

BATTERY_X_MIN = -150.0
BATTERY_X_MAX = 150.0
BATTERY_Y_MIN = 155.0
BATTERY_Y_MAX = 280.0
BATTERY_Z_MIN = -194.0
BATTERY_Z_MAX = -35.0

ELECTRONICS_X_MIN = -290.0
ELECTRONICS_X_MAX = -135.0
ELECTRONICS_Y_LIMIT = 120.0
ELECTRONICS_Z_MIN = -185.0
ELECTRONICS_Z_MAX = -40.0

PIVOT_TOWER_X_LIMIT = 75.0
PIVOT_TOWER_Y_MIN = 150.0
PIVOT_TOWER_Y_MAX = 402.0
PIVOT_TOWER_Z_MIN = -30.0
PIVOT_TOWER_Z_MAX = 150.0

STEERING_KEEP_FREE_X_MIN = 370.0

RAIL_MASS_KG = 0.31
BLOCK_MASS_KG = 0.17
ACTUATOR_MASS_KG = 4.8
SENSOR_MASS_KG = 0.12

RAIL_BOLT_DIAMETER = 4.5
EPS = 1e-6


def _limits(rear: bool) -> tuple[float, float, float]:
    if rear:
        return REAR_SLIDER_MIN, REAR_SLIDER_MAX, REAR_Z
    return FRONT_SLIDER_MIN, FRONT_SLIDER_MAX, FRONT_Z


def _actuator_rear_pin(slider_min: float) -> float:
    return slider_min - ACTUATOR_RETRACTED_LENGTH


def _rail_y(index: int) -> float:
    return RAIL_Y_POSITIONS[index]


def _make_rail(index: int, z: float) -> cq.Workplane:
    y = _rail_y(index)

    return box(
        RAIL_START_X,
        RAIL_END_X,
        y - RAIL_WIDTH / 2,
        y + RAIL_WIDTH / 2,
        z - 18.0,
        z - 3.0,
    )


def _make_rail_plate(index: int, z: float) -> cq.Workplane:
    y = RAIL_PLATE_Y_POSITIONS[index]

    plate = box(
        RAIL_START_X,
        RAIL_END_X,
        y - RAIL_PLATE_WIDTH / 2,
        y + RAIL_PLATE_WIDTH / 2,
        z - 26.0,
        z - 18.0,
    )

    points = [
        (x, y, z - 22.0)
        for x in (105.0, 165.0, 225.0, 285.0)
    ]

    return drill(
        plate,
        "z",
        points,
        RAIL_BOLT_DIAMETER,
        depth=12.0,
    )


def _make_guide_block(
    slider_x: float,
    index: int,
    z: float,
) -> cq.Workplane:
    y = _rail_y(index)

    return box(
        slider_x - BLOCK_LENGTH / 2,
        slider_x + BLOCK_LENGTH / 2,
        y - BLOCK_WIDTH / 2,
        y + BLOCK_WIDTH / 2,
        z - 3.0,
        z + 21.0,
    )


def _make_slider_bridge(
    slider_x: float,
    z: float,
) -> cq.Workplane:
    bridge = box(
        slider_x - 15.0,
        slider_x + 15.0,
        25.0,
        125.0,
        z + 21.0,
        z + 29.0,
    )

    points = [
        (slider_x, y, z + 17.0)
        for y in RAIL_Y_POSITIONS
    ]

    return drill(
        bridge,
        "z",
        points,
        6.5,
        depth=15.0,
    )


def _make_eye(
    slider_x: float,
    y: float,
    z: float,
) -> cq.Workplane:
    eye = cylinder(
        "y",
        (slider_x, y, z),
        24.0,
        12.0,
    )

    return drill(
        eye,
        "y",
        [(slider_x, y, z)],
        PIN_CLEARANCE,
        depth=16.0,
    )


def _make_eye_support(
    slider_x: float,
    y: float,
    z: float,
) -> cq.Workplane:
    return box(
        slider_x - 8.0,
        slider_x + 8.0,
        y - 6.0,
        y + 6.0,
        z + 10.0,
        z + 29.0,
    )


def _make_actuator_body(
    slider_min: float,
    z: float,
) -> cq.Workplane:
    rear_pin_x = _actuator_rear_pin(slider_min)

    body_start = rear_pin_x + 16.0
    body_end = rear_pin_x + 190.0

    return cylinder(
        "x",
        (
            (body_start + body_end) / 2,
            ACTUATOR_Y,
            z,
        ),
        ACTUATOR_BODY_DIAMETER,
        body_end - body_start,
    )


def _make_actuator_rod(
    slider_x: float,
    slider_min: float,
    z: float,
) -> cq.Workplane:
    rear_pin_x = _actuator_rear_pin(slider_min)

    rod_start = rear_pin_x + 190.0
    rod_end = slider_x - 12.0

    if rod_end <= rod_start:
        raise ValueError("Actuator rod has non-positive length")

    return cylinder(
        "x",
        (
            (rod_start + rod_end) / 2,
            ACTUATOR_Y,
            z,
        ),
        ACTUATOR_ROD_DIAMETER,
        rod_end - rod_start,
    )


def _make_fixed_eye(
    slider_min: float,
    z: float,
) -> cq.Workplane:
    rear_pin_x = _actuator_rear_pin(slider_min)

    return drill(
        cylinder(
            "y",
            (rear_pin_x, ACTUATOR_Y, z),
            24.0,
            12.0,
        ),
        "y",
        [(rear_pin_x, ACTUATOR_Y, z)],
        PIN_CLEARANCE,
        depth=16.0,
    )


def _make_end_stop(
    x: float,
    z: float,
) -> cq.Workplane:
    stop = box(
        x - END_STOP_WIDTH / 2,
        x + END_STOP_WIDTH / 2,
        RAIL_Y_POSITIONS[0] - 11.0,
        RAIL_Y_POSITIONS[1] + 11.0,
        z - 3.0,
        z + END_STOP_HEIGHT - 3.0,
    )

    return drill(
        stop,
        "z",
        [(x, 72.5, z + 12.0)],
        5.5,
        depth=35.0,
    )


def _make_position_sensor(
    slider_min: float,
    z: float,
) -> cq.Workplane:
    lane_offset = slider_min - FRONT_SLIDER_MIN
    x0 = RAIL_END_X - SENSOR_LENGTH + lane_offset

    return box(
        x0,
        x0 + SENSOR_LENGTH,
        SENSOR_Y,
        SENSOR_Y + SENSOR_WIDTH,
        z - SENSOR_HEIGHT / 2,
        z + SENSOR_HEIGHT / 2,
    )


def _make_sensor_target(
    slider_x: float,
    z: float,
) -> cq.Workplane:
    return box(
        slider_x - 5.0,
        slider_x + 5.0,
        SENSOR_Y + SENSOR_WIDTH,
        SENSOR_Y + SENSOR_WIDTH + 5.0,
        z - 5.0,
        z + 5.0,
    )


def parts(slider_x: float, rear: bool = False) -> list[Part]:
    """Build the front-left actuator lane in BODY coordinates."""

    slider_min, slider_max, z = _limits(rear)

    if not math.isfinite(slider_x):
        raise ValueError("slider_x must be finite")

    if not slider_min <= slider_x <= slider_max:
        raise ValueError(
            f"slider_x={slider_x} outside "
            f"[{slider_min}, {slider_max}]"
        )

    if slider_max - slider_min > ACTUATOR_USED_STROKE:
        raise ValueError("Slider travel exceeds actuator working stroke")

    lane = "rear" if rear else "front"
    prefix = f"actuator_{lane}"

    if RAIL_START_X < -TUNNEL_X_LIMIT or RAIL_END_X > TUNNEL_X_LIMIT:
        raise ValueError("Rail exceeds tunnel longitudinal envelope")

    if slider_min - BLOCK_LENGTH / 2 < RAIL_START_X:
        raise ValueError("Guide block exceeds rail at minimum travel")

    if slider_max + BLOCK_LENGTH / 2 > RAIL_END_X:
        raise ValueError("Guide block exceeds rail at maximum travel")

    if RAIL_END_X - RAIL_START_X != RAIL_LENGTH:
        raise ValueError("Rail length does not match its endpoints")

    result = []

    for index in range(2):
        result.append(
            Part(
                id=f"{prefix}_rail_plate_{index}",
                name=f"HGR15 rail mounting plate {index}",
                group="body",
                solid=_make_rail_plate(index, z),
                process="laser",
                thickness=RAIL_PLATE_THICKNESS,
                note="Steel mounting plate with M4 clearance holes.",
                touches=(f"{prefix}_rail_{index}",),
            )
        )

        result.append(
            Part(
                id=f"{prefix}_rail_{index}",
                name=f"HGR15 linear guide rail, {RAIL_LENGTH:.0f} mm",
                group="body",
                solid=_make_rail(index, z),
                process="bought",
                mass=RAIL_MASS_KG,
                length=RAIL_LENGTH,
                note="Purchased HGR15 rail envelope; cut length requires supplier confirmation.",
                touches=(
                    f"{prefix}_rail_plate_{index}",
                    f"{prefix}_guide_block_{index}",
                ),
            )
        )

        result.append(
            Part(
                id=f"{prefix}_guide_block_{index}",
                name="HGW15CC compact long-flange guide block",
                group="slider",
                solid=_make_guide_block(slider_x, index, z),
                process="bought",
                mass=BLOCK_MASS_KG,
                note=(
                    "Dual-rail guided slider. Assembly design "
                    "moment requirement: 400000 Nmm. "
                    "Catalogue static and dynamic moment "
                    "ratings, bolt capacity and fatigue life "
                    "require supplier verification."
                ),
                touches=(
                    f"{prefix}_rail_{index}",
                    f"{prefix}_slider_bridge",
                ),
            )
        )

    result.extend([
        Part(
            id=f"{prefix}_slider_bridge",
            name="Dual-rail slider bridge plate",
            group="slider",
            solid=_make_slider_bridge(slider_x, z),
            process="laser",
            thickness=8.0,
            note="Connects both guide blocks and both pin-eye supports.",
            touches=(
                f"{prefix}_guide_block_0",
                f"{prefix}_guide_block_1",
                f"{prefix}_coilover_eye_support",
                f"{prefix}_rod_eye_support",
            ),
        ),
        Part(
            id=f"{prefix}_coilover_eye_support",
            name="Coilover eye support",
            group="slider",
            solid=_make_eye_support(slider_x, COILOVER_Y, z),
            process="machined",
            touches=(
                f"{prefix}_slider_bridge",
                f"{prefix}_coilover_eye",
            ),
        ),
        Part(
            id=f"{prefix}_coilover_eye",
            name="Coilover M10 pin eye",
            group="slider",
            solid=_make_eye(slider_x, COILOVER_Y, z),
            process="machined",
            note="M10 transverse pin; shock centre line y=40.",
            touches=(f"{prefix}_coilover_eye_support",),
        ),
        Part(
            id=f"{prefix}_rod_eye_support",
            name="Actuator rod eye support",
            group="slider",
            solid=_make_eye_support(slider_x, ACTUATOR_Y, z),
            process="machined",
            touches=(
                f"{prefix}_slider_bridge",
                f"{prefix}_rod_eye",
            ),
        ),
        Part(
            id=f"{prefix}_rod_eye",
            name="Actuator rod M10 pin eye",
            group="slider",
            solid=_make_eye(slider_x, ACTUATOR_Y, z),
            process="machined",
            note="M10 transverse pin; actuator centre line y=105.",
            touches=(
                f"{prefix}_rod_eye_support",
                f"{prefix}_actuator_rod",
            ),
        ),
        Part(
            id=f"{prefix}_actuator_body",
            name="48 V self-locking linear actuator body",
            group="body",
            solid=_make_actuator_body(slider_min, z),
            process="bought",
            mass=ACTUATOR_MASS_KG,
            note=(
                "48 V; minimum 5.5 kN working pull; "
                "minimum 9 kN static holding; "
                "150 mm ordered stroke; 110 mm maximum working "
                "stroke; 300 mm retracted pin-to-pin; "
                "encoder; body diameter <=64 mm. "
                "Mass provisional pending supplier selection."
            ),
            touches=(
                f"{prefix}_fixed_eye",
                f"{prefix}_actuator_rod",
            ),
        ),
        Part(
            id=f"{prefix}_actuator_rod",
            name="Linear actuator extending rod",
            group="slider",
            solid=_make_actuator_rod(slider_x, slider_min, z),
            process="bought",
            mass=0.35,
            note="20 mm simplified telescoping rod envelope.",
            touches=(
                f"{prefix}_actuator_body",
                f"{prefix}_rod_eye",
            ),
        ),
        Part(
            id=f"{prefix}_fixed_eye",
            name="Fixed actuator rear mounting eye",
            group="body",
            solid=_make_fixed_eye(slider_min, z),
            process="machined",
            note=(
                "Rear actuator pin at slider_min_x - 300; "
                "M10 transverse pin."
            ),
            touches=(f"{prefix}_actuator_body",),
        ),
        Part(
            id=f"{prefix}_minimum_stop",
            name="Slider minimum-travel mechanical stop",
            group="body",
            solid=_make_end_stop(
                slider_min - BLOCK_LENGTH / 2 - 1.0,
                z,
            ),
            process="machined",
            touches=(
                f"{prefix}_rail_plate_0",
                f"{prefix}_rail_plate_1",
            ),
        ),
        Part(
            id=f"{prefix}_maximum_stop",
            name="Slider maximum-travel mechanical stop",
            group="body",
            solid=_make_end_stop(
                RAIL_END_X - END_STOP_WIDTH / 2,
                z,
            ),
            process="machined",
            touches=(
                f"{prefix}_rail_plate_0",
                f"{prefix}_rail_plate_1",
            ),
        ),
        Part(
            id=f"{prefix}_position_sensor",
            name="Absolute linear slider position sensor",
            group="body",
            solid=_make_position_sensor(slider_min, z),
            process="bought",
            mass=SENSOR_MASS_KG,
            note="160 mm sensor mounted clear of actuator and guide rails.",
            touches=(f"{prefix}_sensor_target",),
        ),
        Part(
            id=f"{prefix}_sensor_target",
            name="Slider position sensor target",
            group="slider",
            solid=_make_sensor_target(slider_x, z),
            process="machined",
            touches=(f"{prefix}_position_sensor",),
        ),
    ])

    return result


def _bbox(part: Part) -> cq.BoundBox:
    return part.solid.val().BoundingBox()


def _overlaps(
    bb: cq.BoundBox,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    zmin: float,
    zmax: float,
) -> bool:
    return (
        bb.xmin < xmax - EPS
        and bb.xmax > xmin + EPS
        and bb.ymin < ymax - EPS
        and bb.ymax > ymin + EPS
        and bb.zmin < zmax - EPS
        and bb.zmax > zmin + EPS
    )


def _validate_part(part: Part) -> None:
    solids = part.solid.solids().vals()

    assert len(solids) == 1, (
        f"{part.id}: expected one solid, got {len(solids)}"
    )

    solid = solids[0]

    assert solid.isValid(), f"{part.id}: invalid solid"
    assert solid.Volume() > EPS, f"{part.id}: zero volume"
    assert part.kg > 0.0, f"{part.id}: non-positive mass"


def _validate_envelope(
    components: list[Part],
    rear: bool,
) -> None:
    slider_min, slider_max, _ = _limits(rear)

    for part in components:
        bb = _bbox(part)

        assert bb.xmin >= -TUNNEL_X_LIMIT - EPS, (
            f"{part.id}: extends beyond x=-300"
        )

        assert bb.xmax <= TUNNEL_X_LIMIT + EPS, (
            f"{part.id}: extends beyond x=300"
        )

        assert bb.ymin >= -EPS, (
            f"{part.id}: crosses tunnel centre plane"
        )

        assert bb.ymax <= TUNNEL_Y_LIMIT + EPS, (
            f"{part.id}: exceeds tunnel lateral envelope"
        )

        assert bb.zmin >= TUNNEL_Z_MIN - EPS, (
            f"{part.id}: below tunnel envelope"
        )

        assert bb.zmax <= TUNNEL_Z_MAX + EPS, (
            f"{part.id}: above tunnel envelope"
        )

        if bb.xmin < -TUNNEL_NARROW_X or bb.xmax > TUNNEL_NARROW_X:
            assert bb.ymax <= TUNNEL_NARROW_Y + EPS, (
                f"{part.id}: exceeds stepped tunnel width"
            )

        assert not _overlaps(
            bb,
            BATTERY_X_MIN,
            BATTERY_X_MAX,
            BATTERY_Y_MIN,
            BATTERY_Y_MAX,
            BATTERY_Z_MIN,
            BATTERY_Z_MAX,
        ), f"{part.id}: battery pod conflict"

        assert not _overlaps(
            bb,
            -PIVOT_TOWER_X_LIMIT,
            PIVOT_TOWER_X_LIMIT,
            PIVOT_TOWER_Y_MIN,
            PIVOT_TOWER_Y_MAX,
            PIVOT_TOWER_Z_MIN,
            PIVOT_TOWER_Z_MAX,
        ), f"{part.id}: pivot tower conflict"

        assert bb.xmax < STEERING_KEEP_FREE_X_MIN, (
            f"{part.id}: steering keep-free zone conflict"
        )

        if rear:
            assert not _overlaps(
                bb,
                ELECTRONICS_X_MIN,
                ELECTRONICS_X_MAX,
                -ELECTRONICS_Y_LIMIT,
                ELECTRONICS_Y_LIMIT,
                ELECTRONICS_Z_MIN,
                ELECTRONICS_Z_MAX,
            ), f"{part.id}: electronics bay conflict"

    for index in range(2):
        rail = next(
            p for p in components
            if p.id.endswith(f"_rail_{index}")
        )
        block = next(
            p for p in components
            if p.id.endswith(f"_guide_block_{index}")
        )

        rail_bb = _bbox(rail)
        block_bb = _bbox(block)

        assert block_bb.xmin >= rail_bb.xmin - EPS, (
            f"{block.id}: guide block extends before rail at "
            f"minimum travel; block xmin={block_bb.xmin:.2f}, "
            f"rail xmin={rail_bb.xmin:.2f}"
        )

        assert block_bb.xmax <= rail_bb.xmax + EPS, (
            f"{block.id}: guide block extends beyond rail at "
            f"maximum travel; block xmax={block_bb.xmax:.2f}, "
            f"rail xmax={rail_bb.xmax:.2f}"
        )

    sensor = next(
        p for p in components
        if p.id.endswith("_position_sensor")
    )
    sensor_bb = _bbox(sensor)

    target_min = slider_min - 5.0
    target_max = slider_max + 5.0

    assert sensor_bb.xmin <= target_min, (
        f"{sensor.id}: sensor does not cover minimum slider position"
    )

    assert sensor_bb.xmax >= target_max, (
        f"{sensor.id}: sensor does not cover maximum slider position"
    )

    assert RAIL_LENGTH == RAIL_END_X - RAIL_START_X
    assert SLIDER_TRAVEL == 103.0
    assert abs((slider_max - slider_min) - SLIDER_TRAVEL) < EPS
    assert SLIDER_TRAVEL <= ACTUATOR_USED_STROKE
    assert ACTUATOR_USED_STROKE <= ACTUATOR_ORDER_STROKE

    assert RAIL_START_X >= -TUNNEL_X_LIMIT
    assert RAIL_END_X <= TUNNEL_X_LIMIT

    assert (
        slider_min - BLOCK_LENGTH / 2
        >= RAIL_START_X - EPS
    ), "Rail does not support guide block at minimum slider travel"

    assert (
        slider_max + BLOCK_LENGTH / 2
        <= RAIL_END_X + EPS
    ), "Rail does not support guide block at maximum slider travel"

    rear_pin = _actuator_rear_pin(slider_min)

    assert abs(
        slider_min - rear_pin - ACTUATOR_RETRACTED_LENGTH
    ) < EPS


def _validate_lane_separation(
    front: list[Part],
    rear: list[Part],
) -> None:
    for front_part in front:
        front_bb = _bbox(front_part)

        for rear_part in rear:
            rear_bb = _bbox(rear_part)

            assert not _overlaps(
                front_bb,
                rear_bb.xmin,
                rear_bb.xmax,
                rear_bb.ymin,
                rear_bb.ymax,
                rear_bb.zmin,
                rear_bb.zmax,
            ), (
                f"Front/rear spring lane conflict: "
                f"{front_part.id} / {rear_part.id}"
            )


def _validate_design_requirements() -> None:
    assert SLIDER_APPLIED_MOMENT_NMM >= SLIDER_DESIGN_MOMENT_NMM
    assert ACTUATOR_PULL_N >= 5500.0
    assert ACTUATOR_STATIC_HOLD_N >= 9000.0
    assert ACTUATOR_BODY_DIAMETER <= 64.0
    assert ACTUATOR_ORDER_STROKE == 150.0
    assert ACTUATOR_USED_STROKE == 110.0
    assert ACTUATOR_RETRACTED_LENGTH == 300.0
    assert len(RAIL_Y_POSITIONS) == 2

    assert RAIL_Y_POSITIONS[0] + BLOCK_WIDTH / 2 < (
        RAIL_Y_POSITIONS[1] - BLOCK_WIDTH / 2
    )

    assert RAIL_LENGTH == RAIL_END_X - RAIL_START_X
    assert RAIL_END_X <= TUNNEL_X_LIMIT
    assert RAIL_START_X >= -TUNNEL_X_LIMIT

    for slider_min, slider_max in (
        (FRONT_SLIDER_MIN, FRONT_SLIDER_MAX),
        (REAR_SLIDER_MIN, REAR_SLIDER_MAX),
    ):
        assert slider_min - BLOCK_LENGTH / 2 >= RAIL_START_X
        assert slider_max + BLOCK_LENGTH / 2 <= RAIL_END_X

    for y in RAIL_Y_POSITIONS:
        assert y - BLOCK_WIDTH / 2 >= 0.0
        assert y + BLOCK_WIDTH / 2 <= TUNNEL_NARROW_Y


def _self_check() -> None:
    _validate_design_requirements()

    total = 0.0

    for rear in (False, True):
        slider_min, slider_max, _ = _limits(rear)

        for slider_x in (
            slider_min,
            (slider_min + slider_max) / 2,
            slider_max,
        ):
            components = parts(slider_x, rear=rear)

            ids = [part.id for part in components]
            assert len(ids) == len(set(ids))

            for part in components:
                _validate_part(part)

                bb = _bbox(part)

                print(
                    f"{part.id:43s} "
                    f"mass={part.kg:7.3f} kg "
                    f"bbox=("
                    f"{bb.xmin:8.2f}, {bb.xmax:8.2f}; "
                    f"{bb.ymin:7.2f}, {bb.ymax:7.2f}; "
                    f"{bb.zmin:8.2f}, {bb.zmax:8.2f})"
                )

            _validate_envelope(components, rear)

            if slider_x == slider_min:
                total += sum(part.kg for part in components)

    for fraction in (0.0, 0.5, 1.0):
        front_x = (
            FRONT_SLIDER_MIN
            + (FRONT_SLIDER_MAX - FRONT_SLIDER_MIN) * fraction
        )

        rear_x = (
            REAR_SLIDER_MIN
            + (REAR_SLIDER_MAX - REAR_SLIDER_MIN) * fraction
        )

        _validate_lane_separation(
            parts(front_x, rear=False),
            parts(rear_x, rear=True),
        )

    print(f"\nTwo-lane nominal mass: {total:.3f} kg")
    print(
        f"Slider design moment: "
        f"{SLIDER_DESIGN_MOMENT_NMM / 1000:.1f} Nm"
    )
    print(
        f"Applied structural moment: "
        f"{SLIDER_APPLIED_MOMENT_NMM / 1000:.1f} Nm"
    )
    print("Actuator module geometry checks passed.")


if __name__ == "__main__":
    _self_check()
