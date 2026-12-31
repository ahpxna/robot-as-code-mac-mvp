"""BODY-frame linear actuator, guided slider and position sensing."""

from __future__ import annotations

import math

import cadquery as cq

from .common import Part, box, cylinder, drill, square_tube


SLIDER_LOAD_N = 4000.0
SLIDER_ECCENTRICITY_MM = 65.0
SLIDER_MOMENT_NMM = SLIDER_LOAD_N * SLIDER_ECCENTRICITY_MM

RAIL_MODEL = "HGR15"
BLOCK_MODEL = "HGW15HC"
RAIL_LENGTH = 200.0
RAIL_WIDTH = 15.0
RAIL_HEIGHT = 15.0
BLOCK_LENGTH = 61.4
BLOCK_WIDTH = 47.0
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
ACTUATOR_PULL_N = 4000.0
ACTUATOR_STATIC_HOLD_N = 9000.0

COILOVER_Y = 40.0
ACTUATOR_Y = 105.0
FRONT_Z = -120.0
REAR_Z = 120.0

PIN_DIAMETER = 10.0
PIN_CLEARANCE = 10.5

RAIL_Y = 72.5
RAIL_PLATE_WIDTH = 60.0
RAIL_PLATE_THICKNESS = 8.0

RAIL_START_OFFSET = -43.0
RAIL_END_OFFSET = 157.0

END_STOP_WIDTH = 12.0
END_STOP_HEIGHT = 30.0
END_STOP_DEPTH = 22.0

SENSOR_LENGTH = 160.0
SENSOR_WIDTH = 10.0
SENSOR_HEIGHT = 8.0

TUNNEL_X_LIMIT = 300.0
TUNNEL_Y_LIMIT = 150.0
TUNNEL_Z_MIN = -194.0
TUNNEL_Z_MAX = 165.0

BATTERY_X_MIN = -150.0
BATTERY_X_MAX = 150.0
BATTERY_Y_MIN = 155.0
BATTERY_Y_MAX = 280.0
BATTERY_Z_MIN = -194.0
BATTERY_Z_MAX = -25.0

ELECTRONICS_X_MIN = -290.0
ELECTRONICS_X_MAX = -135.0
ELECTRONICS_Y_LIMIT = 120.0
ELECTRONICS_Z_MIN = -185.0
ELECTRONICS_Z_MAX = -40.0

PIVOT_TOWER_X_LIMIT = 75.0
PIVOT_TOWER_Y_MIN = 150.0
PIVOT_TOWER_Y_MAX = 395.0
PIVOT_TOWER_Z_MIN = -30.0
PIVOT_TOWER_Z_MAX = 150.0

STEERING_KEEP_FREE_X_MIN = 370.0
STEERING_KEEP_FREE_X_MAX = 440.0
STEERING_KEEP_FREE_RADIUS = 225.0

RAIL_MASS_KG = 0.31
BLOCK_MASS_KG = 0.17
ACTUATOR_MASS_KG = 4.8
SENSOR_MASS_KG = 0.12

RAIL_BOLT_DIAMETER = 4.5
RAIL_BOLT_PITCH = 60.0

EPS = 1e-6


def _limits(rear: bool) -> tuple[float, float, float]:
    if rear:
        return REAR_SLIDER_MIN, REAR_SLIDER_MAX, REAR_Z
    return FRONT_SLIDER_MIN, FRONT_SLIDER_MAX, FRONT_Z


def _rail_start(slider_min: float) -> float:
    return slider_min + RAIL_START_OFFSET


def _rail_end(slider_min: float) -> float:
    return slider_min + RAIL_END_OFFSET


def _actuator_rear_pin(slider_min: float) -> float:
    return slider_min - ACTUATOR_RETRACTED_LENGTH


def _make_rail(
    slider_min: float,
    z: float,
) -> cq.Workplane:
    x0 = _rail_start(slider_min)
    x1 = x0 + RAIL_LENGTH

    rail = box(
        x0,
        x1,
        RAIL_Y - RAIL_WIDTH / 2,
        RAIL_Y + RAIL_WIDTH / 2,
        z - 18.0,
        z - 3.0,
    )

    return rail


def _make_rail_plate(
    slider_min: float,
    z: float,
) -> cq.Workplane:
    x0 = _rail_start(slider_min) - 8.0
    x1 = _rail_end(slider_min) + 8.0

    plate = box(
        x0,
        x1,
        RAIL_Y - RAIL_PLATE_WIDTH / 2,
        RAIL_Y + RAIL_PLATE_WIDTH / 2,
        z - 26.0,
        z - 18.0,
    )

    mounting_points = [
        (x, RAIL_Y, z - 22.0)
        for x in (
            _rail_start(slider_min) + 10.0,
            _rail_start(slider_min) + 70.0,
            _rail_start(slider_min) + 130.0,
            _rail_start(slider_min) + 190.0,
        )
    ]

    return drill(
        plate,
        "z",
        mounting_points,
        RAIL_BOLT_DIAMETER,
        depth=12.0,
    )


def _make_guide_block(
    slider_x: float,
    z: float,
) -> cq.Workplane:
    block = box(
        slider_x - BLOCK_LENGTH / 2,
        slider_x + BLOCK_LENGTH / 2,
        RAIL_Y - BLOCK_WIDTH / 2,
        RAIL_Y + BLOCK_WIDTH / 2,
        z - 3.0,
        z + 21.0,
    )

    return block


def _make_slider_bridge(
    slider_x: float,
    z: float,
) -> cq.Workplane:
    bridge = box(
        slider_x - 25.0,
        slider_x + 25.0,
        30.0,
        115.0,
        z + 21.0,
        z + 29.0,
    )

    return bridge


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
        RAIL_Y - END_STOP_DEPTH / 2,
        RAIL_Y + END_STOP_DEPTH / 2,
        z - 3.0,
        z + END_STOP_HEIGHT - 3.0,
    )

    return drill(
        stop,
        "z",
        [(x, RAIL_Y, z + 12.0)],
        5.5,
        depth=35.0,
    )


def _make_position_sensor(
    slider_min: float,
    z: float,
) -> cq.Workplane:
    x0 = slider_min - 25.0

    return box(
        x0,
        x0 + SENSOR_LENGTH,
        126.0,
        126.0 + SENSOR_WIDTH,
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
        118.0,
        125.0,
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
        raise ValueError("Slider travel exceeds actuator used stroke")

    lane = "rear" if rear else "front"
    prefix = f"actuator_{lane}"

    rail_start = _rail_start(slider_min)
    rail_end = _rail_end(slider_min)

    if rail_end - rail_start != RAIL_LENGTH:
        raise ValueError("Invalid rail length")

    if slider_min - BLOCK_LENGTH / 2 < rail_start:
        raise ValueError("Guide block overhangs rail at minimum travel")

    if slider_max + BLOCK_LENGTH / 2 > rail_end:
        raise ValueError("Guide block overhangs rail at maximum travel")

    result = [
        Part(
            id=f"{prefix}_rail_plate",
            name="HGR15 rail mounting plate",
            group="body",
            solid=_make_rail_plate(slider_min, z),
            process="laser",
            thickness=RAIL_PLATE_THICKNESS,
            note="Steel rail support plate; M4 clearance holes.",
            touches=(f"{prefix}_rail",),
        ),
        Part(
            id=f"{prefix}_rail",
            name="HGR15 linear guide rail, 200 mm",
            group="body",
            solid=_make_rail(slider_min, z),
            process="bought",
            mass=RAIL_MASS_KG,
            length=RAIL_LENGTH,
            note="HGR15 rail; simplified purchased envelope.",
            touches=(
                f"{prefix}_rail_plate",
                f"{prefix}_guide_block",
            ),
        ),
        Part(
            id=f"{prefix}_guide_block",
            name="HGW15HC long-flange guide block",
            group="slider",
            solid=_make_guide_block(slider_x, z),
            process="bought",
            mass=BLOCK_MASS_KG,
            note=(
                f"Long-flange guide; applied load "
                f"{SLIDER_LOAD_N:.0f} N at "
                f"{SLIDER_ECCENTRICITY_MM:.0f} mm eccentricity; "
                f"moment {SLIDER_MOMENT_NMM:.0f} Nmm. "
                "Final static/dynamic moment ratings and life "
                "must be verified against the selected catalogue."
            ),
            touches=(
                f"{prefix}_rail",
                f"{prefix}_slider_bridge",
            ),
        ),
        Part(
            id=f"{prefix}_slider_bridge",
            name="Slider eye bridge plate",
            group="slider",
            solid=_make_slider_bridge(slider_x, z),
            process="laser",
            thickness=8.0,
            touches=(
                f"{prefix}_guide_block",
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
            note="M10 transverse pin; coilover centre line y=40.",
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
                "48 V; 4 kN pull; >=9 kN static holding; "
                "150 mm ordered stroke, 110 mm used; "
                "300 mm retracted pin-to-pin; encoder; "
                "64 mm maximum body diameter. "
                "Mass is provisional pending supplier selection."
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
            note="Simplified telescoping rod; 20 mm diameter.",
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
                slider_min - BLOCK_LENGTH / 2 - 8.0,
                z,
            ),
            process="machined",
            touches=(f"{prefix}_rail_plate",),
        ),
        Part(
            id=f"{prefix}_maximum_stop",
            name="Slider maximum-travel mechanical stop",
            group="body",
            solid=_make_end_stop(
                slider_max + BLOCK_LENGTH / 2 + 8.0,
                z,
            ),
            process="machined",
            touches=(f"{prefix}_rail_plate",),
        ),
        Part(
            id=f"{prefix}_position_sensor",
            name="Linear slider position sensor",
            group="body",
            solid=_make_position_sensor(slider_min, z),
            process="bought",
            mass=SENSOR_MASS_KG,
            note=(
                "160 mm absolute linear position sensor; "
                "mounted alongside slider travel."
            ),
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
    ]

    return result


def _bbox(part: Part) -> cq.BoundBox:
    return part.solid.val().BoundingBox()


def _inside(
    bb: cq.BoundBox,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    zmin: float,
    zmax: float,
) -> bool:
    return (
        bb.xmin >= xmin - EPS
        and bb.xmax <= xmax + EPS
        and bb.ymin >= ymin - EPS
        and bb.ymax <= ymax + EPS
        and bb.zmin >= zmin - EPS
        and bb.zmax <= zmax + EPS
    )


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
    slider_min, slider_max, z = _limits(rear)

    for part in components:
        bb = _bbox(part)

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

    guide = next(
        p for p in components
        if p.id.endswith("_guide_block")
    )

    guide_bb = _bbox(guide)

    assert guide_bb.xmin >= _rail_start(slider_min) - EPS
    assert guide_bb.xmax <= _rail_end(slider_min) + EPS

    assert slider_max - slider_min <= ACTUATOR_USED_STROKE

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


def _validate_tunnel_conflicts(
    components: list[Part],
) -> None:
    for part in components:
        bb = _bbox(part)

        if bb.xmin < -TUNNEL_X_LIMIT:
            raise AssertionError(
                f"{part.id}: extends beyond tunnel x=-300"
            )

        if bb.xmax > TUNNEL_X_LIMIT:
            raise AssertionError(
                f"{part.id}: extends beyond tunnel x=300"
            )

        if bb.xmin < -230.0 or bb.xmax > 230.0:
            assert bb.ymax <= 125.0 + EPS, (
                f"{part.id}: exceeds narrowed tunnel width "
                "outside |x|=230"
            )


def _self_check() -> None:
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
            _validate_tunnel_conflicts(components)

            if slider_x == slider_min:
                total += sum(p.kg for p in components)

    for fraction in (0.0, 0.5, 1.0):
        front_x = FRONT_SLIDER_MIN + (
            FRONT_SLIDER_MAX - FRONT_SLIDER_MIN
        ) * fraction

        rear_x = REAR_SLIDER_MIN + (
            REAR_SLIDER_MAX - REAR_SLIDER_MIN
        ) * fraction

        _validate_lane_separation(
            parts(front_x, rear=False),
            parts(rear_x, rear=True),
        )

    assert SLIDER_LOAD_N == ACTUATOR_PULL_N
    assert SLIDER_MOMENT_NMM == 260000.0
    assert ACTUATOR_STATIC_HOLD_N >= 9000.0
    assert ACTUATOR_ORDER_STROKE >= ACTUATOR_USED_STROKE
    assert ACTUATOR_BODY_DIAMETER <= 64.0

    print(f"\nTwo-lane nominal mass: {total:.3f} kg")
    print("Actuator module geometry checks passed.")


if __name__ == "__main__":
    _self_check()
