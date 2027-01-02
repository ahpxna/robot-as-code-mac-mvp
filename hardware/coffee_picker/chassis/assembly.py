"""Nominal CAD assembly in BODY coordinates, mm. The arms and steering are at zero."""
from dataclasses import replace

from .common import Part, both_sides
from . import (
    battery_pod, covers, electronics, payload_deck, pivot_tower, tunnel_frame,
    actuator, coilover, lower_arm, upper_arm,
    drive, wheel, fork, steer_housing,
)

PIVOT_X = 30.0
PIVOT_Y = 340.0
ARM_LENGTH = 350.0
UPPER_Z = 110.0
WHEEL_Z = -265.0
STEER_OFFSET_X = 60.0
SHOCK_LENGTH = 205.0
LEVER_RADIUS = 120.0

# At q=0 the lever and slider eyes have equal Z.
# The slider is 205 mm forward of the lever.
FRONT_SLIDER_X = PIVOT_X + SHOCK_LENGTH
REAR_SLIDER_X = -PIVOT_X + SHOCK_LENGTH


def _place(part: Part, origin=(0.0, 0.0, 0.0),
           rear=False, right=False, prefix="") -> Part:
    """Place local-frame geometry without changing module APIs."""
    solid = part.solid
    if rear:
        solid = solid.mirror("YZ")
    solid = solid.translate(origin)
    if right:
        solid = solid.mirror("XZ")
    return replace(
        part,
        id=f"{prefix}{part.id}",
        solid=solid,
        touches=tuple(f"{prefix}{item}" for item in part.touches),
    )


def _corner(rear: bool, right: bool) -> list[Part]:
    """One corner; left is BODY +Y, right is its mirror."""
    side = "R" if right else "L"
    end = "R" if rear else "F"
    prefix = f"{end}{side}_"
    sign = -1.0 if rear else 1.0

    pivot_x = sign * PIVOT_X
    housing_x = sign * (PIVOT_X + ARM_LENGTH)
    wheel_x = sign * (
        PIVOT_X + ARM_LENGTH + STEER_OFFSET_X
    )

    pivot = (pivot_x, PIVOT_Y, 0.0)
    upper = (pivot_x, PIVOT_Y, UPPER_Z)
    housing = (housing_x, PIVOT_Y, 0.0)
    centre = (wheel_x, PIVOT_Y, WHEEL_Z)

    result: list[Part] = []

    def add(items: list[Part], origin=(0.0, 0.0, 0.0),
            mirror_x=False, mirror_y=False) -> None:
        for item in items:
            result.append(_place(
                item, origin, mirror_x, mirror_y, prefix
            ))

    # Control arms: rear arms trail; the rear lever points up.
    add(lower_arm.parts(lever_up=rear),
        pivot, mirror_x=rear, mirror_y=right)
    add(upper_arm.parts(),
        upper, mirror_x=rear, mirror_y=right)

    # Housing remains upright. Rear steering offset faces rearward.
    add(steer_housing.parts(),
        housing, mirror_x=rear, mirror_y=right)

    # The fork drawing uses +Y inboard, the drive uses -Y inboard.
    for item in fork.parts():
        aligned = replace(item, solid=item.solid.mirror("XZ"))
        add([aligned], centre, mirror_x=rear, mirror_y=right)

    add(drive.parts(), centre, mirror_x=rear, mirror_y=right)
    add(wheel.parts(), centre,
        mirror_x=rear, mirror_y=right)

    # Actuator lanes are already in BODY coordinates.
    slider_x = REAR_SLIDER_X if rear else FRONT_SLIDER_X
    add(actuator.parts(slider_x, rear=rear),
        mirror_y=right)

    # Shock rear eye attaches to the lever; front eye to slider.
    # At neutral, the lever end is at BODY z = +/-120 mm.
    lever_z = LEVER_RADIUS if rear else -LEVER_RADIUS
    lever_x = -PIVOT_X if rear else PIVOT_X
    shock_origin = (lever_x, 40.0, lever_z)
    add(coilover.parts(SHOCK_LENGTH),
        shock_origin, mirror_y=right)

    return result


def parts() -> list[Part]:
    """Return one chassis with all four corners at the neutral setting."""
    result = [
        part for module in (tunnel_frame, electronics, payload_deck, covers)
        for part in module.parts()
    ]
    for module in (battery_pod, pivot_tower):
        for part in module.parts():
            result.extend(both_sides(part))
    for rear in (False, True):
        for right in (False, True):
            result.extend(_corner(rear, right))

    ids = [part.id for part in result]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate assembly part IDs")
    return result
