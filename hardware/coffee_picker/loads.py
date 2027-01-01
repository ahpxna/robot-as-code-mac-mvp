
"""Calculate auditable loads and stability margins for the coffee picker."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TypeAlias

import numpy as np
from scipy.optimize import brentq

from .common import GROUPS, Part


Vector: TypeAlias = tuple[float, float, float]


@dataclass(frozen=True)
class Mass:
    """Keep each mass at its physical centre for moment calculations."""

    kg: float
    com: Vector


@dataclass(frozen=True)
class Result:
    """Carry the engineering decision alongside its reproducible equation."""

    value: float
    unit: str
    limit: float
    margin: float
    ok: bool
    formula: str


@dataclass(frozen=True)
class Inputs:
    """Expose assumptions so CAD measurements can replace preliminary estimates."""

    g: float = 9.80665
    pi: float = math.pi

    base: Mass = Mass(55.0, (0.0, 0.0, 350.0))
    lift: Mass = Mass(6.0, (200.0, 0.0, 60.0))
    side: Mass = Mass(2.4, (190.0, 0.0, 0.0))
    reach: Mass = Mass(1.1, (0.0, 0.0, 0.0))
    roll: Mass = Mass(0.5, (270.0, 0.0, 0.0))
    cherries: Mass = Mass(4.7, (340.0, 0.0, -75.0))

    lift_min: float = 360.0
    lift_max: float = 1600.0
    lift_speed: float = 400.0
    lift_acceleration: float = 1000.0
    lift_blocks: int = 4
    lift_block_friction: float = 10.0
    lift_belts: int = 2
    lift_pulley_radius: float = 15.915
    lift_ratio: float = 3.0
    lift_efficiency: float = 1.0
    lift_motor_torque_limit: float = 3.0
    lift_motor_rpm_limit: float = 1000.0
    lift_belt_working_limit: float = 500.0
    brake_torque: float = 6.0
    brake_safety_factor: float = 1.0

    side_travel: float = 300.0
    side_mass: float = 4.0
    side_speed: float = 400.0
    side_acceleration: float = 2000.0
    side_friction: float = 10.0
    side_pulley_radius: float = 6.366
    side_ratio: float = 1.0
    side_efficiency: float = 1.0
    side_motor_torque_limit: float = 0.7
    side_motor_rpm_limit: float = 1500.0
    side_belt_working_limit: float = 100.0

    reach_travel: float = 550.0
    reach_mass: float = 1.6
    reach_speed: float = 600.0
    reach_acceleration: float = 3000.0
    reach_friction: float = 10.0
    reach_pull: float = 10.0
    reach_pulley_radius: float = 6.366
    reach_ratio: float = 1.0
    reach_efficiency: float = 1.0
    reach_motor_torque_limit: float = 0.7
    reach_motor_rpm_limit: float = 1500.0
    reach_belt_working_limit: float = 100.0

    roll_torque: float = 0.5
    roll_motor_torque_limit: float = 1.5

    boom_length: float = 550.0
    boom_outer: float = 25.0
    boom_wall: float = 2.0
    boom_tip_mass: float = 0.45
    boom_distributed_mass: float = 0.0
    boom_tip_force: float = 10.0
    boom_pull_transverse_fraction: float = 1.0
    boom_e: float = 69000.0
    boom_density: float = 2.70e-6
    boom_block_spacing: float = 50.0
    boom_block_clearance: float = 0.01
    boom_deflection_limit: float = 5.0
    boom_frequency_min: float = 5.0

    beam_length: float = 700.0
    beam_width: float = 80.0
    beam_height: float = 40.0
    beam_i: float = 0.0
    beam_e: float = 69000.0
    beam_centre_load: float = 150.0
    beam_deflection_limit: float = 1.0

    mast_length: float = 1820.0
    mast_brace_height: float = 1000.0
    mast_base_height: float = 80.0
    mast_outer: float = 40.0
    mast_inner: float = 0.0
    mast_i: float = 0.0
    mast_area: float = 0.0
    mast_e: float = 69000.0
    mast_density: float = 2.70e-6
    mast_count: int = 2
    mast_top_load: float = 100.0
    mast_modal_mass: float = 10.0
    mast_deflection_limit: float = 5.0
    mast_frequency_min: float = 2.0
    brace_lateral_stiffness: float = 1.0e9

    hgh_blocks: int = 4
    hgh_vertical_spacing: float = 120.0
    hgh_lateral_spacing: float = 812.0
    hgh_c: float = 14700.0
    hgh_c0: float = 23470.0
    hgh_mr: float = 120.0
    hgh_mp: float = 140.0
    hgh_static_factor: float = 1.0

    mgn_blocks: int = 2
    mgn_spacing: float = 50.0
    mgn_c: float = 3720.0
    mgn_c0: float = 5880.0
    mgn_static_factor: float = 1.0

    robot_mass: float = 80.0
    drive_speed: float = 500.0
    slope_degrees: float = 10.0
    rolling_resistance: float = 0.10
    wheel_radius: float = 127.5
    drive_wheels: int = 2
    drive_ratio: float = 50.0
    drive_efficiency: float = 0.55
    drive_motor_torque_limit: float = 3.0
    drive_motor_rpm_limit: float = 1000.0
    drive_holding_torque_limit: float = 6.0

    shaft_diameter: float = 18.0
    shaft_overhang: float = 80.0
    shaft_dynamic_factor: float = 2.0
    shaft_yield: float = 340.0
    shaft_safety_factor: float = 2.0

    wheel_y: float = 350.0
    front_caster_x: float = 280.0
    rear_caster_x: float = -280.0
    caster_swivel: float = 54.0
    rear_caster_gap: float = 8.0
    caster_load_limit: float = 1000.0
    wheel_load_limit: float = 2000.0

    push_force: float = 50.0
    push_height: float = 1500.0
    stability_directions: int = 360
    stability_margin_min: float = 0.0
    stability_angle_min: float = 0.0

    battery_voltage: float = 51.2
    battery_ah: float = 20.0
    battery_usable_fraction: float = 0.8
    battery_hours: float = 8.0
    battery_average_power: float = 75.0

    @classmethod
    def from_parts(cls, parts: list[Part], **overrides: object) -> Inputs:
        """Replace group mass estimates using solids in the assembly reference pose."""

        grouped: dict[str, list[Part]] = {group: [] for group in GROUPS}
        for part in parts:
            grouped[part.group].append(part)

        changes: dict[str, object] = {}
        for group, members in grouped.items():
            if not members:
                continue
            masses = np.array([part.kg for part in members], dtype=float)
            centres = np.array(
                [
                    (
                        part.solid.val().Center().x,
                        part.solid.val().Center().y,
                        part.solid.val().Center().z,
                    )
                    for part in members
                ],
                dtype=float,
            )
            total = float(masses.sum())
            if total <= 0.0:
                raise ValueError(f"{group}: nonpositive CAD mass")
            centre = np.sum(centres * masses[:, None], axis=0) / total
            changes[group] = Mass(total, tuple(float(v) for v in centre))

        changes.update(overrides)
        return replace(cls(), **changes)


def _result(
    value: float,
    unit: str,
    limit: float,
    formula: str,
    *,
    minimum: bool = False,
) -> Result:
    """Use a signed margin: nonnegative always means acceptable."""

    margin = value - limit if minimum else limit - value
    return Result(value, unit, limit, margin, bool(math.isfinite(margin) and margin >= 0.0), formula)


def _add(
    results: dict[str, Result],
    name: str,
    value: float,
    unit: str,
    limit: float,
    formula: str,
    *,
    minimum: bool = False,
) -> None:
    results[name] = _result(value, unit, limit, formula, minimum=minimum)


def _inertia_square(outer: float, inner: float) -> float:
    return (outer**4 - inner**4) / 12.0


def _moving_mass(i: Inputs) -> float:
    return i.lift.kg + i.side.kg + i.reach.kg + i.roll.kg + i.cherries.kg


def _motor_rpm(speed: float, radius: float, ratio: float, pi: float) -> float:
    return speed * 60.0 * ratio / (2.0 * pi * radius)


def _motor_torque(force: float, radius: float, ratio: float, efficiency: float) -> float:
    return force * radius / (1000.0 * ratio * efficiency)


def _lift(i: Inputs, out: dict[str, Result]) -> None:
    """Size the lift and brake for accelerating upward under full load."""

    mass = _moving_mass(i)
    gravity = mass * i.g
    friction = i.lift_blocks * i.lift_block_friction
    force = mass * (i.g + i.lift_acceleration / 1000.0) + friction
    belt_force = force / i.lift_belts
    shaft_torque = force * i.lift_pulley_radius / 1000.0
    motor_torque = shaft_torque / (i.lift_ratio * i.lift_efficiency)
    rpm = _motor_rpm(i.lift_speed, i.lift_pulley_radius, i.lift_ratio, i.pi)
    holding = (gravity + friction) * i.lift_pulley_radius / 1000.0

    _add(out, "lift_force", force, "N", float("inf"),
         "F = sum(m_lift,m_side,m_reach,m_roll,m_cherries)*(g+a_z/1000)+n_blocks*f_block")
    _add(out, "lift_belt_force", belt_force, "N", i.lift_belt_working_limit,
         "F_belt = F_lift/n_belts")
    _add(out, "lift_shaft_torque", shaft_torque, "Nm", float("inf"),
         "T_shaft = F_lift*r_HTD/1000")
    _add(out, "lift_motor_torque", motor_torque, "Nm", i.lift_motor_torque_limit,
         "T_motor = T_shaft/(ratio_lift*eff_lift)")
    _add(out, "lift_motor_rpm", rpm, "rpm", i.lift_motor_rpm_limit,
         "rpm = v_lift*60*ratio_lift/(2*pi*r_HTD)")
    _add(out, "brake_holding_torque", holding, "Nm",
         i.brake_torque / i.brake_safety_factor,
         "T_hold = (m_moving*g+n_blocks*f_block)*r_HTD/1000")
    _add(out, "brake_margin", i.brake_torque / holding, "ratio", i.brake_safety_factor,
         "SF_brake = T_brake/T_hold", minimum=True)

    if i.lift_belts > 1:
        surviving = force / (i.lift_belts - 1)
        _add(out, "lift_one_belt_broken", surviving, "N", i.lift_belt_working_limit,
             "F_surviving = F_lift/(n_belts-1); assumes surviving belts carry full load")


def _linear_axes(i: Inputs, out: dict[str, Result]) -> None:
    """Resolve linear inertia, guide friction, pulley torque and shaft speed."""

    for name, mass, speed, acceleration, friction, pull, radius, ratio, efficiency, torque_limit, rpm_limit, belt_limit in (
        (
            "side", i.side_mass, i.side_speed, i.side_acceleration, i.side_friction, 0.0,
            i.side_pulley_radius, i.side_ratio, i.side_efficiency,
            i.side_motor_torque_limit, i.side_motor_rpm_limit, i.side_belt_working_limit,
        ),
        (
            "reach", i.reach_mass, i.reach_speed, i.reach_acceleration, i.reach_friction,
            i.reach_pull, i.reach_pulley_radius, i.reach_ratio, i.reach_efficiency,
            i.reach_motor_torque_limit, i.reach_motor_rpm_limit, i.reach_belt_working_limit,
        ),
    ):
        force = mass * acceleration / 1000.0 + friction + pull
        torque = _motor_torque(force, radius, ratio, efficiency)
        rpm = _motor_rpm(speed, radius, ratio, i.pi)
        _add(out, f"{name}_belt_force", force, "N", belt_limit,
             f"F_{name} = m*a/1000+F_guide+F_external")
        _add(out, f"{name}_motor_torque", torque, "Nm", torque_limit,
             f"T_{name} = F_belt*r_GT2/(1000*ratio*efficiency)")
        _add(out, f"{name}_motor_rpm", rpm, "rpm", rpm_limit,
             f"rpm_{name} = v*60*ratio/(2*pi*r_GT2)")

    _add(out, "roll_torque", i.roll_torque, "Nm", i.roll_motor_torque_limit,
         "T_roll = specified worst-case roll torque")


def _boom(i: Inputs, out: dict[str, Result]) -> None:
    """Include beam bending and guide clearance in the tool-tip displacement."""

    inner = i.boom_outer - 2.0 * i.boom_wall
    area = i.boom_outer**2 - inner**2
    inertia = _inertia_square(i.boom_outer, inner)
    length = i.boom_length
    distributed = i.boom_distributed_mass + area * length * i.boom_density
    tip_force = i.boom_tip_mass * i.g + i.boom_tip_force * i.boom_pull_transverse_fraction
    distributed_force = distributed * i.g
    bending = (
        tip_force * length**3 / (3.0 * i.boom_e * inertia)
        + distributed_force * length**3 / (8.0 * i.boom_e * inertia)
    )
    play = 2.0 * i.boom_block_clearance * length / i.boom_block_spacing
    deflection = bending + play

    equivalent_mass = i.boom_tip_mass + 0.236 * distributed
    stiffness = 3.0 * i.boom_e * inertia / length**3
    frequency = math.sqrt(1000.0 * stiffness / equivalent_mass) / (2.0 * i.pi)

    _add(out, "boom_tip_deflection", deflection, "mm", i.boom_deflection_limit,
         "delta = P*L^3/(3*E*I)+w*L^4/(8*E*I)+2*c*L/s; "
         "w = m_distributed*g/L; P = m_tip*g+F_pull_transverse")
    _add(out, "boom_first_frequency", frequency, "Hz", i.boom_frequency_min,
         "f1 = sqrt(1000*(3*E*I/L^3)/(m_tip+0.236*m_beam))/(2*pi)",
         minimum=True)


def _structures(i: Inputs, out: dict[str, Result]) -> None:
    """Check transverse beam bending and braced versus unbraced mast stiffness."""

    beam_i = i.beam_i or i.beam_width * i.beam_height**3 / 12.0
    beam_deflection = i.beam_centre_load * i.beam_length**3 / (48.0 * i.beam_e * beam_i)
    _add(out, "beam_midspan_deflection", beam_deflection, "mm", i.beam_deflection_limit,
         "delta = P_mid*L^3/(48*E*I); I = b*h^3/12 unless catalogue I supplied")

    mast_i = i.mast_i or _inertia_square(i.mast_outer, i.mast_inner)
    mast_area = i.mast_area or i.mast_outer**2 - i.mast_inner**2
    length = i.mast_length
    brace = i.mast_brace_height - i.mast_base_height
    force = i.mast_top_load / i.mast_count
    stiffness = i.mast_count * 3.0 * i.mast_e * mast_i / length**3

    mast_mass = i.mast_count * mast_area * length * i.mast_density
    modal_mass = i.mast_modal_mass + 0.236 * mast_mass
    unbraced = i.mast_top_load / stiffness
    unbraced_frequency = math.sqrt(1000.0 * stiffness / modal_mass) / (2.0 * i.pi)

    compliance_brace = brace**3 / (3.0 * i.mast_e * mast_i)
    compliance_tip = length**3 / (3.0 * i.mast_e * mast_i)
    coupling = brace**2 * (3.0 * length - brace) / (6.0 * i.mast_e * mast_i)
    restraint = coupling**2 / (compliance_brace + 1.0 / i.brace_lateral_stiffness)
    effective_compliance = compliance_tip - restraint
    braced_stiffness = i.mast_count / effective_compliance
    braced = i.mast_top_load / braced_stiffness
    braced_frequency = math.sqrt(1000.0 * braced_stiffness / modal_mass) / (2.0 * i.pi)

    _add(out, "mast_deflection_unbraced", unbraced, "mm", i.mast_deflection_limit,
         "delta = P*L^3/(n_mast*3*E*I)")
    _add(out, "mast_frequency_unbraced", unbraced_frequency, "Hz", i.mast_frequency_min,
         "f = sqrt(1000*(n_mast*3*E*I/L^3)/m_modal)/(2*pi)", minimum=True)
    _add(out, "mast_deflection_braced", braced, "mm", i.mast_deflection_limit,
         "delta = (P/n)*(C_LL-C_Lb^2/(C_bb+1/k_brace)); "
         "C_Lb=b^2*(3*L-b)/(6*E*I)")
    _add(out, "mast_frequency_braced", braced_frequency, "Hz", i.mast_frequency_min,
         "f = sqrt(1000*n/(C_effective*m_modal))/(2*pi)", minimum=True)


def _rails(i: Inputs, out: dict[str, Result]) -> None:
    """Convert eccentric boom loading into conservative guide reactions."""

    load = (
        (i.reach.kg + i.roll.kg + i.boom_tip_mass) * i.g
        + i.boom_tip_force * i.boom_pull_transverse_fraction
    )
    moment = load * i.reach_travel / 1000.0

    mgn_reaction = load / i.mgn_blocks + moment * 1000.0 / i.mgn_spacing
    hgh_reaction = (
        load / i.hgh_blocks
        + moment * 1000.0 / (i.hgh_vertical_spacing * i.hgh_blocks / 2.0)
    )
    hgh_block_moment = moment / i.hgh_blocks

    _add(out, "mgn_block_dynamic_load", mgn_reaction, "N", i.mgn_c,
         "P = F/n_blocks+M*1000/s_block; conservative two-block couple")
    _add(out, "mgn_block_static_load", mgn_reaction * i.mgn_static_factor, "N", i.mgn_c0,
         "P_static = P_block*static_factor")
    _add(out, "hgh_block_dynamic_load", hgh_reaction, "N", i.hgh_c,
         "P = F/n_blocks+M*1000/(s_vertical*n_blocks/2)")
    _add(out, "hgh_block_static_load", hgh_reaction * i.hgh_static_factor, "N", i.hgh_c0,
         "P_static = P_block*static_factor")
    _add(out, "hgh_roll_moment", hgh_block_moment, "Nm", i.hgh_mr,
         "M_R_per_block = M_boom/n_HGH")
    _add(out, "hgh_pitch_moment", hgh_block_moment, "Nm", i.hgh_mp,
         "M_P_per_block = M_boom/n_HGH")


def _drive(i: Inputs, out: dict[str, Result]) -> None:
    """Calculate uphill traction and the overhung wheel-shaft bending stress."""

    angle = math.radians(i.slope_degrees)
    force = i.robot_mass * i.g * (
        math.sin(angle) + i.rolling_resistance * math.cos(angle)
    )
    wheel_torque = force * i.wheel_radius / (1000.0 * i.drive_wheels)
    motor_torque = wheel_torque / (i.drive_ratio * i.drive_efficiency)
    rpm = _motor_rpm(i.drive_speed, i.wheel_radius, i.drive_ratio, i.pi)
    hold_force = i.robot_mass * i.g * math.sin(angle)
    hold_torque = hold_force * i.wheel_radius / (1000.0 * i.drive_wheels)

    wheel_load = i.robot_mass * i.g / i.drive_wheels
    bending_moment = wheel_load * i.shaft_overhang * i.shaft_dynamic_factor
    stress = 32.0 * bending_moment / (i.pi * i.shaft_diameter**3)

    _add(out, "drive_traction_force", force, "N", float("inf"),
         "F = m*g*(sin(slope)+Crr*cos(slope))")
    _add(out, "drive_wheel_torque", wheel_torque, "Nm", float("inf"),
         "T_wheel = F_traction*r_wheel/(1000*n_wheels)")
    _add(out, "drive_motor_torque", motor_torque, "Nm", i.drive_motor_torque_limit,
         "T_motor = T_wheel/(gear_ratio*gear_efficiency)")
    _add(out, "drive_motor_rpm", rpm, "rpm", i.drive_motor_rpm_limit,
         "rpm_motor = v*60*gear_ratio/(2*pi*r_wheel)")
    _add(out, "drive_holding_torque", hold_torque, "Nm", i.drive_holding_torque_limit,
         "T_hold = m*g*sin(slope)*r_wheel/(1000*n_wheels)")
    _add(out, "wheel_shaft_bending_stress", stress, "MPa",
         i.shaft_yield / i.shaft_safety_factor,
         "sigma = 32*(m*g/n_wheels)*overhang*dynamic_factor/(pi*d^3)")


def _pose_masses(i: Inputs, deployed: bool) -> list[Mass]:
    """Transform moving group centres from the common boom-axis reference."""

    lift_z = i.lift_max if deployed else i.lift_min
    side_y = i.side_travel if deployed else 0.0
    reach_x = i.reach_travel if deployed else 0.0

    def move(mass: Mass, dx: float = 0.0, dy: float = 0.0) -> Mass:
        x, y, z = mass.com
        return Mass(mass.kg, (x + dx, y + dy, z + lift_z))

    masses = [
        i.base,
        move(i.lift),
        move(i.side, dy=side_y),
        move(i.reach, dx=reach_x, dy=side_y),
        move(i.roll, dx=reach_x, dy=side_y),
    ]
    if deployed:
        masses.append(move(i.cherries))
    return masses


def _polygon(i: Inputs, swivel_angle: float) -> np.ndarray:
    """Use three normally loaded contacts and the caster's swivel offset."""

    a = math.radians(swivel_angle)
    front = (
        i.front_caster_x + i.caster_swivel * math.cos(a),
        i.caster_swivel * math.sin(a),
    )
    return np.array(
        [(0.0, -i.wheel_y), (0.0, i.wheel_y), front],
        dtype=float,
    )


def _signed_edge_distances(point: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Positive signed edge distances identify points inside a CCW triangle."""

    edges = np.roll(polygon, -1, axis=0) - polygon
    offsets = point[None, :] - polygon
    cross = edges[:, 0] * offsets[:, 1] - edges[:, 1] * offsets[:, 0]
    lengths = np.linalg.norm(edges, axis=1)
    orientation = np.sign(
        np.sum(
            polygon[:, 0] * np.roll(polygon[:, 1], -1)
            - np.roll(polygon[:, 0], -1) * polygon[:, 1]
        )
    )
    return orientation * cross / lengths


def _com(masses: list[Mass]) -> tuple[float, np.ndarray]:
    total = sum(m.kg for m in masses)
    xyz = sum((m.kg * np.array(m.com) for m in masses), np.zeros(3)) / total
    return total, xyz


def _stability(
    i: Inputs,
    out: dict[str, Result],
    name: str,
    masses: list[Mass],
    slope: float,
    push: bool,
) -> None:
    """Search downhill directions and caster swivel positions for the worst edge."""

    mass, com = _com(masses)
    height = com[2]
    push_shift = i.push_force * i.push_height / (mass * i.g) if push else 0.0
    slope_shift = height * math.tan(math.radians(slope))
    total_shift = slope_shift + push_shift

    directions = np.linspace(0.0, 2.0 * i.pi, i.stability_directions, endpoint=False)
    worst_margin = float("inf")
    worst_angle = float("inf")
    worst_direction = 0.0

    for direction in directions:
        unit = np.array([math.cos(direction), math.sin(direction)])
        projected = com[:2] + total_shift * unit

        for swivel in directions:
            polygon = _polygon(i, math.degrees(swivel))
            margins = _signed_edge_distances(projected, polygon)
            minimum = float(np.min(margins))

            if minimum < worst_margin:
                worst_margin = minimum
                worst_direction = math.degrees(direction)

            base_distances = _signed_edge_distances(com[:2], polygon)
            edges = np.roll(polygon, -1, axis=0) - polygon
            orientation = np.sign(
                np.sum(
                    polygon[:, 0] * np.roll(polygon[:, 1], -1)
                    - np.roll(polygon[:, 0], -1) * polygon[:, 1]
                )
            )
            inward = orientation * np.column_stack((-edges[:, 1], edges[:, 0]))
            inward /= np.linalg.norm(inward, axis=1)[:, None]
            rates = inward @ unit
            for distance, rate in zip(base_distances, rates):
                if rate < -1e-12:
                    allowable = distance / -rate - push_shift
                    angle = math.degrees(math.atan(allowable / height))
                    worst_angle = min(worst_angle, angle)

    _add(out, f"{name}_stability_margin", worst_margin, "mm", i.stability_margin_min,
         "margin = min_edges signed_distance(COM_xy+(z_COM*tan(slope)+"
         "F_push*h_push/(m*g))*direction, support_triangle); min over 360 directions and swivels",
         minimum=True)
    _add(out, f"{name}_tilt_to_tip", worst_angle, "deg", i.stability_angle_min,
         "theta_tip = atan((edge_distance-F_push*h_push/(m*g))/z_COM); "
         "min over edges, 360 directions and caster swivels",
         minimum=True)
    _add(out, f"{name}_worst_direction", worst_direction, "deg", 360.0,
         "azimuth of minimum signed stability margin, +x=0 deg, +y=90 deg")


def _caster_load(i: Inputs, out: dict[str, Result], masses: list[Mass]) -> None:
    """Find the maximum front caster reaction from the longitudinal moment."""

    mass, com = _com(masses)
    caster_x = i.front_caster_x - i.caster_swivel
    reaction = mass * i.g * com[0] / caster_x
    wheel_reaction = (mass * i.g - reaction) / i.drive_wheels

    _add(out, "front_caster_load", reaction, "N", i.caster_load_limit,
         "R_front = m*g*x_COM/(x_front-r_swivel); assumes level three-point support")
    _add(out, "drive_wheel_vertical_load", wheel_reaction, "N", i.wheel_load_limit,
         "R_wheel = (m*g-R_front)/n_drive_wheels")
    _add(out, "front_caster_contact_positive", reaction, "N", 0.0,
         "R_front = m*g*x_COM/(x_front-r_swivel)", minimum=True)
    _add(out, "drive_wheel_contact_positive", wheel_reaction, "N", 0.0,
         "R_wheel = (m*g-R_front)/n_drive_wheels", minimum=True)


def _battery(i: Inputs, out: dict[str, Result]) -> None:
    """Compare usable stored energy with eight hours of average demand."""

    nominal = i.battery_voltage * i.battery_ah
    usable = nominal * i.battery_usable_fraction
    required = i.battery_average_power * i.battery_hours
    runtime = usable / i.battery_average_power

    _add(out, "battery_nominal_energy", nominal, "Wh", float("inf"),
         "E_nominal = V_nominal*Ah")
    _add(out, "battery_required_energy", required, "Wh", usable,
         "E_required = P_average*t_hours")
    _add(out, "battery_runtime", runtime, "h", i.battery_hours,
         "runtime = V*Ah*usable_fraction/P_average", minimum=True)


def _validate(i: Inputs) -> None:
    """Reject nonphysical inputs before producing apparently valid margins."""

    positive = (
        i.g, i.pi, i.lift_belts, i.lift_pulley_radius, i.lift_ratio,
        i.lift_efficiency, i.side_pulley_radius, i.side_ratio, i.side_efficiency,
        i.reach_pulley_radius, i.reach_ratio, i.reach_efficiency,
        i.boom_length, i.boom_outer, i.boom_e, i.boom_density,
        i.boom_block_spacing, i.beam_length, i.beam_e,
        i.mast_length, i.mast_e, i.mast_count, i.mast_density,
        i.brace_lateral_stiffness, i.hgh_blocks, i.mgn_blocks,
        i.hgh_vertical_spacing, i.mgn_spacing, i.robot_mass,
        i.wheel_radius, i.drive_wheels, i.drive_ratio, i.drive_efficiency,
        i.shaft_diameter, i.shaft_yield, i.shaft_safety_factor,
        i.wheel_y, i.front_caster_x, i.battery_voltage, i.battery_ah,
        i.battery_hours, i.battery_average_power,
    )
    if any(not math.isfinite(float(v)) or v <= 0 for v in positive):
        raise ValueError("Positive physical inputs must be finite and greater than zero")
    if i.boom_wall * 2 >= i.boom_outer:
        raise ValueError("Boom wall must be thinner than half the outer dimension")
    if not 0 < i.battery_usable_fraction <= 1:
        raise ValueError("Battery usable fraction must be within (0, 1]")
    if i.stability_directions < 360:
        raise ValueError("Stability search requires at least 360 directions")
    if not i.mast_base_height < i.mast_brace_height < i.mast_base_height + i.mast_length:
        raise ValueError("Brace must attach between the mast base and top")
    if i.lift_min >= i.lift_max:
        raise ValueError("Lift minimum must be below maximum")
    if i.side_travel < 0 or i.reach_travel < 0:
        raise ValueError("Axis travels cannot be negative")
    for group in GROUPS:
        mass = getattr(i, group)
        if mass.kg < 0 or not all(math.isfinite(v) for v in mass.com):
            raise ValueError(f"{group}: invalid mass or centre of mass")


def compute(inputs: Inputs) -> dict[str, Result]:
    """Evaluate all mechanical checks from explicit named design inputs."""

    _validate(inputs)
    results: dict[str, Result] = {}

    _lift(inputs, results)
    _linear_axes(inputs, results)
    _boom(inputs, results)
    _structures(inputs, results)
    _rails(inputs, results)
    _drive(inputs, results)

    stowed = _pose_masses(inputs, False)
    deployed = _pose_masses(inputs, True)

    _stability(inputs, results, "stowed_flat", stowed, 0.0, False)
    _stability(inputs, results, "deployed_flat", deployed, 0.0, False)
    _stability(inputs, results, "deployed_slope", deployed, inputs.slope_degrees, False)
    _stability(inputs, results, "deployed_push", deployed, 0.0, True)
    _stability(inputs, results, "deployed_slope_push", deployed, inputs.slope_degrees, True)

    _caster_load(inputs, results, deployed)
    _battery(inputs, results)
    return results


def main() -> None:
    """Publish a readable report and fail the build on exceeded limits."""

    import sys

    results = compute(Inputs())
    path = Path(__file__).resolve().with_name("loads.csv")

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("name", "value", "unit", "limit", "margin", "ok", "formula"))
        for name, result in results.items():
            writer.writerow(
                (
                    name,
                    f"{result.value:.9g}",
                    result.unit,
                    f"{result.limit:.9g}",
                    f"{result.margin:.9g}",
                    result.ok,
                    result.formula,
                )
            )

    widths = (35, 14, 7, 14, 14, 6)
    header = ("CHECK", "VALUE", "UNIT", "LIMIT", "MARGIN", "OK")
    print(
        f"{header[0]:<{widths[0]}} {header[1]:>{widths[1]}} "
        f"{header[2]:<{widths[2]}} {header[3]:>{widths[3]}} "
        f"{header[4]:>{widths[4]}} {header[5]:>{widths[5]}}"
    )
    print("-" * (sum(widths) + len(widths) - 1))

    for name, result in results.items():
        print(
            f"{name:<{widths[0]}} {result.value:>{widths[1]}.4f} "
            f"{result.unit:<{widths[2]}} {result.limit:>{widths[3]}.4f} "
            f"{result.margin:>{widths[4]}.4f} "
            f"{'PASS' if result.ok else 'FAIL':>{widths[5]}}"
        )

    sys.exit(0 if all(result.ok for result in results.values()) else 1)


if __name__ == "__main__":
    main()
