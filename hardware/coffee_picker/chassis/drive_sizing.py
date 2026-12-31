"""Traction, steering, braking, and energy sizing for the terrain chassis."""

import numpy as np


# Geometry and mass
GRAVITY = 9.80665
MASS_EMPTY_KG = 180.0
PAYLOAD_KG = 50.0
MASS_DESIGN_KG = MASS_EMPTY_KG + PAYLOAD_KG
MASS_LIGHT_KG = 140.0
WHEEL_COUNT = 4
WHEEL_RADIUS_M = 0.205
WHEEL_WIDTH_M = 0.110
WHEELBASE_M = 0.880
TRACK_M = 0.680
COG_HEIGHT_M = 0.300
STEP_HEIGHT_M = 0.150

# Terrain and operating targets
CLIMB_DEG = 30.0
SIDE_SLOPE_DEG = 25.0
MAX_STEER_DEG = 45.0
MAX_SPEED_MPS = 0.83
CREEP_SPEED_MPS = 0.20
ROLLING_RESISTANCE_FIRM = 0.04
ROLLING_RESISTANCE_WET = 0.12
SOIL_FRICTION_FIRM = 0.80
SOIL_FRICTION_WET = 0.55
DRIVETRAIN_EFFICIENCY = 0.85

# Bekker pressure-sinkage model:
# p = (kc / b + kphi) * z**n
# Illustrative literature-scale values, not measured site parameters.
# kc units: N/m**(n+1)
# kphi units: N/m**(n+2)
# These must be measured for the actual wet coffee-field soil.
BEKKER_KC = 15_000.0
BEKKER_KPHI = 250_000.0
BEKKER_N = 1.10
SOIL_CONTACT_LENGTH_M = 0.180
SOIL_SINKAGE_LIMIT_M = 0.100

# Motor and gearing
MOTOR_VOLTAGE_V = 48.0
MOTOR_POWER_W = 500.0
WHEEL_TORQUE_CONT_NM = 80.0
WHEEL_TORQUE_PEAK_NM = 160.0
STEERING_TORQUE_LIMIT_NM = 60.0
MOTOR_BASE_RPM = 3000.0
GEAR_EFFICIENCY = 0.90
BRAKE_SAFETY_FACTOR = 1.50

# Steering at standstill, 4.00-8 tyre
STEERING_NORMAL_LOAD_N = 600.0
STEERING_FRICTION_COEFFICIENT = 0.80
STEERING_PATCH_LENGTH_M = 0.160
STEERING_BEARING_TORQUE_NM = 3.0
STEERING_GEAR_EFFICIENCY = 0.85

# Battery and duty cycle
BATTERY_COUNT = 2
BATTERY_VOLTAGE_V = 51.2
BATTERY_CAPACITY_AH = 20.0
BATTERY_USABLE_FRACTION = 0.80
BATTERY_TO_DC_EFFICIENCY = 0.95
AUXILIARY_POWER_W = 40.0
STEERING_AVERAGE_POWER_W = 20.0
ACTUATOR_AVERAGE_POWER_W = 30.0
DRIVE_IDLE_POWER_W = 20.0
OPERATING_HOURS = (6.0, 8.0)

# Time fractions: climbing, wet-soil travel, firm travel, stationary.
DUTY_CYCLE = {
    "climb": 0.10,
    "wet": 0.25,
    "firm": 0.35,
    "stationary": 0.30,
}


def degrees(value):
    """Convert degrees to radians."""
    return float(np.deg2rad(value))


def wheel_rpm(speed_mps):
    """Calculate wheel rotational speed."""
    return speed_mps * 60.0 / (2.0 * np.pi * WHEEL_RADIUS_M)


def wheel_torque(force_n):
    """Distribute longitudinal force equally among four wheels."""
    return force_n * WHEEL_RADIUS_M / WHEEL_COUNT


def wheel_power(force_n, speed_mps):
    """Calculate mechanical power per wheel."""
    return force_n * speed_mps / WHEEL_COUNT


def traction_case(mass_kg, slope_deg, rolling_coefficient, speed_mps):
    """Calculate steady uphill traction without acceleration."""
    angle = degrees(slope_deg)
    normal = mass_kg * GRAVITY * np.cos(angle)
    gravity_force = mass_kg * GRAVITY * np.sin(angle)
    rolling_force = rolling_coefficient * normal
    required_force = gravity_force + rolling_force
    friction_needed = required_force / normal

    return {
        "normal_n": normal,
        "gravity_n": gravity_force,
        "rolling_n": rolling_force,
        "force_n": required_force,
        "torque_nm": wheel_torque(required_force),
        "power_w": wheel_power(required_force, speed_mps),
        "rpm": wheel_rpm(speed_mps),
        "mu_required": friction_needed,
    }


def side_slope_case(mass_kg, slope_deg, rolling_coefficient):
    """Calculate crab correction and lateral grip requirements."""
    angle = degrees(slope_deg)
    weight = mass_kg * GRAVITY
    normal = weight * np.cos(angle)
    lateral_force = weight * np.sin(angle)
    rolling_force = rolling_coefficient * normal

    correction_deg = float(
        np.rad2deg(np.arctan2(lateral_force, rolling_force))
    )

    crab_feasible = correction_deg <= MAX_STEER_DEG

    # A crab angle alone does not cancel gravity-driven sideslip.
    # This is the idealized wheel-force direction needed to hold
    # a constant-speed line across the slope.
    combined_force = float(np.hypot(lateral_force, rolling_force))

    return {
        "normal_n": normal,
        "lateral_n": lateral_force,
        "rolling_n": rolling_force,
        "combined_n": combined_force,
        "mu_lateral": lateral_force / normal,
        "mu_combined": combined_force / normal,
        "ideal_crab_deg": correction_deg,
        "crab_feasible": crab_feasible,
        "torque_nm": wheel_torque(combined_force),
        "uphill_torque_nm": wheel_torque(lateral_force),
    }


def step_case(mass_kg, step_height_m):
    """Estimate quasi-static wheel torque to climb a sharp step."""
    radius = WHEEL_RADIUS_M

    if not 0.0 < step_height_m < radius:
        raise ValueError("Step height must be between zero and wheel radius.")

    # Wheel pivots around the step corner.
    # Horizontal lever arm of the wheel load about that corner.
    horizontal_arm = float(
        np.sqrt(2.0 * radius * step_height_m - step_height_m**2)
    )
    vertical_arm = radius - step_height_m

    # One axle encounters the step; its two wheels carry half
    # the vehicle weight. Equal left/right axle loading assumed.
    normal_per_step_wheel = mass_kg * GRAVITY / WHEEL_COUNT

    # Wheel torque about the step corner from the vertical load.
    required_torque = normal_per_step_wheel * horizontal_arm

    # Equivalent horizontal axle force at the step corner.
    required_horizontal_force = (
        normal_per_step_wheel * horizontal_arm / vertical_arm
    )

    # Tangential contact force required at wheel radius.
    tangential_force = required_torque / radius

    # Effective friction requirement at the corner.
    # This is a simplified ratio, not a full contact solution.
    friction_needed = horizontal_arm / vertical_arm

    return {
        "horizontal_arm_m": horizontal_arm,
        "vertical_arm_m": vertical_arm,
        "normal_per_wheel_n": normal_per_step_wheel,
        "torque_nm": required_torque,
        "horizontal_force_n": required_horizontal_force,
        "tangential_force_n": tangential_force,
        "mu_required": friction_needed,
    }


def bekker_sinkage(normal_load_n):
    """Estimate wet-soil sinkage using a rectangular contact patch."""
    width = WHEEL_WIDTH_M
    length = SOIL_CONTACT_LENGTH_M
    area = width * length
    pressure = normal_load_n / area

    modulus = BEKKER_KC / width + BEKKER_KPHI
    sinkage = (pressure / modulus) ** (1.0 / BEKKER_N)

    return {
        "pressure_pa": pressure,
        "sinkage_m": sinkage,
        "contact_area_m2": area,
        "within_limit": sinkage <= SOIL_SINKAGE_LIMIT_M,
    }


def wet_soil_case(mass_kg, speed_mps):
    """Estimate rolling and compaction resistance on wet soil."""
    normal_per_wheel = mass_kg * GRAVITY / WHEEL_COUNT
    sinkage = bekker_sinkage(normal_per_wheel)

    z = sinkage["sinkage_m"]
    width = WHEEL_WIDTH_M

    # Bekker compaction resistance for an idealized rigid wheel:
    # Rc = b * (kc/b + kphi) * z**(n+1) / (n+1).
    # This is separate from baseline rolling resistance.
    modulus = BEKKER_KC / width + BEKKER_KPHI
    compaction_per_wheel = (
        width * modulus * z ** (BEKKER_N + 1.0)
        / (BEKKER_N + 1.0)
    )

    baseline_rolling = (
        ROLLING_RESISTANCE_WET * mass_kg * GRAVITY
    )
    total_force = (
        baseline_rolling + WHEEL_COUNT * compaction_per_wheel
    )

    return {
        **sinkage,
        "compaction_per_wheel_n": compaction_per_wheel,
        "baseline_rolling_n": baseline_rolling,
        "force_n": total_force,
        "torque_nm": wheel_torque(total_force),
        "power_w": wheel_power(total_force, speed_mps),
        "rpm": wheel_rpm(speed_mps),
        "mu_required": total_force / (mass_kg * GRAVITY),
    }


def steering_case(normal_load_n):
    """Estimate steering torque for a zero-scrub tyre at rest."""
    width = WHEEL_WIDTH_M
    length = STEERING_PATCH_LENGTH_M

    # Uniform-pressure rectangular contact patch.
    # Numerically integrate frictional moment about its centre.
    # The kingpin passes through the wheel centre, so there is
    # no additional scrub-radius moment.
    samples = 301
    x = np.linspace(-length / 2.0, length / 2.0, samples)
    y = np.linspace(-width / 2.0, width / 2.0, samples)

    xx, yy = np.meshgrid(x, y, indexing="ij")
    radius = np.hypot(xx, yy)

    mean_radius = float(np.mean(radius))
    tyre_moment = (
        STEERING_FRICTION_COEFFICIENT
        * normal_load_n
        * mean_radius
    )

    output_torque = tyre_moment + STEERING_BEARING_TORQUE_NM
    motor_torque = output_torque / STEERING_GEAR_EFFICIENCY

    return {
        "mean_patch_radius_m": mean_radius,
        "tyre_torque_nm": tyre_moment,
        "output_torque_nm": output_torque,
        "motor_torque_nm": motor_torque,
    }


def brake_case(mass_kg, slope_deg):
    """Size each fail-safe wheel brake for static uphill holding."""
    angle = degrees(slope_deg)
    downslope_force = mass_kg * GRAVITY * np.sin(angle)

    nominal_torque = wheel_torque(downslope_force)
    required_torque = nominal_torque * BRAKE_SAFETY_FACTOR

    return {
        "downslope_force_n": downslope_force,
        "nominal_nm": nominal_torque,
        "required_nm": required_torque,
        "total_nm": required_torque * WHEEL_COUNT,
    }


def gearing_case():
    """Calculate reduction needed for the specified wheel speed."""
    output_rpm = wheel_rpm(MAX_SPEED_MPS)
    ratio = MOTOR_BASE_RPM / output_rpm

    required_motor_torque = (
        WHEEL_TORQUE_CONT_NM / (ratio * GEAR_EFFICIENCY)
    )

    motor_base_torque = (
        MOTOR_POWER_W * 60.0
        / (2.0 * np.pi * MOTOR_BASE_RPM)
    )

    return {
        "wheel_rpm": output_rpm,
        "ratio": ratio,
        "motor_torque_required_nm": required_motor_torque,
        "motor_base_torque_nm": motor_base_torque,
        "wheel_torque_from_power_nm": (
            motor_base_torque * ratio * GEAR_EFFICIENCY
        ),
    }


def electrical_drive_power(mechanical_power_w):
    """Convert total wheel mechanical power to battery demand."""
    return mechanical_power_w / DRIVETRAIN_EFFICIENCY


def energy_case(mass_kg):
    """Estimate energy demand for the stated operating duty cycle."""
    if not np.isclose(sum(DUTY_CYCLE.values()), 1.0):
        raise ValueError("Duty-cycle fractions must sum to one.")

    climb = traction_case(
        mass_kg,
        CLIMB_DEG,
        ROLLING_RESISTANCE_FIRM,
        CREEP_SPEED_MPS,
    )
    wet = wet_soil_case(mass_kg, CREEP_SPEED_MPS)
    firm = traction_case(
        mass_kg,
        0.0,
        ROLLING_RESISTANCE_FIRM,
        MAX_SPEED_MPS,
    )

    driving_power = {
        "climb": electrical_drive_power(
            climb["power_w"] * WHEEL_COUNT
        ),
        "wet": electrical_drive_power(
            wet["power_w"] * WHEEL_COUNT
        ),
        "firm": electrical_drive_power(
            firm["power_w"] * WHEEL_COUNT
        ),
        "stationary": DRIVE_IDLE_POWER_W,
    }

    average_drive_power = sum(
        DUTY_CYCLE[mode] * power
        for mode, power in driving_power.items()
    )

    average_auxiliary_power = (
        AUXILIARY_POWER_W
        + STEERING_AVERAGE_POWER_W
        + ACTUATOR_AVERAGE_POWER_W
    )

    average_power = average_drive_power + average_auxiliary_power

    nominal_energy_wh = (
        BATTERY_COUNT * BATTERY_VOLTAGE_V * BATTERY_CAPACITY_AH
    )

    usable_energy_wh = (
        nominal_energy_wh
        * BATTERY_USABLE_FRACTION
        * BATTERY_TO_DC_EFFICIENCY
    )

    required_energy_wh = {
        hours: average_power * hours
        for hours in OPERATING_HOURS
    }

    return {
        "mode_power_w": driving_power,
        "average_drive_power_w": average_drive_power,
        "average_auxiliary_power_w": average_auxiliary_power,
        "average_power_w": average_power,
        "nominal_energy_wh": nominal_energy_wh,
        "usable_energy_wh": usable_energy_wh,
        "required_energy_wh": required_energy_wh,
        "runtime_h": usable_energy_wh / average_power,
    }


def status(required, available):
    """Return the capacity comparison result."""
    return "PASS" if required <= available else "FAIL"


def print_case(name, case, torque_limit_nm, friction_available):
    """Print a traction case and its capacity checks."""
    print(f"\n{name}")
    print(f"  Required force:       {case['force_n']:9.1f} N")
    print(f"  Required wheel torque:{case['torque_nm']:9.1f} Nm")
    print(f"  Wheel speed:          {case['rpm']:9.1f} rpm")
    print(f"  Power per wheel:      {case['power_w']:9.1f} W")
    print(f"  Required friction:    {case['mu_required']:9.3f}")
    print(
        f"  Torque:               "
        f"{status(case['torque_nm'], torque_limit_nm)}"
    )
    print(
        f"  Motor power:          "
        f"{status(case['power_w'], MOTOR_POWER_W)}"
    )
    print(
        f"  Available friction:   "
        f"{status(case['mu_required'], friction_available)}"
    )


def main():
    """Print chassis traction and motor sizing results."""
    mass = MASS_DESIGN_KG

    climb = traction_case(
        mass,
        CLIMB_DEG,
        ROLLING_RESISTANCE_FIRM,
        CREEP_SPEED_MPS,
    )
    side = side_slope_case(
        mass,
        SIDE_SLOPE_DEG,
        ROLLING_RESISTANCE_FIRM,
    )
    step = step_case(mass, STEP_HEIGHT_M)
    wet = wet_soil_case(mass, CREEP_SPEED_MPS)
    steering = steering_case(STEERING_NORMAL_LOAD_N)
    brake = brake_case(mass, CLIMB_DEG)
    gearing = gearing_case()
    energy = energy_case(mass)

    print("=" * 64)
    print("TERRAIN CHASSIS: DRIVE AND TRACTION SIZING")
    print("=" * 64)

    print(f"Design mass:             {mass:.0f} kg")
    print(f"Wheel radius:            {WHEEL_RADIUS_M:.3f} m")
    print(f"Wheel count:             {WHEEL_COUNT}")
    print(f"Maximum speed:           {MAX_SPEED_MPS:.2f} m/s")
    print(f"Creep speed:             {CREEP_SPEED_MPS:.2f} m/s")
    print(f"Motor rating:            {MOTOR_POWER_W:.0f} W/wheel")
    print(
        f"Wheel torque rating:     "
        f"{WHEEL_TORQUE_CONT_NM:.0f} continuous / "
        f"{WHEEL_TORQUE_PEAK_NM:.0f} peak Nm"
    )

    print_case(
        "30 DEGREE CLIMB",
        climb,
        WHEEL_TORQUE_CONT_NM,
        SOIL_FRICTION_FIRM,
    )

    print("\n25 DEGREE SIDE SLOPE")
    print(f"  Lateral gravity:       {side['lateral_n']:9.1f} N")
    print(f"  Normal force:          {side['normal_n']:9.1f} N")
    print(f"  Lateral friction mu:   {side['mu_lateral']:9.3f}")
    print(f"  Combined friction mu:  {side['mu_combined']:9.3f}")
    print(f"  Ideal crab correction: {side['ideal_crab_deg']:9.1f} deg")
    print(
        f"  Steering angle limit:  "
        f"{status(side['ideal_crab_deg'], MAX_STEER_DEG)}"
    )
    print(
        f"  Lateral grip:          "
        f"{status(side['mu_combined'], SOIL_FRICTION_FIRM)}"
    )
    print(
        f"  Combined wheel torque: {side['torque_nm']:8.1f} Nm"
    )
    print(
        "  Note: crab steering cannot eliminate gravity-driven "
        "sideslip."
    )
    print(
        "  Lateral tyre forces and roll stability require "
        "separate validation."
    )

    print("\n150 MM SHARP STEP: ONE AXLE")
    print(f"  Step height:           {STEP_HEIGHT_M:.3f} m")
    print(
        f"  Load per step wheel:   "
        f"{step['normal_per_wheel_n']:.1f} N"
    )
    print(
        f"  Required wheel torque: {step['torque_nm']:.1f} Nm"
    )
    print(
        f"  Equivalent axle force: {step['horizontal_force_n']:.1f} N"
    )
    print(
        f"  Required friction:     {step['mu_required']:.3f}"
    )
    print(
        f"  Continuous torque:     "
        f"{status(step['torque_nm'], WHEEL_TORQUE_CONT_NM)}"
    )
    print(
        f"  Peak torque:           "
        f"{status(step['torque_nm'], WHEEL_TORQUE_PEAK_NM)}"
    )
    print(
        f"  Corner friction:       "
        f"{status(step['mu_required'], SOIL_FRICTION_FIRM)}"
    )
    print(
        "  Assumptions: rigid sharp edge, quasi-static motion, "
        "equal axle loading."
    )
    print(
        "  Suspension load transfer, tyre deformation and "
        "edge geometry are excluded."
    )

    print_case(
        "WET SOIL: BEKKER SINKAGE AND ROLLING RESISTANCE",
        wet,
        WHEEL_TORQUE_CONT_NM,
        SOIL_FRICTION_WET,
    )
    print(f"  Sinkage:               {wet['sinkage_m'] * 1000:.1f} mm")
    print(f"  Contact pressure:      {wet['pressure_pa'] / 1000:.1f} kPa")
    print(
        f"  Compaction per wheel:  "
        f"{wet['compaction_per_wheel_n']:.1f} N"
    )
    print(
        f"  Sinkage model limit:   "
        f"{'PASS' if wet['within_limit'] else 'FAIL'}"
    )
    print(
        f"  Bekker kc:             {BEKKER_KC:.0f} "
        f"N/m^(n+1)"
    )
    print(
        f"  Bekker kphi:           {BEKKER_KPHI:.0f} "
        f"N/m^(n+2)"
    )
    print(f"  Bekker n:              {BEKKER_N:.2f}")
    print(
        f"  Assumed contact length:{SOIL_CONTACT_LENGTH_M:.3f} m"
    )
    print(
        "  Literature-scale soil parameters are illustrative, "
        "not site measurements."
    )
    print(
        "  Measure kc, kphi, n, contact geometry and traction "
        "on actual wet soil."
    )
    print(
        "  Rectangular-patch approximation; rutting and "
        "shear-slip losses excluded."
    )

    print("\nSTEERING AT STANDSTILL")
    print(f"  Tyre normal load:      {STEERING_NORMAL_LOAD_N:.1f} N")
    print(
        f"  Mean contact radius:   "
        f"{steering['mean_patch_radius_m'] * 1000:.1f} mm"
    )
    print(
        f"  Tyre friction torque:  "
        f"{steering['tyre_torque_nm']:.1f} Nm"
    )
    print(
        f"  Required output torque:{steering['output_torque_nm']:.1f} Nm"
    )
    print(
        f"  Motor-side equivalent: {steering['motor_torque_nm']:.1f} Nm"
    )
    print(
        f"  60 Nm steering output: "
        f"{status(steering['output_torque_nm'], STEERING_TORQUE_LIMIT_NM)}"
    )
    print(
        "  Assumes zero scrub, uniform patch pressure and "
        "stated bearing losses."
    )

    print("\nFAIL-SAFE BRAKE: 30 DEGREE CLIMB")
    print(
        f"  Nominal per wheel:     {brake['nominal_nm']:.1f} Nm"
    )
    print(f"  Safety factor:         {BRAKE_SAFETY_FACTOR:.2f}")
    print(
        f"  Required per wheel:    {brake['required_nm']:.1f} Nm"
    )
    print(
        f"  Total holding torque:  {brake['total_nm']:.1f} Nm"
    )
    print(
        "  Brake PASS/FAIL:       NOT RATED "
        "(brake holding capacity unspecified)"
    )
    print(
        "  Four equally loaded, engaged brakes assumed; "
        "tyre-ground grip is also required."
    )

    print("\nMOTOR SPEED AND GEAR RATIO")
    print(
        f"  Wheel speed:           {gearing['wheel_rpm']:.1f} rpm"
    )
    print(f"  Motor base speed:      {MOTOR_BASE_RPM:.0f} rpm")
    print(f"  Required reduction:    {gearing['ratio']:.2f}:1")
    print(
        f"  Motor base torque:     "
        f"{gearing['motor_base_torque_nm']:.2f} Nm"
    )
    print(
        f"  Motor torque for 80 Nm:"
        f"{gearing['motor_torque_required_nm']:.2f} Nm"
    )
    print(
        f"  Output at 500 W base:  "
        f"{gearing['wheel_torque_from_power_nm']:.1f} Nm"
    )
    print(
        f"  80 Nm at base speed:   "
        f"{status(gearing['motor_torque_required_nm'], gearing['motor_base_torque_nm'])}"
    )
    print(
        "  Motor base rpm and gear efficiency are assumptions; "
        "verify the torque-speed curve."
    )
    print(
        "  The 80 Nm continuous rating cannot be assumed "
        "available at every rpm."
    )

    print("\nBATTERY ENERGY AND OPERATING TIME")
    print(
        f"  Battery arrangement:   "
        f"{BATTERY_COUNT} x {BATTERY_VOLTAGE_V:.1f} V "
        f"{BATTERY_CAPACITY_AH:.0f} Ah"
    )
    print(
        f"  Nominal stored energy: {energy['nominal_energy_wh']:.1f} Wh"
    )
    print(
        f"  Usable DC energy:      {energy['usable_energy_wh']:.1f} Wh"
    )

    print("  Duty cycle:")
    for mode, fraction in DUTY_CYCLE.items():
        print(
            f"    {mode:12s} {fraction * 100:5.1f}% "
            f"at {energy['mode_power_w'][mode]:7.1f} W drive input"
        )

    print(
        f"  Average drive input:   "
        f"{energy['average_drive_power_w']:.1f} W"
    )
    print(
        f"  Average auxiliaries:   "
        f"{energy['average_auxiliary_power_w']:.1f} W"
    )
    print(
        f"  Average total power:   "
        f"{energy['average_power_w']:.1f} W"
    )

    for hours, required_wh in energy["required_energy_wh"].items():
        print(
            f"  {hours:.0f} h energy required:    "
            f"{required_wh:.1f} Wh  "
            f"{status(required_wh, energy['usable_energy_wh'])}"
        )

    print(
        f"  Estimated runtime:     {energy['runtime_h']:.2f} h"
    )
    print(
        "  Duty-cycle energy excludes harvesting machinery, "
        "transients and battery aging."
    )
    print(
        "  Battery wiring, BMS current limits and voltage "
        "compatibility require verification."
    )

    print("\nDESIGN CONFLICTS AND VALIDATION")
    print(
        "  500 W is a per-motor rating; torque and power "
        "must both satisfy the same operating point."
    )
    print(
        "  Step torque is a quasi-static estimate, not a "
        "dynamic obstacle-climbing guarantee."
    )
    print(
        "  Side-slope traction does not establish roll-over "
        "safety or four-wheel contact."
    )
    print(
        "  Bekker values, tyre friction and steering contact "
        "patch require physical measurements."
    )
    print(
        "  Brake capacity is unspecified; no unconditional "
        "holding PASS can be issued."
    )


if __name__ == "__main__":
    main()
