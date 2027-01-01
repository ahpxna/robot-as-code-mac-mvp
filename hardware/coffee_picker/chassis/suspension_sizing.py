"""Suspension sizing and specification checks for the terrain chassis."""

import numpy as np


# Physical constants and frozen geometry.
G = 9.80665
CORNERS = 4
MASSES_KG = (140.0, 180.0, 230.0, 261.0)
REFERENCE_MASS_KG = 140.0
DESIGN_MASS_KG = 230.0

ARM_M = 0.350
LEVER_M = 0.120
MOTION_RATIO = LEVER_M / ARM_M
MOTION_RATIO_SQ = MOTION_RATIO**2
TRACK_M = 0.680
WHEELBASE_M = 0.880
WHEEL_RADIUS_M = 0.205

WHEEL_RATE_N_MM = 8.2
COIL_RATE_N_MM = 70.0
FREE_LENGTH_M = 0.220
COIL_STROKE_M = 0.050
PASSIVE_BUMP_M = 0.084
PASSIVE_DROOP_M = 0.036
HOLE_DEPTH_M = 0.050
HOLE_LENGTH_M = 0.300
DRIVING_SPEED_M_S = 0.400
LEVEL_ACTUATOR_WHEEL_SPEED_M_S = 0.060
HOLE_CROSSING_TIME_S = HOLE_LENGTH_M / DRIVING_SPEED_M_S
REQUIRED_PASSIVE_DROOP_M = max(
    HOLE_DEPTH_M
    - LEVEL_ACTUATOR_WHEEL_SPEED_M_S * HOLE_CROSSING_TIME_S,
    0.0,
)
BUMP_COIL_TRAVEL_M = 0.029
STROKE_RESERVE_M = 0.002
MAX_STATIC_COIL_SAG_M = (
    COIL_STROKE_M - BUMP_COIL_TRAVEL_M - STROKE_RESERVE_M
)
HEAVY_COIL_RATE_N_MM = 100.0
TOTAL_WHEEL_TRAVEL_M = 0.420
ACTIVE_TRAVEL_M = 0.300
ACTIVE_MIN_M = -0.174
ACTIVE_MAX_M = 0.126

FRONT_PIVOT_X_M = 0.030
REAR_PIVOT_X_M = -0.030
FRONT_SLIDER_LOW_X_M = 0.269
FRONT_SLIDER_HIGH_X_M = 0.175
REAR_SLIDER_OFFSET_M = -0.060
FRONT_SLIDER_Z_M = -0.120
REAR_SLIDER_Z_M = 0.120

DAMPING_RATIO = 0.60
COMPRESSION_FRACTION = 0.40
REBOUND_FRACTION = 0.60

SIDE_SLOPE_DEG = 25.0
CLIMB_DEG = 30.0
BODY_TILT_STANDING_DEG = 2.0
BODY_TILT_CREEPING_DEG = 5.0
COG_HEIGHT_LIMIT_M = 0.300

DROP_M = 0.100
BUMP_ACCEL_G = 2.0
BUMP_STOP_STROKE_M = 0.020
BUMP_STOP_FREE_LENGTH_M = 0.030
BUMP_STOP_RATE_N_MM = 40.0
BUMP_STOP_ENERGY_MARGIN = 1.50

ACTUATOR_PULL_N = 5500.0
ACTUATOR_HOLD_N = 9000.0
ACTUATOR_STROKE_M = 0.150
ACTUATOR_USED_STROKE_M = 0.110
ACTUATOR_RETRACTED_M = 0.300
SLIDER_TRAVEL_M = 0.104
SLIDER_EYE_Y_M = 0.040
ACTUATOR_EYE_Y_M = 0.105
SLIDER_OFFSET_M = ACTUATOR_EYE_Y_M - SLIDER_EYE_Y_M
RAIL_SIZE_MM = 15

SPRING_PRELOAD_M = 0.010
PROGRESSIVE_K2_N_MM2 = 0.0
PROGRESSIVE_K3_N_MM3 = 0.0

ACTUATOR_SPEED_M_S = 0.010
ACTUATOR_DUTY_FACTOR = 1.0
SLIDER_BLOCK_MOMENT_RATING_NM = 400.0

# Numerical solution settings.
ROOT_TOLERANCE = 1e-10
ROOT_ITERATIONS = 120
BUMP_INTEGRATION_STEPS = 512
EPS = 1e-9


def wheel_height(q):
    """Return wheel vertical position relative to the body in metres."""
    return ARM_M * np.sin(q)


def angle_from_height(height_m):
    """Convert wheel displacement to control-arm angle."""
    ratio = height_m / ARM_M
    if abs(ratio) > 1.0:
        raise ValueError("Wheel height exceeds the mechanical arm range.")
    return float(np.arcsin(ratio))


def shock_geometry(q, slider_x_m, rear=False):
    """Calculate shock length and derivatives at a fixed slider position."""
    pivot_x = REAR_PIVOT_X_M if rear else FRONT_PIVOT_X_M
    lever_z = LEVER_M * np.cos(q) * (1.0 if rear else -1.0)
    slider_z = REAR_SLIDER_Z_M if rear else FRONT_SLIDER_Z_M

    lever_x = pivot_x + LEVER_M * np.sin(q)
    dx = slider_x_m - lever_x
    dz = slider_z - lever_z
    length = float(np.hypot(dx, dz))

    dlever_x = LEVER_M * np.cos(q)
    dlever_z = (
        -LEVER_M * np.sin(q)
        if rear
        else LEVER_M * np.sin(q)
    )
    dlength_dq = (
        -dx * dlever_x - dz * dlever_z
    ) / max(length, EPS)

    dh_dq = ARM_M * np.cos(q)
    dlength_dh = dlength_dq / max(dh_dq, EPS)
    compression_ratio = -dlength_dh

    return {
        "length_m": length,
        "compression_m": FREE_LENGTH_M - length,
        "compression_ratio": compression_ratio,
        "dlength_dq": dlength_dq,
        "dlength_dh": dlength_dh,
        "lever_x_m": lever_x,
        "lever_z_m": lever_z,
    }


def spring_force(
    deflection_mm,
    preload_mm=None,
    coil_rate_n_mm=COIL_RATE_N_MM,
):
    """Return spring force including installed preload."""
    if preload_mm is None:
        preload_mm = SPRING_PRELOAD_M * 1000.0

    x = np.asarray(deflection_mm, dtype=float)
    total = np.maximum(x + preload_mm, 0.0)

    return (
        coil_rate_n_mm * total
        + PROGRESSIVE_K2_N_MM2 * total**2
        + PROGRESSIVE_K3_N_MM3 * total**3
    )


def spring_energy(deflection_mm, preload_mm=None):
    """Return spring energy relative to the installed preloaded state."""
    if preload_mm is None:
        preload_mm = SPRING_PRELOAD_M * 1000.0

    x = np.asarray(deflection_mm, dtype=float)
    p = float(preload_mm)
    a = np.maximum(p + x, 0.0)
    p = max(p, 0.0)

    energy_n_mm = (
        0.5 * COIL_RATE_N_MM * (a**2 - p**2)
        + PROGRESSIVE_K2_N_MM2 * (a**3 - p**3) / 3.0
        + PROGRESSIVE_K3_N_MM3 * (a**4 - p**4) / 4.0
    )
    return energy_n_mm / 1000.0


def solve_root(function, lower, upper):
    """Solve a continuous scalar equilibrium equation by bisection."""
    f_lower = float(function(lower))
    f_upper = float(function(upper))

    if f_lower * f_upper > 0.0:
        raise ValueError("Equilibrium root is outside the search interval.")

    for _ in range(ROOT_ITERATIONS):
        middle = 0.5 * (lower + upper)
        f_middle = float(function(middle))

        if abs(f_middle) <= ROOT_TOLERANCE:
            return middle

        if f_lower * f_middle <= 0.0:
            upper = middle
            f_upper = f_middle
        else:
            lower = middle
            f_lower = f_middle

        if upper - lower <= ROOT_TOLERANCE:
            break

    return 0.5 * (lower + upper)


def equilibrium(
    mass_kg,
    slider_x_m=FRONT_SLIDER_LOW_X_M,
    coil_rate_n_mm=COIL_RATE_N_MM,
    preload_mm=SPRING_PRELOAD_M * 1000.0,
):
    """Solve installed-spring equilibrium for a fixed slider and corner load."""
    corner_load = mass_kg * G / CORNERS
    def residual(q):
        geometry = shock_geometry(q, slider_x_m)
        compression_mm = geometry["compression_m"] * 1000.0
        force = float(
            spring_force(compression_mm, preload_mm, coil_rate_n_mm)
        )
        wheel_force = force * geometry["compression_ratio"]
        return wheel_force - corner_load

    q = solve_root(
        residual,
        np.deg2rad(-36.9),
        np.deg2rad(36.9),
    )
    geometry = shock_geometry(q, slider_x_m)
    compression_mm = geometry["compression_m"] * 1000.0
    force = float(
        spring_force(compression_mm, preload_mm, coil_rate_n_mm)
    )

    return {
        "mass_kg": mass_kg,
        "corner_load_n": corner_load,
        "angle_rad": q,
        "angle_deg": float(np.rad2deg(q)),
        "wheel_height_m": wheel_height(q),
        "wheel_height_mm": wheel_height(q) * 1000.0,
        "shock_length_mm": geometry["length_m"] * 1000.0,
        "shock_compression_mm": compression_mm,
        "spring_force_n": force,
        "compression_ratio": geometry["compression_ratio"],
        "wheel_force_n": force * geometry["compression_ratio"],
        "slider_x_m": slider_x_m,
    }


def spring_configuration(mass_kg):
    """Select the spring configuration for the supported mass range."""
    if mass_kg <= 180.0:
        return COIL_RATE_N_MM, SPRING_PRELOAD_M * 1000.0
    return HEAVY_COIL_RATE_N_MM, SPRING_PRELOAD_M * 1000.0


def sag(mass_kg):
    """Calculate loaded ride position using the selected spring configuration."""
    coil_rate, installed_preload = spring_configuration(mass_kg)
    result = equilibrium(
        mass_kg,
        coil_rate_n_mm=coil_rate,
        preload_mm=installed_preload,
    )
    nominal_height_mm = ACTIVE_MAX_M * 1000.0

    return {
        **result,
        "sag_mm": nominal_height_mm - result["wheel_height_mm"],
        "wheel_sag_mm": nominal_height_mm - result["wheel_height_mm"],
        "coil_sag_mm": (
            result["shock_compression_mm"]
            - equilibrium(
                0.001,
                coil_rate_n_mm=coil_rate,
                preload_mm=installed_preload,
            )["shock_compression_mm"]
        ),
    }


def preload(mass_kg=REFERENCE_MASS_KG, target_sag_mm=0.0):
    """Calculate the installed preload required at a specified ride height."""
    target_height = (ACTIVE_MAX_M - target_sag_mm / 1000.0)
    q = angle_from_height(target_height)
    geometry = shock_geometry(q, FRONT_SLIDER_LOW_X_M)
    compression_mm = geometry["compression_m"] * 1000.0

    required_coil_force = (
        mass_kg * G / CORNERS
        / max(geometry["compression_ratio"], EPS)
    )
    required_preload_mm = (
        required_coil_force / COIL_RATE_N_MM
        - compression_mm
    )

    return {
        "required_coil_force_n": required_coil_force,
        "preload_mm": required_preload_mm,
        "installed_preload_mm": SPRING_PRELOAD_M * 1000.0,
        "feasible": required_preload_mm >= 0.0,
        "actual_equilibrium": equilibrium(mass_kg),
    }


def progressive_rate_choice():
    """Compare the specified spring rate with the geometric wheel rate."""
    required = WHEEL_RATE_N_MM / MOTION_RATIO_SQ
    nominal = wheel_rate()
    static = equilibrium(REFERENCE_MASS_KG)
    geometry = shock_geometry(
        static["angle_rad"],
        FRONT_SLIDER_LOW_X_M,
    )

    return {
        "required_coil_n_mm": required,
        "selected_coil_n_mm": COIL_RATE_N_MM,
        "wheel_rate_n_mm": nominal,
        "rate_error_percent": 100.0 * (nominal / WHEEL_RATE_N_MM - 1.0),
        "static_compression_ratio": geometry["compression_ratio"],
        "progressive": (
            PROGRESSIVE_K2_N_MM2 > 0.0
            or PROGRESSIVE_K3_N_MM3 > 0.0
        ),
        "recommendation": (
            "Use a measured rising-rate spring or tuned bump stop "
            "if additional end-stroke resistance is required."
        ),
    }


def wheel_rate(coil_rate_n_mm=COIL_RATE_N_MM):
    """Return nominal wheel rate at the specified motion ratio."""
    return coil_rate_n_mm * MOTION_RATIO_SQ


def fixed_slider_sweep(mass_kg=REFERENCE_MASS_KG):
    """Evaluate passive shock travel around the loaded equilibrium pose."""
    static = equilibrium(mass_kg)
    q_static = static["angle_rad"]

    q_bump = angle_from_height(
        static["wheel_height_m"] + PASSIVE_BUMP_M
    )
    requested_droop_height = (
        static["wheel_height_m"] - PASSIVE_DROOP_M
    )
    q_requested_droop = angle_from_height(requested_droop_height)

    requested_droop_length = shock_geometry(
        q_requested_droop,
        static["slider_x_m"],
    )["length_m"]

    if requested_droop_length > FREE_LENGTH_M:
        q_droop = solve_root(
            lambda q: (
                shock_geometry(q, static["slider_x_m"])["length_m"]
                - FREE_LENGTH_M
            ),
            q_requested_droop,
            q_static,
        )
    else:
        q_droop = q_requested_droop

    reachable_droop_mm = (
        static["wheel_height_m"] - wheel_height(q_droop)
    ) * 1000.0

    positions = (
        ("droop", q_droop),
        ("static", q_static),
        ("bump", q_bump),
    )

    results = {}
    for name, q in positions:
        geometry = shock_geometry(q, static["slider_x_m"])
        compression_mm = geometry["compression_m"] * 1000.0
        results[name] = {
            "angle_deg": float(np.rad2deg(q)),
            "wheel_height_mm": wheel_height(q) * 1000.0,
            "shock_length_mm": geometry["length_m"] * 1000.0,
            "compression_mm": compression_mm,
            "valid": (
                FREE_LENGTH_M - COIL_STROKE_M - EPS
                <= geometry["length_m"]
                <= FREE_LENGTH_M + EPS
            ),
        }

    return {
        "static": static,
        "positions": results,
        "requested_droop_mm": PASSIVE_DROOP_M * 1000.0,
        "reachable_droop_mm": reachable_droop_mm,
        "droop_shortfall_mm": max(
            REQUIRED_PASSIVE_DROOP_M * 1000.0 - reachable_droop_mm,
            0.0,
        ),
        "nominal_droop_reference_mm": PASSIVE_DROOP_M * 1000.0,
        "required_dynamic_droop_mm": REQUIRED_PASSIVE_DROOP_M * 1000.0,
        "minimum_length_mm": min(
            item["shock_length_mm"] for item in results.values()
        ),
        "maximum_length_mm": max(
            item["shock_length_mm"] for item in results.values()
        ),
        "minimum_compression_mm": min(
            item["compression_mm"] for item in results.values()
        ),
        "maximum_compression_mm": max(
            item["compression_mm"] for item in results.values()
        ),
        "valid": all(
            FREE_LENGTH_M - COIL_STROKE_M - EPS
            <= item["shock_length_mm"] / 1000.0
            <= FREE_LENGTH_M + EPS
            for item in results.values()
        ),
    }


def slider_position_for_length(height_m, shock_length_m, rear=False):
    """Calculate slider position for a constant shock eye-to-eye length."""
    q = angle_from_height(height_m)
    pivot_x = REAR_PIVOT_X_M if rear else FRONT_PIVOT_X_M
    lever_x = pivot_x + LEVER_M * np.sin(q)
    lever_z = (
        LEVER_M * np.cos(q)
        if rear
        else -LEVER_M * np.cos(q)
    )
    slider_z = REAR_SLIDER_Z_M if rear else FRONT_SLIDER_Z_M
    dz = slider_z - lever_z
    radicand = shock_length_m**2 - dz**2

    if radicand < 0.0:
        raise ValueError("Shock length cannot reach the slider eye.")

    return lever_x + np.sqrt(radicand)


def rail_travel():
    """Calculate active slider travel independently of shock stroke."""
    reference = equilibrium(REFERENCE_MASS_KG)
    shock_length = reference["shock_length_mm"] / 1000.0

    front_high = slider_position_for_length(
        ACTIVE_MIN_M,
        shock_length,
    )
    front_low = slider_position_for_length(
        ACTIVE_MAX_M,
        shock_length,
    )
    rear_high = slider_position_for_length(
        ACTIVE_MIN_M,
        shock_length,
        rear=True,
    )
    rear_low = slider_position_for_length(
        ACTIVE_MAX_M,
        shock_length,
        rear=True,
    )

    return {
        "shock_length_mm": shock_length * 1000.0,
        "front_high_x_mm": front_high * 1000.0,
        "front_low_x_mm": front_low * 1000.0,
        "rear_high_x_mm": rear_high * 1000.0,
        "rear_low_x_mm": rear_low * 1000.0,
        "front_travel_mm": (front_low - front_high) * 1000.0,
        "rear_travel_mm": (rear_low - rear_high) * 1000.0,
        "required_travel_mm": max(
            front_low - front_high,
            rear_low - rear_high,
        ) * 1000.0,
    }


def damping(mass_kg=REFERENCE_MASS_KG):
    """Calculate critical damping and compression/rebound coefficients."""
    static = equilibrium(mass_kg)
    corner_mass = mass_kg / CORNERS
    wheel_stiffness = WHEEL_RATE_N_MM * 1000.0
    critical_wheel = 2.0 * np.sqrt(corner_mass * wheel_stiffness)
    target_wheel = DAMPING_RATIO * critical_wheel

    ratio = static["compression_ratio"]
    target_coil = target_wheel / max(ratio**2, EPS)

    return {
        "mass_kg": mass_kg,
        "natural_frequency_hz": (
            np.sqrt(wheel_stiffness / corner_mass) / (2.0 * np.pi)
        ),
        "critical_wheel_ns_m": critical_wheel,
        "target_wheel_ns_m": target_wheel,
        "target_coil_ns_m": target_coil,
        "compression_coil_ns_m": target_coil * COMPRESSION_FRACTION,
        "rebound_coil_ns_m": target_coil * REBOUND_FRACTION,
        "compression_ratio": ratio,
    }


def roll_pitch_stiffness():
    """Return spring-only roll and pitch stiffness in Nm/rad."""
    wheel_stiffness = WHEEL_RATE_N_MM * 1000.0
    roll = wheel_stiffness * TRACK_M**2
    pitch = wheel_stiffness * WHEELBASE_M**2

    return {
        "roll_nm_rad": roll,
        "pitch_nm_rad": pitch,
        "roll_nm_deg": roll * np.pi / 180.0,
        "pitch_nm_deg": pitch * np.pi / 180.0,
    }


def actuator_force(
    mass_kg=DESIGN_MASS_KG,
    slope_deg=0.0,
    load_multiplier=1.0,
):
    """Estimate actuator pull from wheel load and motion ratio."""
    normal_load = (
        mass_kg
        * G
        * np.cos(np.deg2rad(slope_deg))
        * load_multiplier
        / CORNERS
    )
    return normal_load / MOTION_RATIO


def side_slope_loads(
    mass_kg=DESIGN_MASS_KG,
    slope_deg=SIDE_SLOPE_DEG,
    cog_height_m=COG_HEIGHT_LIMIT_M,
):
    """Calculate downhill and uphill corner loads on a side slope."""
    theta = np.deg2rad(slope_deg)
    normal_total = mass_kg * G * np.cos(theta)
    transfer = (
        mass_kg * G * np.sin(theta) * cog_height_m / TRACK_M
    )
    downhill = normal_total / 4.0 + transfer / 2.0
    uphill = normal_total / 4.0 - transfer / 2.0

    return {
        "downhill_wheel_n": downhill,
        "uphill_wheel_n": uphill,
        "downhill_actuator_n": downhill / MOTION_RATIO,
        "uphill_actuator_n": uphill / MOTION_RATIO,
        "all_loaded": uphill > 0.0,
        "static_rollover_angle_deg": float(
            np.rad2deg(np.arctan2(TRACK_M / 2.0, cog_height_m))
        ),
    }


def bump_actuator_force(mass_kg=DESIGN_MASS_KG):
    """Estimate peak actuator pull for the assumed vertical acceleration."""
    static_corner = mass_kg * G / CORNERS
    peak_corner = static_corner * (1.0 + BUMP_ACCEL_G)

    return {
        "peak_wheel_load_n": peak_corner,
        "peak_actuator_n": peak_corner / MOTION_RATIO,
    }


def holding_force_power_off(mass_kg=DESIGN_MASS_KG):
    """Estimate unpowered holding loads and rated margins."""
    static_force = actuator_force(mass_kg)
    slope_force = side_slope_loads(mass_kg)["downhill_actuator_n"]
    bump_force = bump_actuator_force(mass_kg)["peak_actuator_n"]

    return {
        "static_n": static_force,
        "slope_n": slope_force,
        "bump_n": bump_force,
        "rated_n": ACTUATOR_HOLD_N,
        "static_margin": ACTUATOR_HOLD_N / max(static_force, EPS),
        "slope_margin": ACTUATOR_HOLD_N / max(slope_force, EPS),
        "bump_margin": ACTUATOR_HOLD_N / max(bump_force, EPS),
    }


def lift_time(
    height_m=ACTIVE_TRAVEL_M,
    actuator_speed_m_s=ACTUATOR_SPEED_M_S,
):
    """Estimate lift time and actuator stroke from active rail movement."""
    rail = rail_travel()
    required_stroke = rail["required_travel_mm"] / 1000.0
    effective_speed = actuator_speed_m_s * ACTUATOR_DUTY_FACTOR

    if effective_speed <= 0.0:
        return {
            "required_stroke_mm": required_stroke * 1000.0,
            "time_s": np.inf,
            "speed_mm_s": 0.0,
            "wheel_speed_mm_s": 0.0,
        }

    return {
        "required_stroke_mm": required_stroke * 1000.0,
        "time_s": required_stroke / effective_speed,
        "speed_mm_s": effective_speed * 1000.0,
        "wheel_speed_mm_s": effective_speed / MOTION_RATIO * 1000.0,
    }


def bump_stop_energy(mass_kg=DESIGN_MASS_KG):
    """Integrate impact, gravity, spring and damper work over passive bump travel."""
    sweep = fixed_slider_sweep(mass_kg)
    static = sweep["static"]
    q_start = static["angle_rad"]
    slider_x = static["slider_x_m"]
    corner_mass = mass_kg / CORNERS

    start = shock_geometry(q_start, slider_x)
    start_compression = start["compression_m"] * 1000.0

    impact_energy = corner_mass * G * DROP_M
    gravity_work = 0.0
    spring_work = 0.0
    damper_work = 0.0
    kinetic_energy = impact_energy

    damper = damping(mass_kg)
    damper_coefficient = damper["compression_coil_ns_m"]
    initial_velocity = np.sqrt(2.0 * G * DROP_M)

    wheel_step = PASSIVE_BUMP_M / BUMP_INTEGRATION_STEPS
    previous_compression = start_compression
    previous_ratio = start["compression_ratio"]

    for index in range(1, BUMP_INTEGRATION_STEPS + 1):
        height = static["wheel_height_m"] + index * wheel_step
        q = angle_from_height(height)
        geometry = shock_geometry(q, slider_x)

        compression = geometry["compression_m"] * 1000.0
        ratio = geometry["compression_ratio"]

        delta_spring = float(
            spring_energy(compression)
            - spring_energy(previous_compression)
        )

        delta_gravity = corner_mass * G * wheel_step

        available_energy = max(
            kinetic_energy + delta_gravity - delta_spring,
            0.0,
        )

        velocity = np.sqrt(
            2.0 * available_energy / corner_mass
        )
        average_ratio = 0.5 * (previous_ratio + ratio)

        delta_damper = (
            damper_coefficient
            * average_ratio**2
            * velocity
            * wheel_step
        )

        delta_damper = min(delta_damper, available_energy)

        kinetic_energy = max(
            available_energy - delta_damper,
            0.0,
        )

        spring_work += delta_spring
        gravity_work += delta_gravity
        damper_work += delta_damper

        previous_compression = compression
        previous_ratio = ratio

    end = shock_geometry(
        angle_from_height(
            static["wheel_height_m"] + PASSIVE_BUMP_M
        ),
        slider_x,
    )

    residual = max(kinetic_energy, 0.0)
    required_capacity = residual * BUMP_STOP_ENERGY_MARGIN

    stop_stroke_mm = BUMP_STOP_STROKE_M * 1000.0
    stop_rate_n_mm = BUMP_STOP_RATE_N_MM
    stop_capacity_j = (
        0.5 * stop_rate_n_mm * stop_stroke_mm**2 / 1000.0
    )
    average_force = stop_capacity_j / BUMP_STOP_STROKE_M
    peak_force = stop_rate_n_mm * stop_stroke_mm

    return {
        "impact_energy_j": impact_energy,
        "gravity_work_j": gravity_work,
        "spring_energy_j": spring_work,
        "damper_work_j": damper_work,
        "residual_energy_j": residual,
        "required_stop_energy_j": required_capacity,
        "stop_stroke_mm": stop_stroke_mm,
        "stop_free_length_mm": BUMP_STOP_FREE_LENGTH_M * 1000.0,
        "stop_rate_n_mm": stop_rate_n_mm,
        "stop_capacity_j": stop_capacity_j,
        "average_stop_force_n": average_force,
        "peak_stop_force_n": peak_force,
        "initial_impact_velocity_m_s": initial_velocity,
        "starting_shock_length_mm": start["length_m"] * 1000.0,
        "ending_shock_length_mm": end["length_m"] * 1000.0,
    }


def slider_block_moment(force_n=ACTUATOR_PULL_N):
    """Calculate slider pitching moment from separated force lines."""
    moment = force_n * SLIDER_OFFSET_M

    return {
        "offset_mm": SLIDER_OFFSET_M * 1000.0,
        "moment_nm": moment,
        "assumed_rating_nm": SLIDER_BLOCK_MOMENT_RATING_NM,
        "required_rating_nm": moment,
    }


def check(name, value, limit, passed, remedy, unit=""):
    """Return a formatted engineering check."""
    return {
        "name": name,
        "value": float(value),
        "limit": float(limit),
        "status": "PASS" if passed else "FAIL",
        "remedy": "-" if passed else remedy,
        "unit": unit,
    }


def checks():
    """Evaluate suspension, actuator, travel and load constraints."""
    rows = []
    add = rows.append

    rate = progressive_rate_choice()
    add(check(
        "Wheel spring rate",
        rate["wheel_rate_n_mm"],
        WHEEL_RATE_N_MM,
        np.isclose(rate["wheel_rate_n_mm"], WHEEL_RATE_N_MM, rtol=0.01),
        f"Use {rate['required_coil_n_mm']:.1f} N/mm coil.",
        "N/mm",
    ))

    sweep_results = {
        mass: fixed_slider_sweep(mass)
        for mass in MASSES_KG
    }

    for mass, sweep in sweep_results.items():
        add(check(
            f"Passive compression at {mass:.0f} kg",
            sweep["maximum_compression_mm"],
            COIL_STROKE_M * 1000.0,
            sweep["maximum_compression_mm"]
            <= COIL_STROKE_M * 1000.0 + EPS,
            "Increase usable shock compression stroke or revise "
            "the fixed-slider geometry.",
            "mm",
        ))
        add(check(
            f"Reachable passive droop at {mass:.0f} kg",
            sweep["reachable_droop_mm"],
            REQUIRED_PASSIVE_DROOP_M * 1000.0,
            sweep["droop_shortfall_mm"] <= EPS,
            f"Increase dynamic passive droop by "
            f"{sweep['droop_shortfall_mm']:.2f} mm. "
            "Verify actuator tracking and passive reserve on the actual terrain profile.",
            "mm",
        ))
        add(check(
            f"Passive shock extension at {mass:.0f} kg",
            sweep["maximum_length_mm"],
            FREE_LENGTH_M * 1000.0,
            sweep["maximum_length_mm"]
            <= FREE_LENGTH_M * 1000.0 + EPS,
            "Move the slider rearward sufficiently to achieve the "
            "specified 36 mm droop without exceeding 220 mm eye length.",
            "mm",
        ))
        add(check(
            f"Minimum eye length at {mass:.0f} kg",
            sweep["minimum_length_mm"],
            (FREE_LENGTH_M - COIL_STROKE_M) * 1000.0,
            sweep["minimum_length_mm"]
            >= (FREE_LENGTH_M - COIL_STROKE_M) * 1000.0 - EPS,
            "Reduce maximum shock compression or select a coilover "
            "with a verified shorter minimum eye-to-eye length.",
            "mm",
        ))

    rail = rail_travel()
    add(check(
        "Active slider rail travel",
        rail["required_travel_mm"],
        SLIDER_TRAVEL_M * 1000.0,
        rail["required_travel_mm"] <= SLIDER_TRAVEL_M * 1000.0,
        "Increase rail travel or revise slider endpoint geometry.",
        "mm",
    ))

    for mass in MASSES_KG:
        result = sag(mass)
        coil_rate, installed_preload = spring_configuration(mass)
        add(check(
            f"Installed-preload coil sag at {mass:.0f} kg",
            result["coil_sag_mm"],
            MAX_STATIC_COIL_SAG_M * 1000.0,
            0.0 <= result["coil_sag_mm"]
            <= MAX_STATIC_COIL_SAG_M * 1000.0,
            "Reduce static coil sag or revise spring preload while "
            "preserving the 50 mm stroke and 32 mm bump allowance.",
            "mm",
        ))

    pre = preload()
    add(check(
        "Installed spring preload",
        pre["installed_preload_mm"],
        COIL_STROKE_M * 1000.0,
        0.0 <= pre["installed_preload_mm"]
        <= COIL_STROKE_M * 1000.0,
        "Reduce installed preload to the smallest nonnegative value "
        "within the 50 mm spring working stroke.",
        "mm",
    ))

    bump = bump_stop_energy()
    add(check(
        "Rubber bump-stop energy capacity",
        bump["stop_capacity_j"],
        bump["required_stop_energy_j"],
        bump["stop_capacity_j"] >= bump["required_stop_energy_j"],
        "Increase rubber stop rate or working compression. "
        f"Minimum required rate: "
        f"{2.0 * bump['required_stop_energy_j'] * 1000.0 / bump['stop_stroke_mm']**2:.2f} N/mm "
        f"over {bump['stop_stroke_mm']:.0f} mm.",
        "J",
    ))

    static_force = actuator_force()
    add(check(
        "Actuator static pull",
        static_force,
        ACTUATOR_PULL_N,
        static_force <= ACTUATOR_PULL_N,
        "Increase actuator pull rating or reduce supported corner load.",
        "N",
    ))

    slope = side_slope_loads()
    add(check(
        "25 deg downhill actuator pull",
        slope["downhill_actuator_n"],
        ACTUATOR_PULL_N,
        slope["downhill_actuator_n"] <= ACTUATOR_PULL_N,
        "Increase actuator pull rating or provide mechanical load sharing.",
        "N",
    ))
    add(check(
        "25 deg uphill wheel contact",
        slope["uphill_wheel_n"],
        0.0,
        slope["all_loaded"],
        "Lower centre of gravity or increase track.",
        "N",
    ))

    bump_force = bump_actuator_force()
    add(check(
        "Bump actuator pull",
        bump_force["peak_actuator_n"],
        ACTUATOR_PULL_N,
        bump_force["peak_actuator_n"] <= ACTUATOR_PULL_N,
        "Increase actuator working pull or isolate bump loads through "
        "the passive suspension.",
        "N",
    ))

    hold = holding_force_power_off()
    for label, key in (
        ("Power-off static hold", "static_n"),
        ("Power-off slope hold", "slope_n"),
        ("Power-off bump hold", "bump_n"),
    ):
        force = hold[key]
        add(check(
            label,
            force,
            ACTUATOR_HOLD_N,
            force <= ACTUATOR_HOLD_N,
            "Increase certified self-locking holding capacity or "
            "provide a fail-safe mechanical lock.",
            "N",
        ))

    lift = lift_time()
    add(check(
        "Active actuator stroke",
        lift["required_stroke_mm"],
        ACTUATOR_USED_STROKE_M * 1000.0,
        lift["required_stroke_mm"] <= ACTUATOR_USED_STROKE_M * 1000.0,
        "Increase usable actuator stroke or revise slider geometry.",
        "mm",
    ))
    add(check(
        "Lift speed / 60 mm/s wheel",
        lift["wheel_speed_mm_s"],
        60.0,
        lift["wheel_speed_mm_s"] <= 60.0,
        "Limit actuator speed to 20.6 mm/s or less.",
        "mm/s",
    ))

    slider = slider_block_moment()
    add(check(
        "Slider block moment",
        slider["moment_nm"],
        slider["assumed_rating_nm"],
        slider["moment_nm"] <= slider["assumed_rating_nm"],
        "Use spaced blocks, dual rails or a verified higher moment rating.",
        "Nm",
    ))

    return rows


def print_table(rows):
    """Print engineering checks and corrective actions."""
    print(
        f"{'CHECK':35s} {'VALUE':>11s} {'LIMIT':>11s} "
        f"{'UNIT':>7s} {'RESULT':>7s}"
    )
    print("-" * 79)

    for row in rows:
        print(
            f"{row['name'][:35]:35s} "
            f"{row['value']:11.2f} "
            f"{row['limit']:11.2f} "
            f"{row['unit']:>7s} "
            f"{row['status']:>7s}"
        )
        if row["status"] == "FAIL":
            print(f"  CHANGE: {row['remedy']}")

    print("-" * 79)
    passed = sum(row["status"] == "PASS" for row in rows)
    print(f"RESULT: {passed}/{len(rows)} checks passed")


def print_summary():
    """Print spring, damping, travel and load calculations."""
    print("SUSPENSION SIZING — SI UNITS")
    print(f"Motion ratio: {MOTION_RATIO:.6f}")
    print(f"Coil rate: {COIL_RATE_N_MM:.2f} N/mm")
    print(f"Nominal wheel rate: {wheel_rate():.3f} N/mm")
    print(f"DESIGN VALUE: nominal_passive_droop = {PASSIVE_DROOP_M * 1000.0:.1f} mm (information)")
    print(f"DESIGN VALUE: hole_crossing_time = {HOLE_CROSSING_TIME_S:.2f} s")
    print(f"DESIGN VALUE: terrain_vertical_speed = {HOLE_DEPTH_M / HOLE_CROSSING_TIME_S * 1000.0:.2f} mm/s")
    print(f"DESIGN VALUE: levelling_wheel_speed = {LEVEL_ACTUATOR_WHEEL_SPEED_M_S * 1000.0:.1f} mm/s")
    print(f"DESIGN VALUE: required_dynamic_passive_droop = {REQUIRED_PASSIVE_DROOP_M * 1000.0:.1f} mm")
    print(f"DESIGN VALUE: maximum_static_coil_sag = {MAX_STATIC_COIL_SAG_M * 1000.0:.1f} mm")
    print(
        f"DESIGN VALUE: light spring = {COIL_RATE_N_MM:.1f} N/mm, "
        f"preload = {SPRING_PRELOAD_M * 1000.0:.1f} mm "
        f"(140–180 kg)"
    )
    print(
        f"DESIGN VALUE: heavy spring = {HEAVY_COIL_RATE_N_MM:.1f} N/mm, "
        f"preload = {SPRING_PRELOAD_M * 1000.0:.1f} mm "
        f"(230–261 kg)"
    )
    print()

    print("INSTALLED-PRELOAD EQUILIBRIUM")
    for mass in MASSES_KG:
        result = sag(mass)
        print(
            f"  {mass:.0f} kg: "
            f"ride height={result['wheel_height_mm']:.2f} mm, "
            f"sag={result['sag_mm']:.2f} mm, "
            f"shock={result['shock_length_mm']:.2f} mm, "
            f"spring force={result['spring_force_n']:.1f} N"
        )
    print()

    print("FIXED-SLIDER PASSIVE SHOCK SWEEP")
    for mass in MASSES_KG:
        result = fixed_slider_sweep(mass)
        print(
            f"  {mass:.0f} kg: reachable droop="
            f"{result['reachable_droop_mm']:.2f} mm reachable; "
            f"{result['required_dynamic_droop_mm']:.2f} mm dynamically required; "
            f"{result['nominal_droop_reference_mm']:.2f} mm nominal reference; "
            f"dynamic shortfall={result['droop_shortfall_mm']:.2f} mm"
        )
    sweep = fixed_slider_sweep()
    print("FIXED-SLIDER SHOCK POSITIONS")
    for name, result in sweep["positions"].items():
        print(
            f"  {name}: shock={result['shock_length_mm']:.2f} mm, "
            f"compression={result['compression_mm']:.2f} mm"
        )
    print()

    rail = rail_travel()
    print("ACTIVE SLIDER TRAVEL")
    print(
        f"  Front: {rail['front_travel_mm']:.2f} mm "
        f"({rail['front_high_x_mm']:.2f} to "
        f"{rail['front_low_x_mm']:.2f} mm)"
    )
    print(
        f"  Rear: {rail['rear_travel_mm']:.2f} mm "
        f"({rail['rear_high_x_mm']:.2f} to "
        f"{rail['rear_low_x_mm']:.2f} mm)"
    )
    print()

    print("DAMPING — 0.60 CRITICAL RATIO")
    print(
        f"Compression/rebound split: "
        f"{COMPRESSION_FRACTION:.0%}/"
        f"{REBOUND_FRACTION:.0%}"
    )
    for mass in MASSES_KG:
        result = damping(mass)
        print(
            f"  {mass:.0f} kg: "
            f"fn={result['natural_frequency_hz']:.2f} Hz, "
            f"compression={result['compression_coil_ns_m']:.0f} Ns/m, "
            f"rebound={result['rebound_coil_ns_m']:.0f} Ns/m"
        )
    print()

    stiffness = roll_pitch_stiffness()
    print("BODY STIFFNESS — SPRINGS ONLY")
    print(f"Roll: {stiffness['roll_nm_rad']:.1f} Nm/rad")
    print(f"Pitch: {stiffness['pitch_nm_rad']:.1f} Nm/rad")
    print()

    slope = side_slope_loads()
    print("25 DEG SIDE SLOPE")
    print(f"Downhill wheel: {slope['downhill_wheel_n']:.1f} N")
    print(f"Uphill wheel: {slope['uphill_wheel_n']:.1f} N")
    print(
        f"Static rollover threshold: "
        f"{slope['static_rollover_angle_deg']:.1f} deg"
    )
    print()

    bump = bump_stop_energy()
    print("ONE-WHEEL 100 MM DROP")
    print(f"Impact energy: {bump['impact_energy_j']:.1f} J")
    print(f"Gravity work: {bump['gravity_work_j']:.1f} J")
    print(f"Spring work: {bump['spring_energy_j']:.1f} J")
    print(f"Damper work: {bump['damper_work_j']:.1f} J")
    print(f"Residual kinetic energy: {bump['residual_energy_j']:.2f} J")
    print(
        f"Required bump-stop capacity: "
        f"{bump['required_stop_energy_j']:.1f} J"
    )
    print(f"Stop free length: {bump['stop_free_length_mm']:.1f} mm")
    print(f"Stop working compression: {bump['stop_stroke_mm']:.1f} mm")
    print(f"Stop rate: {bump['stop_rate_n_mm']:.1f} N/mm")
    print(f"Stop energy capacity: {bump['stop_capacity_j']:.2f} J")
    print(f"Estimated peak stop force: {bump['peak_stop_force_n']:.0f} N")
    print()

    lift = lift_time()
    print("ACTIVE LIFT")
    print(f"300 mm lift time: {lift['time_s']:.1f} s")
    print(
        f"Required actuator stroke: "
        f"{lift['required_stroke_mm']:.2f} mm"
    )
    print()

    slider = slider_block_moment()
    print("SLIDER")
    print(f"Force-line separation: {slider['offset_mm']:.1f} mm")
    print(f"Moment at 4 kN: {slider['moment_nm']:.1f} Nm")
    print()

    print("Active rail travel and fixed-slider passive shock travel")
    print("are evaluated independently. Passive shock limits are")
    print("170 to 220 mm eye-to-eye with 50 mm working stroke.")
    print("Bump energy is integrated over the actual loaded starting pose.")
    print("Damper work uses the compression coefficient and evolving")
    print("wheel velocity. Impact dynamics require physical validation.")
    print()


if __name__ == "__main__":
    print_summary()
    print_table(checks())
