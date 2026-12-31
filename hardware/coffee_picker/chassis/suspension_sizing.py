
"""Suspension sizing and specification checks for the terrain chassis."""

import numpy as np


# Geometry and design loads (SI units).
G = 9.80665
CORNERS = 4
MASSES_KG = (140.0, 180.0, 230.0)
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
COIL_STROKE_M = 0.045
PASSIVE_BUMP_M = 0.084
PASSIVE_DROOP_M = 0.036
TOTAL_WHEEL_TRAVEL_M = 0.420
ACTIVE_TRAVEL_M = 0.300
ACTIVE_MIN_M = -0.174
ACTIVE_MAX_M = 0.126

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
BUMP_STATIC_FRACTION = 0.50
BUMP_STOP_STROKE_M = 0.020
BUMP_STOP_ENERGY_MARGIN = 1.50

ACTUATOR_PULL_N = 4000.0
ACTUATOR_HOLD_N = 9000.0
ACTUATOR_STROKE_M = 0.150
ACTUATOR_USED_STROKE_M = 0.110
ACTUATOR_RETRACTED_M = 0.300
SLIDER_TRAVEL_M = 0.103
SLIDER_EYE_Y_M = 0.040
ACTUATOR_EYE_Y_M = 0.105
SLIDER_OFFSET_M = ACTUATOR_EYE_Y_M - SLIDER_EYE_Y_M
RAIL_SIZE_MM = 15

# The specification does not define these catalogue properties.
# Values here are explicit design assumptions, not verified ratings.
ACTUATOR_SPEED_M_S = 0.010
ACTUATOR_DUTY_FACTOR = 1.0
SLIDER_BLOCK_MOMENT_RATING_NM = 100.0
SPRING_PRELOAD_M = 0.010
PROGRESSIVE_K2_N_MM2 = 0.0
PROGRESSIVE_K3_N_MM3 = 0.0

EPS = 1e-9


def wheel_rate(coil_rate_n_mm=COIL_RATE_N_MM):
    """Return wheel rate in N/mm at the nominal motion ratio."""
    return coil_rate_n_mm * MOTION_RATIO_SQ


def coil_rate_for_wheel_rate(rate_n_mm=WHEEL_RATE_N_MM):
    """Return the coil rate needed for the specified wheel rate."""
    return rate_n_mm / MOTION_RATIO_SQ


def spring_force(deflection_mm, preload_mm=SPRING_PRELOAD_M * 1000):
    """Return coil force in N using a progressive spring polynomial."""
    x = np.maximum(np.asarray(deflection_mm, dtype=float), 0.0)
    p = max(float(preload_mm), 0.0)
    return (
        COIL_RATE_N_MM * (p + x)
        + PROGRESSIVE_K2_N_MM2 * (p + x) ** 2
        + PROGRESSIVE_K3_N_MM3 * (p + x) ** 3
    )


def spring_energy(deflection_mm):
    """Return incremental spring energy in joules after preload."""
    x = np.maximum(np.asarray(deflection_mm, dtype=float), 0.0)
    p = SPRING_PRELOAD_M * 1000.0
    a = p + x
    energy_n_mm = (
        0.5 * COIL_RATE_N_MM * (a**2 - p**2)
        + PROGRESSIVE_K2_N_MM2 * (a**3 - p**3) / 3.0
        + PROGRESSIVE_K3_N_MM3 * (a**4 - p**4) / 4.0
    )
    return energy_n_mm / 1000.0


def sag(mass_kg):
    """Return wheel and coil sag in mm for four equal sprung corners."""
    corner_force = mass_kg * G / CORNERS
    wheel_mm = corner_force / WHEEL_RATE_N_MM
    return {
        "mass_kg": mass_kg,
        "corner_load_n": corner_force,
        "wheel_sag_mm": wheel_mm,
        "coil_sag_mm": wheel_mm * MOTION_RATIO,
    }


def preload(mass_kg=REFERENCE_MASS_KG, target_sag_mm=36.0):
    """Return preload needed to support the mass at a target sag."""
    load = mass_kg * G / CORNERS
    required_coil_force = load / MOTION_RATIO
    target_coil_mm = target_sag_mm * MOTION_RATIO
    preload_mm = required_coil_force / COIL_RATE_N_MM - target_coil_mm
    return {
        "required_coil_force_n": required_coil_force,
        "preload_mm": preload_mm,
        "preload_force_n": max(preload_mm, 0.0) * COIL_RATE_N_MM,
        "feasible": preload_mm >= 0.0,
    }


def progressive_rate_choice():
    """Compare the specified linear coil with a progressive alternative."""
    required = coil_rate_for_wheel_rate()
    available = COIL_RATE_N_MM
    nominal = wheel_rate()
    required_travel_mm = PASSIVE_BUMP_M * MOTION_RATIO * 1000.0

    return {
        "required_coil_n_mm": required,
        "selected_coil_n_mm": available,
        "wheel_rate_n_mm": nominal,
        "rate_error_percent": 100.0 * (nominal / WHEEL_RATE_N_MM - 1.0),
        "bump_coil_travel_mm": required_travel_mm,
        "progressive": (
            PROGRESSIVE_K2_N_MM2 > 0.0
            or PROGRESSIVE_K3_N_MM3 > 0.0
        ),
        "recommendation": (
            "Use a measured rising-rate spring or a tuned bump stop "
            "if additional end-stroke resistance is required."
        ),
    }


def bump_stop_energy(mass_kg=DESIGN_MASS_KG):
    """Estimate one-wheel drop energy and required bump-stop capacity."""
    corner_mass = mass_kg / CORNERS
    impact_energy = corner_mass * G * DROP_M

    available_coil_mm = PASSIVE_BUMP_M * MOTION_RATIO * 1000.0
    stored_energy = float(spring_energy(available_coil_mm))
    preload_work = float(spring_force(0.0)) * (
        available_coil_mm / 1000.0
    )

    # Preload work is included in the total spring-energy increment.
    # A conservative calculation credits only energy above preload work.
    incremental_energy = max(stored_energy - preload_work, 0.0)
    residual = max(impact_energy - incremental_energy, 0.0)
    required_capacity = residual * BUMP_STOP_ENERGY_MARGIN

    stop_stroke_mm = BUMP_STOP_STROKE_M * 1000.0
    average_force = required_capacity / BUMP_STOP_STROKE_M
    peak_force = 2.0 * average_force

    return {
        "impact_energy_j": impact_energy,
        "spring_energy_j": incremental_energy,
        "residual_energy_j": residual,
        "required_stop_energy_j": required_capacity,
        "stop_stroke_mm": stop_stroke_mm,
        "average_stop_force_n": average_force,
        "peak_stop_force_n": peak_force,
    }


def damping(mass_kg=REFERENCE_MASS_KG):
    """Calculate critical, compression and rebound damping coefficients."""
    corner_mass = mass_kg / CORNERS
    wheel_stiffness = WHEEL_RATE_N_MM * 1000.0
    critical_wheel = 2.0 * np.sqrt(corner_mass * wheel_stiffness)
    target_wheel = DAMPING_RATIO * critical_wheel
    target_coil = target_wheel / MOTION_RATIO_SQ

    return {
        "mass_kg": mass_kg,
        "natural_frequency_hz": (
            np.sqrt(wheel_stiffness / corner_mass) / (2.0 * np.pi)
        ),
        "critical_wheel_ns_m": critical_wheel,
        "target_wheel_ns_m": target_wheel,
        "target_coil_ns_m": target_coil,
        "compression_coil_ns_m": (
            target_coil * COMPRESSION_FRACTION
        ),
        "rebound_coil_ns_m": target_coil * REBOUND_FRACTION,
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
    """Estimate actuator pull from corner wheel load and motion ratio."""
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
    """Return downhill and uphill wheel loads on a side slope."""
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
    """Estimate peak actuator pull for an assumed vertical bump load."""
    static_corner = mass_kg * G / CORNERS
    peak_corner = static_corner * (1.0 + BUMP_ACCEL_G)
    return {
        "peak_wheel_load_n": peak_corner,
        "peak_actuator_n": peak_corner / MOTION_RATIO,
    }


def holding_force_power_off(mass_kg=DESIGN_MASS_KG):
    """Estimate unpowered static holding load and rated margin."""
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
    """Estimate lift time from actuator speed and nominal motion ratio."""
    required_stroke = height_m * MOTION_RATIO
    effective_speed = actuator_speed_m_s * ACTUATOR_DUTY_FACTOR
    if effective_speed <= 0.0:
        return {
            "required_stroke_mm": required_stroke * 1000.0,
            "time_s": np.inf,
            "speed_mm_s": 0.0,
        }

    return {
        "required_stroke_mm": required_stroke * 1000.0,
        "time_s": required_stroke / effective_speed,
        "speed_mm_s": effective_speed * 1000.0,
    }


def slider_block_moment(force_n=ACTUATOR_PULL_N):
    """Estimate slider pitching moment from separated force lines."""
    moment = force_n * SLIDER_OFFSET_M
    return {
        "offset_mm": SLIDER_OFFSET_M * 1000.0,
        "moment_nm": moment,
        "assumed_rating_nm": SLIDER_BLOCK_MOMENT_RATING_NM,
        "required_rating_nm": moment,
    }


def check(name, value, limit, passed, remedy, unit=""):
    """Return a formatted engineering pass/fail table row."""
    status = "PASS" if passed else "FAIL"
    return {
        "name": name,
        "value": value,
        "limit": limit,
        "status": status,
        "remedy": "-" if passed else remedy,
        "unit": unit,
    }


def checks():
    """Evaluate dimensional, force and suspension design constraints."""
    rows = []
    add = rows.append

    rate = progressive_rate_choice()
    add(check(
        "Wheel spring rate",
        rate["wheel_rate_n_mm"],
        WHEEL_RATE_N_MM,
        np.isclose(
            rate["wheel_rate_n_mm"],
            WHEEL_RATE_N_MM,
            rtol=0.01,
        ),
        f"Use {rate['required_coil_n_mm']:.1f} N/mm coil.",
        "N/mm",
    ))

    required_coil_travel = TOTAL_WHEEL_TRAVEL_M * MOTION_RATIO
    add(check(
        "Full wheel travel / coil stroke",
        required_coil_travel * 1000.0,
        COIL_STROKE_M * 1000.0,
        required_coil_travel <= COIL_STROKE_M,
        "Use linkage with variable ratio, reposition the spring, "
        "or increase available coil stroke; preserve 420 mm wheel travel.",
        "mm",
    ))

    passive_coil_travel = (
        PASSIVE_BUMP_M + PASSIVE_DROOP_M
    ) * MOTION_RATIO
    add(check(
        "Passive coil travel",
        passive_coil_travel * 1000.0,
        COIL_STROKE_M * 1000.0,
        passive_coil_travel <= COIL_STROKE_M,
        "Increase coil stroke or reduce passive motion ratio.",
        "mm",
    ))

    for mass in MASSES_KG:
        result = sag(mass)
        add(check(
            f"Sag at {mass:.0f} kg",
            result["wheel_sag_mm"],
            PASSIVE_DROOP_M * 1000.0,
            result["wheel_sag_mm"] <= PASSIVE_DROOP_M * 1000.0,
            "Increase preload or wheel rate, or reset the static "
            "position; check remaining bump and droop travel.",
            "mm",
        ))

    pre = preload()
    add(check(
        "Reference preload",
        pre["preload_mm"],
        COIL_STROKE_M * 1000.0,
        pre["feasible"],
        "Reduce target sag or choose a softer coil.",
        "mm",
    ))

    bump = bump_stop_energy()
    add(check(
        "Bump-stop energy capacity",
        bump["required_stop_energy_j"],
        0.0,
        False,
        "Select and test a bump stop rated for at least "
        f"{bump['required_stop_energy_j']:.1f} J over "
        f"{bump['stop_stroke_mm']:.0f} mm; supplier rating missing.",
        "J",
    ))

    static_force = actuator_force()
    add(check(
        "Actuator static pull",
        static_force,
        ACTUATOR_PULL_N,
        static_force <= ACTUATOR_PULL_N,
        "Increase rated pull or reduce actuator load.",
        "N",
    ))

    slope = side_slope_loads()
    add(check(
        "25 deg downhill actuator pull",
        slope["downhill_actuator_n"],
        ACTUATOR_PULL_N,
        slope["downhill_actuator_n"] <= ACTUATOR_PULL_N,
        "Increase actuator pull rating or add mechanical load sharing.",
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
        "Use a higher-force actuator or isolate bump impulses "
        "through passive suspension.",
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
        "Active lift actuator stroke",
        lift["required_stroke_mm"],
        ACTUATOR_USED_STROKE_M * 1000.0,
        lift["required_stroke_mm"] <= ACTUATOR_USED_STROKE_M * 1000.0,
        "Increase usable actuator stroke or revise linkage geometry.",
        "mm",
    ))

    add(check(
        "Active slider travel",
        lift["required_stroke_mm"],
        SLIDER_TRAVEL_M * 1000.0,
        lift["required_stroke_mm"] <= SLIDER_TRAVEL_M,
        "Increase slider travel or use a variable motion ratio.",
        "mm",
    ))

    add(check(
        "Lift speed / 60 mm/s wheel",
        lift["speed_mm_s"] / MOTION_RATIO,
        60.0,
        lift["speed_mm_s"] / MOTION_RATIO <= 60.0,
        "Limit actuator speed to 20.6 mm/s or less.",
        "mm/s",
    ))

    slider = slider_block_moment()
    add(check(
        "Slider block moment",
        slider["moment_nm"],
        slider["assumed_rating_nm"],
        slider["moment_nm"] <= slider["assumed_rating_nm"],
        "Use two spaced blocks, dual rails, or a verified block "
        f"rated above {slider['required_rating_nm']:.0f} Nm.",
        "Nm",
    ))

    return rows


def print_table(rows):
    """Print the sizing checks with required corrective actions."""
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
    """Print supporting spring, damper and load calculations."""
    print("SUSPENSION SIZING — SI UNITS")
    print(f"Motion ratio: {MOTION_RATIO:.6f}")
    print(f"Coil rate: {COIL_RATE_N_MM:.2f} N/mm")
    print(f"Wheel rate: {wheel_rate():.3f} N/mm")
    print()

    print("SAG")
    for mass in MASSES_KG:
        result = sag(mass)
        print(
            f"  {mass:.0f} kg: "
            f"wheel {result['wheel_sag_mm']:.2f} mm, "
            f"coil {result['coil_sag_mm']:.2f} mm"
        )

    pre = preload()
    print(
        f"Preload for 140 kg and 36 mm sag: "
        f"{pre['preload_mm']:.2f} mm"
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
        "Static rollover threshold: "
        f"{slope['static_rollover_angle_deg']:.1f} deg"
    )
    print()

    bump = bump_stop_energy()
    print("ONE-WHEEL 100 MM DROP")
    print(f"Impact energy: {bump['impact_energy_j']:.1f} J")
    print(
        f"Required bump-stop capacity: "
        f"{bump['required_stop_energy_j']:.1f} J"
    )
    print(f"Estimated peak stop force: {bump['peak_stop_force_n']:.0f} N")
    print()

    lift = lift_time()
    print("ACTIVE LIFT")
    print(f"300 mm lift time: {lift['time_s']:.1f} s")
    print(
        f"Required actuator stroke: "
        f"{lift['required_stroke_mm']:.1f} mm"
    )
    print()

    slider = slider_block_moment()
    print("SLIDER")
    print(f"Force-line separation: {slider['offset_mm']:.1f} mm")
    print(f"Moment at 4 kN: {slider['moment_nm']:.1f} Nm")
    print()
    print("Assumptions: nominal constant motion ratio, equal corner")
    print("loads, linear small-angle stiffness, ideal force transfer.")
    print("Actuator speed, bump acceleration, bump-stop stroke,")
    print("preload and slider moment rating require verification.")
    print("The exact spring-eye geometry, torque-shaft compliance,")
    print("actuator efficiency and impact dynamics are not modelled.")
    print()


if __name__ == "__main__":
    print_summary()
    print_table(checks())
