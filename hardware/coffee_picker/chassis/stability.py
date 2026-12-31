"""Quasi-static stability analysis for the four-wheel-leg terrain chassis."""

from dataclasses import dataclass
from itertools import product

import numpy as np


# Geometry, metres
TRACK = 0.680
WHEELBASE = 0.880
WHEEL_RADIUS = 0.205
ARM_LENGTH = 0.350
PIVOT_X = 0.030
STEERING_OFFSET_X = 0.060
WHEEL_Z_OFFSET = -0.265

LOW_PIVOT_HEIGHT = 0.344
HIGH_PIVOT_HEIGHT = 0.644

ACTIVE_MIN = -0.174
ACTIVE_MAX = 0.126
ACTIVE_TRAVEL = ACTIVE_MAX - ACTIVE_MIN

MECHANICAL_MIN = -0.210
MECHANICAL_MAX = 0.210

DECK_Z = 0.175
PAYLOAD_MASS = 50.0
ARM_MASS = 15.0
ARM_REACH = 0.900
ARM_HEIGHT = 1.200

GRAVITY = 9.80665
SAFETY_FACTOR = 1.5
MIN_WHEEL_LOAD = 1.0

SIDE_SLOPE_MAX = 30.0
CLIMB_MAX = 35.0
DIAGONAL_MAX = 35.0
SLOPE_STEP = 1.0

ANGLE_TOLERANCE = 1e-10
POSITION_TOLERANCE = 1e-9

# Four corners: front left, front right, rear left, rear right.
CORNER_NAMES = ("FL", "FR", "RL", "RR")
CORNER_SIGNS = np.array(
    [
        [1.0, 1.0],
        [1.0, -1.0],
        [-1.0, 1.0],
        [-1.0, -1.0],
    ],
    dtype=float,
)

# Mass estimates, not measured CAD masses.
# Coordinates are in the BODY frame at zero arm angle.
# Corner component positions are generated from the linkage geometry.
BODY_ITEMS = (
    ("tunnel_frame", 18.0, (0.000, 0.000, -0.090)),
    ("battery_left", 10.0, (0.000, 0.215, -0.115)),
    ("battery_right", 10.0, (0.000, -0.215, -0.115)),
    ("electronics", 5.0, (-0.210, 0.000, -0.115)),
    ("pivot_towers", 12.0, (0.000, 0.000, 0.055)),
    ("payload_deck", 8.0, (0.000, 0.000, 0.165)),
    ("body_panels_fasteners", 5.0, (0.000, 0.000, -0.045)),
    ("wiring_distribution", 3.0, (0.000, 0.000, -0.070)),
)

# Mass per corner, kg.
CORNER_MASSES = {
    "lower_arm": 3.0,
    "upper_arm": 2.5,
    "torque_shaft_lever": 2.0,
    "housing": 4.0,
    "fork": 3.0,
    "steering_motor_gear": 2.5,
    "drive_motor_brake": 5.5,
    "wheel_tyre": 6.0,
    "coilover": 2.0,
    "slider_rail": 1.5,
    "linear_actuator": 3.0,
}

# Effective centres of mass along each arm.
LOWER_ARM_FRACTION = 0.50
UPPER_ARM_FRACTION = 0.50
SHAFT_LEVER_FRACTION = 0.10

# The front and rear slider lanes are at different heights.
FRONT_SLIDER_Z = -0.120
REAR_SLIDER_Z = 0.120

# Payload location is the deck centre.
PAYLOAD_POSITION = np.array([0.0, 0.0, DECK_Z])

# Wheel-load equilibrium uses a nonnegative least-squares active-set search.
LOAD_RESIDUAL_TOLERANCE = 1e-7


@dataclass(frozen=True)
class MassItem:
    name: str
    mass: float
    position: np.ndarray


@dataclass(frozen=True)
class StabilityResult:
    slope_deg: float
    residual_tilt_deg: float
    minimum_load_n: float
    margin_mm: float
    safety_ratio: float
    safe: bool
    cog_height_m: float
    mass_kg: float
    leg_positions: np.ndarray
    wheel_loads_n: np.ndarray


def rotation_x(angle):
    """Return a right-handed rotation about the x axis."""
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ]
    )


def rotation_y(angle):
    """Return a right-handed rotation about the y axis."""
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ]
    )


def terrain_normal(roll_deg, pitch_deg):
    """Return the uphill-facing unit normal in world coordinates."""
    roll = np.radians(roll_deg)
    pitch = np.radians(pitch_deg)
    return rotation_y(-pitch) @ rotation_x(-roll) @ np.array(
        [0.0, 0.0, 1.0]
    )


def wheel_position(q, corner):
    """Return the wheel centre in BODY coordinates."""
    sx, sy = CORNER_SIGNS[corner]
    pivot_x = sx * PIVOT_X
    direction = sx

    return np.array(
        [
            pivot_x
            + direction * ARM_LENGTH * np.cos(q)
            + direction * STEERING_OFFSET_X,
            sy * TRACK / 2.0,
            ARM_LENGTH * np.sin(q) + WHEEL_Z_OFFSET,
        ]
    )


def wheel_positions(q):
    """Return four wheel centres for four linkage angles."""
    return np.array(
        [wheel_position(q[i], i) for i in range(4)]
    )


def static_height_to_q(height):
    """Convert static wheel travel to linkage angle."""
    if not MECHANICAL_MIN <= height <= MECHANICAL_MAX:
        raise ValueError("Wheel travel exceeds mechanical limits.")

    return np.arcsin(height / ARM_LENGTH)


def leg_mass_items(corner, q):
    """Return moving component masses for one corner."""
    sx, sy = CORNER_SIGNS[corner]
    pivot_x = sx * PIVOT_X
    pivot_y = sy * TRACK / 2.0

    direction = sx
    reach = direction * ARM_LENGTH * np.cos(q)
    rise = ARM_LENGTH * np.sin(q)

    lower_mid = np.array(
        [
            pivot_x + LOWER_ARM_FRACTION * reach,
            pivot_y,
            LOWER_ARM_FRACTION * rise,
        ]
    )

    upper_mid = np.array(
        [
            pivot_x + UPPER_ARM_FRACTION * reach,
            pivot_y,
            0.110 + UPPER_ARM_FRACTION * rise,
        ]
    )

    shaft = np.array(
        [
            pivot_x + SHAFT_LEVER_FRACTION * reach,
            sy * 0.180,
            0.0,
        ]
    )

    housing = np.array(
        [
            pivot_x + reach,
            pivot_y,
            rise + 0.040,
        ]
    )

    wheel = wheel_position(q, corner)

    fork = wheel + np.array([0.0, 0.0, 0.125])
    steering = housing + np.array([0.0, 0.0, 0.105])
    drive = wheel + np.array([0.0, -sy * 0.085, 0.0])

    lane_z = FRONT_SLIDER_Z if sx > 0 else REAR_SLIDER_Z
    slider_x = (
        0.175 + 0.103 * (ACTIVE_MAX - ARM_LENGTH * np.sin(q))
        / ACTIVE_TRAVEL
        if sx > 0
        else 0.115 + 0.103 * (ACTIVE_MAX - ARM_LENGTH * np.sin(q))
        / ACTIVE_TRAVEL
    )

    slider_x = float(np.clip(
        slider_x,
        0.175 if sx > 0 else 0.115,
        0.278 if sx > 0 else 0.218,
    ))

    slider = np.array([slider_x, sy * 0.040, lane_z])
    actuator = np.array(
        [slider_x - 0.150, sy * 0.105, lane_z]
    )

    lever = np.array(
        [
            pivot_x + 0.060 * np.sin(q),
            sy * 0.040,
            lane_z * np.cos(q),
        ]
    )

    coilover = 0.5 * (lever + slider)

    locations = {
        "lower_arm": lower_mid,
        "upper_arm": upper_mid,
        "torque_shaft_lever": shaft,
        "housing": housing,
        "fork": fork,
        "steering_motor_gear": steering,
        "drive_motor_brake": drive,
        "wheel_tyre": wheel,
        "coilover": coilover,
        "slider_rail": slider,
        "linear_actuator": actuator,
    }

    return [
        MassItem(
            f"{CORNER_NAMES[corner]}_{name}",
            mass,
            locations[name],
        )
        for name, mass in CORNER_MASSES.items()
    ]


def mass_table(q, payload=False, arm=False, downhill=None):
    """Build the complete chassis mass table."""
    items = [
        MassItem(name, mass, np.array(position, dtype=float))
        for name, mass, position in BODY_ITEMS
    ]

    for corner in range(4):
        items.extend(leg_mass_items(corner, q[corner]))

    if payload:
        items.append(
            MassItem(
                "payload_50kg",
                PAYLOAD_MASS,
                PAYLOAD_POSITION.copy(),
            )
        )

    if arm:
        if not payload:
            raise ValueError("The arm case requires the payload.")

        if downhill is None:
            downhill = np.array([0.0, -1.0])

        downhill = np.asarray(downhill, dtype=float)
        norm = np.linalg.norm(downhill)

        if norm < POSITION_TOLERANCE:
            downhill = np.array([0.0, -1.0])
        else:
            downhill = downhill / norm

        items.append(
            MassItem(
                "extended_arm_15kg",
                ARM_MASS,
                np.array(
                    [
                        ARM_REACH * downhill[0],
                        ARM_REACH * downhill[1],
                        ARM_HEIGHT,
                    ]
                ),
            )
        )

    return items


def centre_of_gravity(items):
    """Return total mass and mass-weighted centre of gravity."""
    masses = np.array([item.mass for item in items])
    positions = np.array([item.position for item in items])

    total_mass = float(np.sum(masses))
    cog = np.sum(positions * masses[:, None], axis=0) / total_mass

    return total_mass, cog


def rotation_from_normal(normal, yaw=0.0):
    """Return a levelled body orientation with prescribed yaw."""
    z = np.asarray(normal, dtype=float)
    z = z / np.linalg.norm(z)

    heading = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    x = heading - np.dot(heading, z) * z

    if np.linalg.norm(x) < POSITION_TOLERANCE:
        heading = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        x = heading - np.dot(heading, z) * z

    x /= np.linalg.norm(x)
    y = np.cross(z, x)

    return np.column_stack((x, y, z))


def ground_normal(roll_deg, pitch_deg):
    """Return the normal of the sloping ground plane."""
    return terrain_normal(roll_deg, pitch_deg)


def ground_height(x, y, normal):
    """Return ground elevation at a horizontal coordinate."""
    return -(normal[0] * x + normal[1] * y) / normal[2]


def downhill_direction(normal, body_rotation):
    """Return downhill direction expressed in the BODY xy plane."""
    gravity_body = body_rotation.T @ np.array([0.0, 0.0, -1.0])
    horizontal = gravity_body[:2]
    length = np.linalg.norm(horizontal)

    if length < POSITION_TOLERANCE:
        return np.array([0.0, -1.0])

    return horizontal / length


def body_tilt_deg(rotation):
    """Return body tilt relative to vertical gravity."""
    return float(
        np.degrees(
            np.arccos(np.clip(rotation[2, 2], -1.0, 1.0))
        )
    )


def solve_ride_geometry(normal, nominal_height):
    """Find the best achievable static levelling configuration."""
    nominal_height = float(
        np.clip(nominal_height, LOW_PIVOT_HEIGHT, HIGH_PIVOT_HEIGHT)
    )

    ground_tilt = np.arccos(
        np.clip(normal[2], -1.0, 1.0)
    )

    horizontal_slope = np.linalg.norm(normal[:2])

    if horizontal_slope < ANGLE_TOLERANCE:
        rotation = np.eye(3)
        heights = np.full(4, nominal_height)
        travel = np.clip(
            LOW_PIVOT_HEIGHT - heights + ACTIVE_MAX,
            ACTIVE_MIN,
            ACTIVE_MAX,
        )
        q = np.array([static_height_to_q(h) for h in travel])
        return rotation, q, nominal_height

    downhill = -normal[:2] / horizontal_slope
    yaw = 0.0

    def configuration(levelling_fraction):
        remaining_tilt = ground_tilt * (1.0 - levelling_fraction)

        body_normal = np.array(
            [
                -downhill[0] * np.sin(remaining_tilt),
                -downhill[1] * np.sin(remaining_tilt),
                np.cos(remaining_tilt),
            ]
        )

        rotation = rotation_from_normal(body_normal, yaw)

        q = np.full(4, static_height_to_q(
            ACTIVE_MAX if nominal_height == LOW_PIVOT_HEIGHT
            else ACTIVE_MIN
        ))

        for _ in range(40):
            wheels = wheel_positions(q)
            horizontal = (rotation @ wheels.T).T
            terrain_z = np.array(
                [
                    ground_height(p[0], p[1], normal)
                    for p in horizontal
                ]
            )

            relative_z = (rotation @ wheels.T).T[:, 2]
            body_z = float(np.mean(
                terrain_z + WHEEL_RADIUS - relative_z
            ))

            target_z = terrain_z + WHEEL_RADIUS - body_z

            travel = np.empty(4)

            for i in range(4):
                base = (
                    rotation[2, 0] * wheels[i, 0]
                    + rotation[2, 1] * wheels[i, 1]
                    + rotation[2, 2] * WHEEL_Z_OFFSET
                )

                travel[i] = (
                    target_z[i] - base
                ) / max(rotation[2, 2], POSITION_TOLERANCE)

            travel = np.clip(travel, ACTIVE_MIN, ACTIVE_MAX)
            new_q = np.arcsin(travel / ARM_LENGTH)

            if np.max(np.abs(new_q - q)) < 1e-10:
                q = new_q
                break

            q = 0.5 * (q + new_q)

        wheels = wheel_positions(q)
        wheel_world = (rotation @ wheels.T).T

        ground_z = np.array(
            [
                ground_height(p[0], p[1], normal)
                for p in wheel_world
            ]
        )

        body_z = float(np.mean(
            ground_z + WHEEL_RADIUS - wheel_world[:, 2]
        ))

        gaps = (
            body_z + wheel_world[:, 2]
            - ground_z - WHEEL_RADIUS
        )

        return rotation, q, body_z, float(np.max(np.abs(gaps)))

    best = configuration(0.0)

    for fraction in np.linspace(0.0, 1.0, 201):
        candidate = configuration(fraction)

        if candidate[3] <= 0.002:
            best = candidate

    rotation, q, body_z, _ = best
    return rotation, q, body_z


def convex_hull(points):
    """Return the counterclockwise convex hull of 2D points."""
    points = np.unique(np.asarray(points, dtype=float), axis=0)
    points = sorted(map(tuple, points))

    if len(points) < 3:
        raise ValueError("At least three distinct support points required.")

    def cross(o, a, b):
        return (
            (a[0] - o[0]) * (b[1] - o[1])
            - (a[1] - o[1]) * (b[0] - o[0])
        )

    lower = []
    for p in points:
        while len(lower) >= 2 and cross(
            lower[-2], lower[-1], p
        ) <= 0.0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(points):
        while len(upper) >= 2 and cross(
            upper[-2], upper[-1], p
        ) <= 0.0:
            upper.pop()
        upper.append(p)

    return np.array(lower[:-1] + upper[:-1])


def polygon_margin(point, polygon):
    """Return signed minimum distance to polygon edges."""
    distances = []

    for i in range(len(polygon)):
        a = polygon[i]
        b = polygon[(i + 1) % len(polygon)]

        edge = b - a
        length = np.linalg.norm(edge)

        if length < POSITION_TOLERANCE:
            continue

        signed = np.cross(
            np.append(edge, 0.0),
            np.append(point - a, 0.0),
        )[2] / length

        distances.append(signed)

    if not distances:
        return float("-inf")

    return float(min(distances))


def wheel_loads(contact_points, cog, total_mass):
    """Find nonnegative wheel reactions satisfying static equilibrium."""
    points = np.asarray(contact_points, dtype=float)
    cog = np.asarray(cog, dtype=float)

    matrix = np.vstack(
        [
            np.ones(4),
            points[:, 0],
            points[:, 1],
        ]
    )

    rhs = total_mass * GRAVITY * np.array(
        [1.0, cog[0], cog[1]]
    )

    best_loads = None
    best_score = float("inf")

    for active in product((False, True), repeat=4):
        indices = np.flatnonzero(active)

        if len(indices) < 3:
            continue

        submatrix = matrix[:, indices]

        solution, _, _, _ = np.linalg.lstsq(
            submatrix, rhs, rcond=None
        )

        if np.any(solution < -LOAD_RESIDUAL_TOLERANCE):
            continue

        loads = np.zeros(4)
        loads[indices] = np.maximum(solution, 0.0)

        residual = np.linalg.norm(matrix @ loads - rhs)

        if residual > LOAD_RESIDUAL_TOLERANCE:
            continue

        score = np.sum(
            (loads - total_mass * GRAVITY / 4.0) ** 2
        )

        if score < best_score:
            best_score = score
            best_loads = loads

    if best_loads is None:
        return np.zeros(4)

    return best_loads


def stability_margin(contact_points, cog):
    """Return gravity-projection distance to the support boundary."""
    hull = convex_hull(contact_points[:, :2])
    return polygon_margin(cog[:2], hull)


def safety_ratio(contact_points, cog):
    """Return the geometric tipping safety ratio."""
    hull = convex_hull(contact_points[:, :2])
    margin = polygon_margin(cog[:2], hull)

    if margin <= 0.0:
        return 0.0

    centroid = np.mean(hull, axis=0)
    reference = polygon_margin(centroid, hull)

    if reference <= 0.0:
        return 0.0

    return reference / max(reference - margin, POSITION_TOLERANCE)


def analyse(
    roll_deg,
    pitch_deg,
    ride_height,
    payload=False,
    arm=False,
):
    """Evaluate static stability for one slope and load case."""
    normal = ground_normal(roll_deg, pitch_deg)

    rotation, q, body_z = solve_ride_geometry(
        normal, ride_height
    )

    downhill = downhill_direction(normal, rotation)

    items = mass_table(
        q,
        payload=payload,
        arm=arm,
        downhill=downhill,
    )

    total_mass, cog_body = centre_of_gravity(items)

    wheels_body = wheel_positions(q)
    wheels_world = (
        rotation @ wheels_body.T
    ).T

    wheels_world[:, 2] += body_z

    contact_points = wheels_world.copy()
    contact_points[:, 2] -= WHEEL_RADIUS

    cog_world = rotation @ cog_body
    cog_world[2] += body_z

    margin = stability_margin(
        contact_points, cog_world
    )

    loads = wheel_loads(
        contact_points,
        cog_world,
        total_mass,
    )

    ratio = safety_ratio(
        contact_points,
        cog_world,
    )

    minimum_load = float(np.min(loads))

    safe = (
        margin > 0.0
        and ratio >= SAFETY_FACTOR
        and minimum_load >= MIN_WHEEL_LOAD
    )

    return StabilityResult(
        slope_deg=float(np.hypot(roll_deg, pitch_deg)),
        residual_tilt_deg=body_tilt_deg(rotation),
        minimum_load_n=minimum_load,
        margin_mm=1000.0 * margin,
        safety_ratio=ratio,
        safe=bool(safe),
        cog_height_m=float(cog_world[2]),
        mass_kg=total_mass,
        leg_positions=ARM_LENGTH * np.sin(q),
        wheel_loads_n=loads,
    )


def slope_cases():
    """Return side, climb and diagonal slope definitions."""
    return {
        "side": (
            SIDE_SLOPE_MAX,
            lambda angle: (angle, 0.0),
        ),
        "climb": (
            CLIMB_MAX,
            lambda angle: (0.0, angle),
        ),
        "diagonal": (
            DIAGONAL_MAX,
            lambda angle: (
                np.degrees(
                    np.arctan(
                        np.tan(np.radians(angle)) / np.sqrt(2.0)
                    )
                ),
                np.degrees(
                    np.arctan(
                        np.tan(np.radians(angle)) / np.sqrt(2.0)
                    )
                ),
            ),
        ),
    }


def load_cases():
    """Return the required chassis and payload configurations."""
    return {
        "chassis": (False, False),
        "payload_50kg": (True, False),
        "payload_50kg_arm_15kg": (True, True),
    }


def ride_cases():
    """Return low and high static ride configurations."""
    return {
        "low": LOW_PIVOT_HEIGHT,
        "high": HIGH_PIVOT_HEIGHT,
    }


def largest_safe_slope(results):
    """Return the largest continuously safe sampled slope."""
    last_safe = None

    for result in results:
        if not result.safe:
            break
        last_safe = result.slope_deg

    return last_safe


def print_mass_table():
    """Print component masses and their BODY-frame coordinates."""
    print("\nCHASSIS MASS TABLE")
    print(
        f"{'Component':<30}"
        f"{'Mass kg':>10}"
        f"{'X mm':>11}"
        f"{'Y mm':>11}"
        f"{'Z mm':>11}"
    )

    print("-" * 73)

    for ride_name, height in ride_cases().items():
        travel = (
            ACTIVE_MAX
            if ride_name == "low"
            else ACTIVE_MIN
        )

        q = np.full(4, static_height_to_q(travel))
        items = mass_table(q)

        print(f"\n{ride_name.upper()} RIDE")

        for item in items:
            x, y, z = 1000.0 * item.position

            print(
                f"{item.name:<30}"
                f"{item.mass:>10.2f}"
                f"{x:>11.1f}"
                f"{y:>11.1f}"
                f"{z:>11.1f}"
            )

        mass, cog = centre_of_gravity(items)

        print("-" * 73)
        print(f"Total chassis mass: {mass:.2f} kg")
        print(
            "CoG BODY (mm): "
            f"({cog[0] * 1000:.1f}, "
            f"{cog[1] * 1000:.1f}, "
            f"{cog[2] * 1000:.1f})"
        )

        print(
            "Estimated CoG above ground: "
            f"{(height + cog[2]) * 1000:.1f} mm"
        )

        if mass > 180.0:
            print("WARNING: Chassis exceeds 180 kg budget.")

        if (
            ride_name == "low"
            and height + cog[2] > 0.300
        ):
            print("WARNING: Low-ride CoG exceeds 300 mm.")


def print_results():
    """Print slope stability tables and maximum safe slopes."""
    print("\nSTATIC STABILITY ANALYSIS")
    print(
        "Safety criterion: factor >= 1.5, "
        "positive support margin, all wheels loaded."
    )
    print(
        "Wheel loads are quasi-static estimates; "
        "no dynamic or soil-sinkage effects."
    )

    for ride_name, ride_height in ride_cases().items():
        for case_name, (payload, arm) in load_cases().items():
            for slope_name, (maximum, angles) in slope_cases().items():
                print(
                    f"\nRIDE={ride_name.upper()} "
                    f"LOAD={case_name} "
                    f"SLOPE={slope_name.upper()}"
                )

                print(
                    f"{'Slope':>7}"
                    f"{'Tilt':>9}"
                    f"{'Min load':>12}"
                    f"{'Margin':>11}"
                    f"{'Factor':>10}"
                    f"{'Status':>10}"
                )

                print(
                    f"{'deg':>7}"
                    f"{'deg':>9}"
                    f"{'N':>12}"
                    f"{'mm':>11}"
                    f"{'':>10}"
                    f"{'':>10}"
                )

                print("-" * 59)

                results = []

                for slope in np.arange(
                    0.0,
                    maximum + SLOPE_STEP / 2.0,
                    SLOPE_STEP,
                ):
                    roll, pitch = angles(float(slope))

                    result = analyse(
                        roll,
                        pitch,
                        ride_height,
                        payload=payload,
                        arm=arm,
                    )

                    results.append(result)

                    print(
                        f"{slope:>7.1f}"
                        f"{result.residual_tilt_deg:>9.2f}"
                        f"{result.minimum_load_n:>12.1f}"
                        f"{result.margin_mm:>11.1f}"
                        f"{result.safety_ratio:>10.2f}"
                        f"{'SAFE' if result.safe else 'UNSAFE':>10}"
                    )

                largest = largest_safe_slope(results)

                if largest is None:
                    print("Largest continuously safe slope: NONE")
                else:
                    print(
                        "Largest continuously safe slope: "
                        f"{largest:.1f} deg"
                    )


def validate_geometry():
    """Check frozen geometry and mass assumptions."""
    if not np.isclose(
        ACTIVE_MAX - ACTIVE_MIN,
        ACTIVE_TRAVEL,
    ):
        raise ValueError("Invalid active travel.")

    if ACTIVE_MIN < MECHANICAL_MIN:
        raise ValueError("Active droop exceeds mechanical travel.")

    if ACTIVE_MAX > MECHANICAL_MAX:
        raise ValueError("Active bump exceeds mechanical travel.")

    if len(CORNER_SIGNS) != 4:
        raise ValueError("Exactly four corners are required.")

    if any(mass <= 0.0 for mass in CORNER_MASSES.values()):
        raise ValueError("Corner masses must be positive.")

    if any(mass <= 0.0 for _, mass, _ in BODY_ITEMS):
        raise ValueError("Body masses must be positive.")

    low_q = static_height_to_q(ACTIVE_MAX)
    high_q = static_height_to_q(ACTIVE_MIN)

    low_wheel = wheel_position(low_q, 0)
    high_wheel = wheel_position(high_q, 0)

    low_clearance = (
        LOW_PIVOT_HEIGHT
        + low_wheel[2]
        - WHEEL_RADIUS
    )

    high_clearance = (
        HIGH_PIVOT_HEIGHT
        + high_wheel[2]
        - WHEEL_RADIUS
    )

    if not np.isclose(low_clearance, 0.0, atol=0.010):
        raise ValueError(
            "Low ride wheel geometry conflicts with ground height."
        )

    if not np.isclose(high_clearance, 0.0, atol=0.010):
        raise ValueError(
            "High ride wheel geometry conflicts with ground height."
        )


def main():
    """Run the complete chassis stability assessment."""
    validate_geometry()
    print_mass_table()
    print_results()


if __name__ == "__main__":
    main()
