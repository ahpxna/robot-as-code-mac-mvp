"""Quasi-static stability analysis for the four-wheel-leg terrain chassis."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


# Frozen chassis geometry (SI units)
TRACK = 0.680
WHEELBASE = 0.880
WHEEL_RADIUS = 0.205
ARM_LENGTH = 0.350
LEVER_RADIUS = 0.120
PIVOT_X = 0.030
STEERING_OFFSET_X = 0.060
WHEEL_Z_OFFSET = -0.265

LOW_PIVOT_HEIGHT = 0.344
HIGH_PIVOT_HEIGHT = 0.644

ACTIVE_MIN = -0.174
ACTIVE_MAX = 0.126
ACTIVE_TRAVEL = 0.300

MECHANICAL_MIN = -0.210
MECHANICAL_MAX = 0.210

FRONT_SLIDER_MIN = 0.175
FRONT_SLIDER_MAX = 0.278
REAR_SLIDER_OFFSET = 0.060

FRONT_SLIDER_Z = -0.120
REAR_SLIDER_Z = 0.120

SHOCK_FREE_LENGTH = 0.220
SHOCK_MIN_LENGTH = 0.170
SHOCK_MAX_LENGTH = 0.220
SHOCK_STROKE = 0.050
SHOCK_RATE = 70_000.0
SHOCK_NOMINAL_LENGTH = 0.205

PAYLOAD_MASS = 50.0
ARM_MASS = 15.0
ARM_REACH = 0.900
ARM_HEIGHT = 1.200
DECK_Z = 0.175

GRAVITY = 9.80665
SAFETY_FACTOR = 1.5
MIN_WHEEL_LOAD = 1.0
FRICTION_COEFFICIENT = 0.60

SIDE_SLOPE_MAX = 30.0
CLIMB_MAX = 35.0
DIAGONAL_MAX = 35.0
SLOPE_STEP = 1.0

POSITION_TOLERANCE = 1e-9
GEOMETRY_TOLERANCE = 1e-8
FORCE_TOLERANCE = 1e-5

ROOT_ITERATIONS = 48
ATTITUDE_ITERATIONS = 48
LOAD_ITERATIONS = 16

CORNER_NAMES = ("FL", "FR", "RL", "RR")

CORNER_SIGNS = np.array(
    [
        [1.0, 1.0],
        [1.0, -1.0],
        [-1.0, 1.0],
        [-1.0, -1.0],
    ]
)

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

PAYLOAD_POSITION = np.array([0.0, 0.0, DECK_Z])


@dataclass(frozen=True)
class MassItem:
    name: str
    mass: float
    position: np.ndarray


@dataclass(frozen=True)
class RideGeometry:
    rotation: np.ndarray
    q: np.ndarray
    travel: np.ndarray
    body_z: float
    residual_tilt_deg: float
    feasible: bool
    levelled: bool


@dataclass(frozen=True)
class SpringState:
    slider_x: np.ndarray
    shock_length: np.ndarray
    spring_force: np.ndarray
    motion_ratio: np.ndarray
    wheel_force: np.ndarray
    feasible: bool


@dataclass(frozen=True)
class StabilityResult:
    slope_deg: float
    residual_tilt_deg: float
    minimum_load_n: float
    margin_mm: float
    safety_ratio: float
    grip_ratio: float
    safe: bool
    cog_height_m: float
    mass_kg: float
    leg_positions: np.ndarray
    wheel_loads_n: np.ndarray
    feasible: bool
    levelled: bool
    body_height_m: float


def rotation_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ]
    )


def rotation_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ]
    )


def terrain_normal(roll_deg, pitch_deg):
    normal = (
        rotation_y(-np.radians(pitch_deg))
        @ rotation_x(-np.radians(roll_deg))
        @ np.array([0.0, 0.0, 1.0])
    )
    return normal / np.linalg.norm(normal)


def rotation_from_normal(normal):
    z = np.asarray(normal, dtype=float)
    z /= np.linalg.norm(z)

    x = np.array([1.0, 0.0, 0.0])
    x -= np.dot(x, z) * z

    if np.linalg.norm(x) < POSITION_TOLERANCE:
        x = np.array([0.0, 1.0, 0.0])
        x -= np.dot(x, z) * z

    x /= np.linalg.norm(x)
    y = np.cross(z, x)

    return np.column_stack((x, y, z))


def body_tilt_deg(rotation):
    return float(
        np.degrees(
            np.arccos(
                np.clip(rotation[2, 2], -1.0, 1.0)
            )
        )
    )


def static_height_to_q(height):
    if not MECHANICAL_MIN <= height <= MECHANICAL_MAX:
        raise ValueError("Wheel travel exceeds mechanical limits.")

    return float(np.arcsin(height / ARM_LENGTH))


def wheel_position(q, corner):
    sx, sy = CORNER_SIGNS[corner]

    return np.array(
        [
            sx * PIVOT_X
            + sx * ARM_LENGTH * np.cos(q)
            + sx * STEERING_OFFSET_X,
            sy * TRACK / 2.0,
            ARM_LENGTH * np.sin(q) + WHEEL_Z_OFFSET,
        ]
    )


def wheel_positions(q):
    return np.array(
        [wheel_position(q[i], i) for i in range(4)]
    )


def lever_eye(corner, q):
    sx, _ = CORNER_SIGNS[corner]

    return np.array(
        [
            sx * PIVOT_X + LEVER_RADIUS * np.sin(q),
            0.040,
            -LEVER_RADIUS * np.cos(q) if sx > 0
            else LEVER_RADIUS * np.cos(q),
        ]
    )


def slider_map(height, corner):
    sx, _ = CORNER_SIGNS[corner]

    fraction = (
        height - ACTIVE_MIN
    ) / ACTIVE_TRAVEL

    front = (
        FRONT_SLIDER_MIN
        + fraction * (FRONT_SLIDER_MAX - FRONT_SLIDER_MIN)
    )

    return float(
        front if sx > 0 else front - REAR_SLIDER_OFFSET
    )


def shock_length(corner, q, slider_x):
    sx, _ = CORNER_SIGNS[corner]
    slider_z = FRONT_SLIDER_Z if sx > 0 else REAR_SLIDER_Z

    slider = np.array(
        [slider_x, 0.040, slider_z]
    )

    return float(
        np.linalg.norm(slider - lever_eye(corner, q))
    )


def slider_position(corner, q, target_length):
    sx, _ = CORNER_SIGNS[corner]
    eye = lever_eye(corner, q)

    slider_z = FRONT_SLIDER_Z if sx > 0 else REAR_SLIDER_Z
    dz = slider_z - eye[2]

    remaining = target_length**2 - dz**2

    if remaining <= 0.0:
        return None

    x = eye[0] + np.sqrt(remaining)

    lower = FRONT_SLIDER_MIN
    upper = FRONT_SLIDER_MAX

    if sx < 0:
        lower -= REAR_SLIDER_OFFSET
        upper -= REAR_SLIDER_OFFSET

    if not (
        lower - GEOMETRY_TOLERANCE
        <= x
        <= upper + GEOMETRY_TOLERANCE
    ):
        return None

    return float(x)


def leg_mass_items(corner, q):
    sx, sy = CORNER_SIGNS[corner]

    pivot_x = sx * PIVOT_X
    pivot_y = sy * TRACK / 2.0

    reach = sx * ARM_LENGTH * np.cos(q)
    rise = ARM_LENGTH * np.sin(q)

    lower_mid = np.array(
        [
            pivot_x + 0.5 * reach,
            pivot_y,
            0.5 * rise,
        ]
    )

    upper_mid = np.array(
        [
            pivot_x + 0.5 * reach,
            pivot_y,
            0.110 + 0.5 * rise,
        ]
    )

    shaft = np.array(
        [
            pivot_x + 0.1 * reach,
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

    locations = {
        "lower_arm": lower_mid,
        "upper_arm": upper_mid,
        "torque_shaft_lever": shaft,
        "housing": housing,
        "fork": wheel + np.array([0.0, 0.0, 0.125]),
        "steering_motor_gear": housing + np.array([0.0, 0.0, 0.105]),
        "drive_motor_brake": wheel + np.array([0.0, -sy * 0.085, 0.0]),
        "wheel_tyre": wheel,
    }

    slider_x = slider_map(
        ARM_LENGTH * np.sin(q),
        corner,
    )

    slider_z = FRONT_SLIDER_Z if sx > 0 else REAR_SLIDER_Z

    slider = np.array(
        [slider_x, 0.040, slider_z]
    )

    locations["slider_rail"] = slider
    locations["linear_actuator"] = np.array(
        [slider_x - 0.150, 0.105, slider_z]
    )
    locations["coilover"] = (
        lever_eye(corner, q) + slider
    ) / 2.0

    return [
        MassItem(
            f"{CORNER_NAMES[corner]}_{name}",
            mass,
            locations[name],
        )
        for name, mass in CORNER_MASSES.items()
    ]


def mass_table(q, payload=False, arm=False, downhill=None):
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
        if not payload or downhill is None:
            raise ValueError(
                "The extended arm requires payload and a downhill direction."
            )

        direction = np.asarray(downhill, dtype=float)
        direction /= np.linalg.norm(direction)

        items.append(
            MassItem(
                "extended_arm_15kg",
                ARM_MASS,
                np.array(
                    [
                        ARM_REACH * direction[0],
                        ARM_REACH * direction[1],
                        ARM_HEIGHT,
                    ]
                ),
            )
        )

    return items


def centre_of_gravity(items):
    masses = np.array([item.mass for item in items])
    positions = np.array([item.position for item in items])

    total = float(np.sum(masses))
    cog = np.sum(
        positions * masses[:, None],
        axis=0,
    ) / total

    return total, cog


def terrain_basis(normal):
    n = np.asarray(normal, dtype=float)
    n /= np.linalg.norm(n)

    x = np.array([1.0, 0.0, 0.0])
    x -= np.dot(x, n) * n

    if np.linalg.norm(x) < POSITION_TOLERANCE:
        x = np.array([0.0, 1.0, 0.0])
        x -= np.dot(x, n) * n

    x /= np.linalg.norm(x)

    return x, np.cross(n, x)


def downhill_direction(normal, body_rotation):
    gravity = np.array([0.0, 0.0, -1.0])

    tangent = gravity - np.dot(gravity, normal) * normal
    magnitude = np.linalg.norm(tangent)

    if magnitude < POSITION_TOLERANCE:
        return np.array([0.0, -1.0])

    tangent /= magnitude
    direction = body_rotation.T @ tangent
    direction = direction[:2]

    magnitude = np.linalg.norm(direction)

    if magnitude < POSITION_TOLERANCE:
        return np.array([0.0, -1.0])

    return direction / magnitude


def contact_residual(normal, rotation, body_z, corner, q):
    hub = rotation @ wheel_position(q, corner)
    hub[2] += body_z

    return float(
        np.dot(normal, hub) - WHEEL_RADIUS
    )


def solve_corner_contact(normal, rotation, body_z, corner):
    """Find the wheel angle that gives exact tyre-plane contact."""

    low_q = static_height_to_q(ACTIVE_MIN)
    high_q = static_height_to_q(ACTIVE_MAX)

    low_value = contact_residual(
        normal, rotation, body_z, corner, low_q
    )

    high_value = contact_residual(
        normal, rotation, body_z, corner, high_q
    )

    if low_value > GEOMETRY_TOLERANCE:
        return None

    if high_value < -GEOMETRY_TOLERANCE:
        return None

    if abs(low_value) <= GEOMETRY_TOLERANCE:
        return low_q

    if abs(high_value) <= GEOMETRY_TOLERANCE:
        return high_q

    for _ in range(ROOT_ITERATIONS):
        middle = 0.5 * (low_q + high_q)

        value = contact_residual(
            normal,
            rotation,
            body_z,
            corner,
            middle,
        )

        if abs(value) <= GEOMETRY_TOLERANCE:
            return middle

        if value > 0.0:
            high_q = middle
        else:
            low_q = middle

    return 0.5 * (low_q + high_q)


def body_height_interval(normal, rotation):
    """Find body-height limits compatible with all four active wheel stops.

    The lower bound is the height at which at least one wheel reaches
    maximum bump. The upper bound is the height at which at least one
    wheel reaches maximum droop.
    """

    lower = -np.inf
    upper = np.inf

    for corner in range(4):
        low_q = static_height_to_q(ACTIVE_MIN)
        high_q = static_height_to_q(ACTIVE_MAX)

        low_hub = rotation @ wheel_position(low_q, corner)
        high_hub = rotation @ wheel_position(high_q, corner)

        # The BODY origin moves vertically in world coordinates.
        # Its contribution to normal distance is normal[2] * body_z.
        low_bound = (
            WHEEL_RADIUS - np.dot(normal, high_hub)
        ) / normal[2]

        high_bound = (
            WHEEL_RADIUS - np.dot(normal, low_hub)
        ) / normal[2]

        lower = max(lower, low_bound)
        upper = min(upper, high_bound)

    return float(lower), float(upper)


def solve_contact_travel(rotation, normal, body_z):
    q = np.empty(4)
    travel = np.empty(4)

    for corner in range(4):
        result = solve_corner_contact(
            normal,
            rotation,
            body_z,
            corner,
        )

        if result is None:
            return None

        q[corner] = result
        travel[corner] = ARM_LENGTH * np.sin(result)

    return q, travel


def solve_ride_geometry(
    normal,
    nominal_height,
    adaptive_height=False,
):
    """Solve levelling with independent suspension.

    Fixed mode preserves the requested flat-ground body height.

    Adaptive mode raises the body only as much as necessary to keep
    every wheel within the frozen active travel range. It never changes
    the wheel travel limits or mechanical stops.
    """

    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)

    if normal[2] <= POSITION_TOLERANCE:
        return RideGeometry(
            np.eye(3),
            np.zeros(4),
            np.zeros(4),
            0.0,
            90.0,
            False,
            False,
        )

    nominal_height = float(nominal_height)

    if not (
        LOW_PIVOT_HEIGHT - GEOMETRY_TOLERANCE
        <= nominal_height
        <= HIGH_PIVOT_HEIGHT + GEOMETRY_TOLERANCE
    ):
        raise ValueError("Invalid nominal ride height.")

    ground_angle = float(
        np.arccos(
            np.clip(normal[2], -1.0, 1.0)
        )
    )

    horizontal = np.linalg.norm(normal[:2])

    if horizontal < POSITION_TOLERANCE:
        rotation = np.eye(3)
        body_z = nominal_height

        solved = solve_contact_travel(
            rotation,
            normal,
            body_z,
        )

        if solved is None:
            return RideGeometry(
                rotation,
                np.zeros(4),
                np.zeros(4),
                body_z,
                0.0,
                False,
                False,
            )

        q, travel = solved

        return RideGeometry(
            rotation,
            q,
            travel,
            body_z,
            0.0,
            True,
            True,
        )

    uphill = normal[:2] / horizontal

    def configuration(residual_angle):
        body_normal = np.array(
            [
                uphill[0] * np.sin(residual_angle),
                uphill[1] * np.sin(residual_angle),
                np.cos(residual_angle),
            ]
        )

        rotation = rotation_from_normal(body_normal)

        if adaptive_height:
            minimum_z, maximum_z = body_height_interval(
                normal,
                rotation,
            )

            # The low ride must not be lower than its flat-ground
            # reference. It can rise when terrain geometry requires it.
            body_z = max(nominal_height, minimum_z)

            if body_z > maximum_z + GEOMETRY_TOLERANCE:
                return None

        else:
            body_z = nominal_height

        solved = solve_contact_travel(
            rotation,
            normal,
            body_z,
        )

        if solved is None:
            return None

        q, travel = solved

        return rotation, q, travel, body_z

    # First test a horizontal body. If it cannot contact all four
    # wheels inside the active travel, progressively allow residual tilt.
    samples = np.linspace(
        0.0,
        ground_angle,
        65,
    )

    first_feasible = None
    lower = 0.0
    upper = ground_angle

    for angle in samples:
        candidate = configuration(float(angle))

        if candidate is not None:
            first_feasible = candidate
            upper = float(angle)
            break

        lower = float(angle)

    if first_feasible is None:
        terrain_rotation = rotation_from_normal(normal)

        return RideGeometry(
            terrain_rotation,
            np.zeros(4),
            np.zeros(4),
            nominal_height,
            body_tilt_deg(terrain_rotation),
            False,
            False,
        )

    # Feasibility improves as body attitude approaches terrain attitude.
    # Find the smallest feasible residual angle without relaxing limits.
    best = first_feasible

    for _ in range(ATTITUDE_ITERATIONS):
        middle = 0.5 * (lower + upper)

        candidate = configuration(middle)

        if candidate is None:
            lower = middle
        else:
            upper = middle
            best = candidate

    rotation, q, travel, body_z = best

    residual_tilt = body_tilt_deg(rotation)

    return RideGeometry(
        rotation,
        q,
        travel,
        body_z,
        residual_tilt,
        True,
        True,
    )


def shock_motion_ratio(corner, q, slider_x):
    height = ARM_LENGTH * np.sin(q)
    delta = 0.0001

    low = max(MECHANICAL_MIN, height - delta)
    high = min(MECHANICAL_MAX, height + delta)

    if high <= low:
        return 0.0

    q_low = static_height_to_q(low)
    q_high = static_height_to_q(high)

    length_low = shock_length(corner, q_low, slider_x)
    length_high = shock_length(corner, q_high, slider_x)

    return float(
        -(length_high - length_low) / (high - low)
    )


def spring_state(q, required_wheel_loads):
    slider_positions = np.zeros(4)
    lengths = np.zeros(4)
    spring_forces = np.zeros(4)
    ratios = np.zeros(4)
    wheel_forces = np.zeros(4)

    feasible = True

    for corner in range(4):
        required = float(required_wheel_loads[corner])

        if required <= FORCE_TOLERANCE:
            feasible = False
            continue

        nominal_slider = slider_map(
            ARM_LENGTH * np.sin(q[corner]),
            corner,
        )

        nominal_ratio = abs(
            shock_motion_ratio(
                corner,
                q[corner],
                nominal_slider,
            )
        )

        if nominal_ratio < POSITION_TOLERANCE:
            feasible = False
            continue

        target_force = required / nominal_ratio

        target_length = (
            SHOCK_FREE_LENGTH - target_force / SHOCK_RATE
        )

        if not (
            SHOCK_MIN_LENGTH - GEOMETRY_TOLERANCE
            <= target_length
            <= SHOCK_MAX_LENGTH + GEOMETRY_TOLERANCE
        ):
            feasible = False
            continue

        slider_x = slider_position(
            corner,
            q[corner],
            target_length,
        )

        if slider_x is None:
            feasible = False
            continue

        actual_length = shock_length(
            corner,
            q[corner],
            slider_x,
        )

        spring_force = (
            SHOCK_FREE_LENGTH - actual_length
        ) * SHOCK_RATE

        ratio = abs(
            shock_motion_ratio(
                corner,
                q[corner],
                slider_x,
            )
        )

        slider_positions[corner] = slider_x
        lengths[corner] = actual_length
        spring_forces[corner] = spring_force
        ratios[corner] = ratio
        wheel_forces[corner] = spring_force * ratio

    return SpringState(
        slider_positions,
        lengths,
        spring_forces,
        ratios,
        wheel_forces,
        feasible,
    )


def convex_hull(points):
    points = sorted(
        map(
            tuple,
            np.unique(
                np.asarray(points, dtype=float),
                axis=0,
            ),
        )
    )

    if len(points) < 3:
        raise ValueError("At least three support points are required.")

    def cross(o, a, b):
        return (
            (a[0] - o[0]) * (b[1] - o[1])
            - (a[1] - o[1]) * (b[0] - o[0])
        )

    lower = []

    for point in points:
        while len(lower) >= 2 and cross(
            lower[-2], lower[-1], point
        ) <= 0.0:
            lower.pop()

        lower.append(point)

    upper = []

    for point in reversed(points):
        while len(upper) >= 2 and cross(
            upper[-2], upper[-1], point
        ) <= 0.0:
            upper.pop()

        upper.append(point)

    return np.array(lower[:-1] + upper[:-1])


def polygon_margin(point, polygon):
    distances = []

    for i in range(len(polygon)):
        a = polygon[i]
        b = polygon[(i + 1) % len(polygon)]

        edge = b - a
        length = np.linalg.norm(edge)

        if length < POSITION_TOLERANCE:
            continue

        distances.append(
            (
                edge[0] * (point[1] - a[1])
                - edge[1] * (point[0] - a[0])
            ) / length
        )

    return float(min(distances)) if distances else float("-inf")


def constrained_load_solution(matrix, rhs, preferred, weights):
    best = None
    best_cost = float("inf")

    for count in range(3, 5):
        for indices_tuple in combinations(range(4), count):
            indices = np.array(indices_tuple, dtype=int)

            a = matrix[:, indices]
            f0 = preferred[indices]
            w = weights[indices]

            gram = (a * w[None, :]) @ a.T

            if np.linalg.matrix_rank(gram) < 3:
                continue

            try:
                correction = np.linalg.solve(
                    gram,
                    rhs - a @ f0,
                )
            except np.linalg.LinAlgError:
                continue

            solution = f0 + w * (a.T @ correction)

            if np.any(solution < -FORCE_TOLERANCE):
                continue

            solution = np.maximum(solution, 0.0)

            if np.linalg.norm(a @ solution - rhs) > FORCE_TOLERANCE:
                continue

            cost = float(
                np.sum((solution - f0) ** 2 / w)
            )

            if cost < best_cost:
                best = np.zeros(4)
                best[indices] = solution
                best_cost = cost

    return best


def support_geometry(contact_points, cog, normal):
    axis_x, axis_y = terrain_basis(normal)

    projection = cog - (
        cog[2] / normal[2]
    ) * normal

    local_contacts = np.column_stack(
        [
            contact_points @ axis_x,
            contact_points @ axis_y,
        ]
    )

    local_projection = np.array(
        [
            np.dot(projection, axis_x),
            np.dot(projection, axis_y),
        ]
    )

    polygon = convex_hull(local_contacts)

    margin = polygon_margin(
        local_projection,
        polygon,
    )

    height = float(np.dot(normal, cog))

    return polygon, local_projection, margin, height


def tipping_moment_ratio(polygon, projection, height, slope_angle):
    if height <= POSITION_TOLERANCE:
        return 0.0

    tangent = np.tan(slope_angle)

    if tangent < POSITION_TOLERANCE:
        return float("inf")

    ratios = []

    for i in range(len(polygon)):
        a = polygon[i]
        b = polygon[(i + 1) % len(polygon)]

        edge = b - a
        length = np.linalg.norm(edge)

        if length < POSITION_TOLERANCE:
            continue

        inward = (
            edge[0] * (projection[1] - a[1])
            - edge[1] * (projection[0] - a[0])
        ) / length

        ratios.append(
            max(inward, 0.0) / (height * tangent)
        )

    return float(min(ratios)) if ratios else 0.0


def spring_weighted_loads(
    contact_points,
    cog,
    total_mass,
    normal,
    springs,
):
    axis_x, axis_y = terrain_basis(normal)

    local_contacts = np.column_stack(
        [
            contact_points @ axis_x,
            contact_points @ axis_y,
        ]
    )

    projection = cog - (
        cog[2] / normal[2]
    ) * normal

    local_cog = np.array(
        [
            np.dot(projection, axis_x),
            np.dot(projection, axis_y),
        ]
    )

    normal_force = total_mass * GRAVITY * normal[2]

    matrix = np.vstack(
        [
            np.ones(4),
            local_contacts[:, 0],
            local_contacts[:, 1],
        ]
    )

    rhs = normal_force * np.array(
        [
            1.0,
            local_cog[0],
            local_cog[1],
        ]
    )

    wheel_rates = (
        SHOCK_RATE * springs.motion_ratio**2
    )

    weights = 1.0 / np.maximum(
        wheel_rates,
        POSITION_TOLERANCE,
    )

    return constrained_load_solution(
        matrix,
        rhs,
        springs.wheel_force,
        weights,
    )


def analyse(
    roll_deg,
    pitch_deg,
    ride_height,
    payload=False,
    arm=False,
    adaptive_height=False,
):
    normal = terrain_normal(roll_deg, pitch_deg)

    geometry = solve_ride_geometry(
        normal,
        ride_height,
        adaptive_height=adaptive_height,
    )

    slope = float(
        np.degrees(
            np.arccos(
                np.clip(normal[2], -1.0, 1.0)
            )
        )
    )

    if not geometry.feasible:
        return StabilityResult(
            slope,
            geometry.residual_tilt_deg,
            0.0,
            float("-inf"),
            0.0,
            0.0,
            False,
            0.0,
            0.0,
            geometry.travel.copy(),
            np.zeros(4),
            False,
            False,
            geometry.body_z,
        )

    downhill = downhill_direction(
        normal,
        geometry.rotation,
    )

    items = mass_table(
        geometry.q,
        payload=payload,
        arm=arm,
        downhill=downhill,
    )

    total_mass, cog_body = centre_of_gravity(items)

    cog_world = geometry.rotation @ cog_body
    cog_world[2] += geometry.body_z

    wheel_world = (
        geometry.rotation @ wheel_positions(geometry.q).T
    ).T

    wheel_world[:, 2] += geometry.body_z

    contact_points = (
        wheel_world - WHEEL_RADIUS * normal
    )

    normal_load = (
        total_mass * GRAVITY * normal[2]
    )

    provisional = spring_state(
        geometry.q,
        np.full(4, normal_load / 4.0),
    )

    if not provisional.feasible:
        return StabilityResult(
            slope,
            geometry.residual_tilt_deg,
            0.0,
            float("-inf"),
            0.0,
            0.0,
            False,
            float(cog_world[2]),
            total_mass,
            geometry.travel.copy(),
            np.zeros(4),
            False,
            geometry.levelled,
            geometry.body_z,
        )

    loads = np.zeros(4)
    springs = provisional

    for _ in range(LOAD_ITERATIONS):
        new_loads = spring_weighted_loads(
            contact_points,
            cog_world,
            total_mass,
            normal,
            springs,
        )

        if new_loads is None:
            break

        updated_springs = spring_state(
            geometry.q,
            new_loads,
        )

        if not updated_springs.feasible:
            loads = new_loads
            springs = updated_springs
            break

        change = float(
            np.max(np.abs(new_loads - loads))
        )

        loads = new_loads
        springs = updated_springs

        if change < FORCE_TOLERANCE:
            break

    if np.sum(loads) <= POSITION_TOLERANCE:
        return StabilityResult(
            slope,
            geometry.residual_tilt_deg,
            0.0,
            float("-inf"),
            0.0,
            0.0,
            False,
            float(cog_world[2]),
            total_mass,
            geometry.travel.copy(),
            loads,
            False,
            geometry.levelled,
            geometry.body_z,
        )

    spring_error = (
        float(np.max(np.abs(springs.wheel_force - loads)))
        if springs.feasible
        else float("inf")
    )

    polygon, projection, margin, height = support_geometry(
        contact_points,
        cog_world,
        normal,
    )

    slope_angle = float(
        np.arccos(
            np.clip(normal[2], -1.0, 1.0)
        )
    )

    ratio = tipping_moment_ratio(
        polygon,
        projection,
        height,
        slope_angle,
    )

    tangential_force = (
        total_mass
        * GRAVITY
        * np.sin(slope_angle)
    )

    grip_ratio = (
        FRICTION_COEFFICIENT * normal_load
        / max(
            SAFETY_FACTOR * tangential_force,
            POSITION_TOLERANCE,
        )
    )

    minimum_load = float(np.min(loads))

    four_contact = bool(
        np.all(loads >= MIN_WHEEL_LOAD)
    )

    travel_feasible = bool(
        np.all(geometry.travel >= ACTIVE_MIN - GEOMETRY_TOLERANCE)
        and np.all(geometry.travel <= ACTIVE_MAX + GEOMETRY_TOLERANCE)
    )

    spring_equilibrium = bool(
        springs.feasible
        and spring_error <= max(
            FORCE_TOLERANCE,
            0.01 * total_mass * GRAVITY,
        )
    )

    safe = bool(
        geometry.feasible
        and travel_feasible
        and spring_equilibrium
        and four_contact
        and margin > 0.0
        and ratio >= SAFETY_FACTOR
        and grip_ratio >= 1.0
    )

    return StabilityResult(
        slope_deg=slope,
        residual_tilt_deg=geometry.residual_tilt_deg,
        minimum_load_n=minimum_load,
        margin_mm=1000.0 * margin,
        safety_ratio=ratio,
        grip_ratio=grip_ratio,
        safe=safe,
        cog_height_m=float(height),
        mass_kg=total_mass,
        leg_positions=geometry.travel.copy(),
        wheel_loads_n=loads.copy(),
        feasible=(
            geometry.feasible
            and travel_feasible
            and spring_equilibrium
        ),
        levelled=geometry.levelled,
        body_height_m=geometry.body_z,
    )


def slope_cases():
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
    return {
        "chassis": (False, False),
        "payload_50kg": (True, False),
        "payload_50kg_arm_15kg": (True, True),
    }


def ride_cases():
    return {
        "low": LOW_PIVOT_HEIGHT,
        "high": HIGH_PIVOT_HEIGHT,
    }


def largest_safe_slope(results):
    largest = None

    for result in results:
        if not result.safe:
            break

        largest = result.slope_deg

    return largest


def print_mass_table():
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
        reference_travel = (
            ACTIVE_MAX if ride_name == "low" else ACTIVE_MIN
        )

        q = np.full(
            4,
            static_height_to_q(reference_travel),
        )

        items = mass_table(q)

        print(f"\n{ride_name.upper()} RIDE")

        for item in items:
            x, y, z = item.position * 1000.0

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
            f"CoG above ground at flat reference: "
            f"{height + cog[2]:.3f} m"
        )

        if mass > 180.0:
            print("WARNING: Chassis exceeds 180 kg budget.")

        if ride_name == "low" and height + cog[2] > 0.300:
            print("WARNING: Low-reference CoG exceeds 300 mm.")

        if ride_name == "low" and abs(
            mass + PAYLOAD_MASS - 261.0
        ) > 1.0:
            print(
                "WARNING: Mass differs from the conservative "
                "261 kg loaded model baseline."
            )


def print_results():
    print("\nSTATIC STABILITY ANALYSIS")

    print(f"Required tipping factor: {SAFETY_FACTOR:.2f}")
    print(f"Assumed friction coefficient: {FRICTION_COEFFICIENT:.2f}")

    print(
        "Four loaded contacts, feasible active travel, "
        "spring equilibrium and traction are required."
    )

    print(
        "Tyre deformation, soil sinkage, dynamic loads and "
        "contact-patch validation remain outside this model."
    )

    for ride_name, ride_height in ride_cases().items():
        for adaptive in (False, True):
            mode = (
                "ADAPTIVE_LOWEST_LEVELLED_HEIGHT"
                if adaptive
                else "FIXED_REFERENCE_HEIGHT"
            )

            for case_name, (payload, arm) in load_cases().items():
                for slope_name, (maximum, angles) in slope_cases().items():

                    print(
                        f"\nRIDE={ride_name.upper()} "
                        f"MODE={mode} "
                        f"LOAD={case_name} "
                        f"SLOPE={slope_name.upper()}"
                    )

                    print(
                        f"{'Slope':>7}"
                        f"{'Tilt':>9}"
                        f"{'Body Z':>10}"
                        f"{'Min load':>12}"
                        f"{'Margin':>11}"
                        f"{'Factor':>10}"
                        f"{'Grip':>9}"
                        f"{'Status':>10}"
                    )

                    print(
                        f"{'deg':>7}"
                        f"{'deg':>9}"
                        f"{'mm':>10}"
                        f"{'N':>12}"
                        f"{'mm':>11}"
                        f"{'':>10}"
                        f"{'':>9}"
                        f"{'':>10}"
                    )

                    print("-" * 88)

                    results = []

                    slopes = np.arange(
                        0.0,
                        maximum + SLOPE_STEP / 2.0,
                        SLOPE_STEP,
                    )

                    for slope in slopes:
                        roll, pitch = angles(float(slope))

                        result = analyse(
                            roll,
                            pitch,
                            ride_height,
                            payload=payload,
                            arm=arm,
                            adaptive_height=adaptive,
                        )

                        results.append(result)

                        if not result.feasible:
                            status = "LEVELLING FAIL"
                        elif result.safe:
                            status = "SAFE"
                        else:
                            status = "UNSAFE"

                        print(
                            f"{slope:>7.1f}"
                            f"{result.residual_tilt_deg:>9.2f}"
                            f"{result.body_height_m * 1000:>10.1f}"
                            f"{result.minimum_load_n:>12.1f}"
                            f"{result.margin_mm:>11.1f}"
                            f"{result.safety_ratio:>10.2f}"
                            f"{result.grip_ratio:>9.2f}"
                            f"{status:>10}"
                        )

                    largest = largest_safe_slope(results)

                    if largest is None:
                        print(
                            "Largest continuously safe slope: NONE"
                        )
                    else:
                        print(
                            "Largest continuously safe slope: "
                            f"{largest:.1f} deg"
                        )

                    failed = next(
                        (
                            result
                            for result in results
                            if not result.feasible
                        ),
                        None,
                    )

                    if failed is None:
                        print(
                            "Levelling feasibility: WORKING "
                            "throughout the tested slope range."
                        )
                    else:
                        print(
                            "Levelling feasibility: FAILED at "
                            f"{failed.slope_deg:.1f} degrees."
                        )


def validate_geometry():
    if not np.isclose(
        ACTIVE_MAX - ACTIVE_MIN,
        ACTIVE_TRAVEL,
    ):
        raise ValueError("Invalid active travel.")

    if ACTIVE_MIN < MECHANICAL_MIN:
        raise ValueError("Active droop exceeds mechanical travel.")

    if ACTIVE_MAX > MECHANICAL_MAX:
        raise ValueError("Active bump exceeds mechanical travel.")

    if not np.isclose(
        LEVER_RADIUS / ARM_LENGTH,
        120.0 / 350.0,
    ):
        raise ValueError("Incorrect frozen motion ratio.")

    if not np.isclose(
        FRONT_SLIDER_MAX - FRONT_SLIDER_MIN,
        0.103,
    ):
        raise ValueError("Incorrect front slider travel.")

    if not np.isclose(
        REAR_SLIDER_OFFSET,
        0.060,
    ):
        raise ValueError("Incorrect rear slider offset.")

    if len(CORNER_SIGNS) != 4:
        raise ValueError("Exactly four corners are required.")

    if any(mass <= 0.0 for mass in CORNER_MASSES.values()):
        raise ValueError("Corner masses must be positive.")

    if any(mass <= 0.0 for _, mass, _ in BODY_ITEMS):
        raise ValueError("Body masses must be positive.")

    if not np.isclose(
        SHOCK_MAX_LENGTH - SHOCK_MIN_LENGTH,
        SHOCK_STROKE,
    ):
        raise ValueError("Shock stroke does not match eye-to-eye limits.")

    if not np.isclose(
        SHOCK_FREE_LENGTH,
        SHOCK_MAX_LENGTH,
    ):
        raise ValueError("Shock free length must equal maximum eye-to-eye length.")

    if not np.isclose(
        SHOCK_NOMINAL_LENGTH,
        0.205,
    ):
        raise ValueError("Incorrect nominal shock reference length.")

    for height in (ACTIVE_MIN, ACTIVE_MAX, 0.0):
        q = static_height_to_q(height)

        for corner in range(4):
            sx, _ = CORNER_SIGNS[corner]

            slider = slider_map(height, corner)

            expected_min = (
                FRONT_SLIDER_MIN
                if sx > 0
                else FRONT_SLIDER_MIN - REAR_SLIDER_OFFSET
            )

            expected_max = (
                FRONT_SLIDER_MAX
                if sx > 0
                else FRONT_SLIDER_MAX - REAR_SLIDER_OFFSET
            )

            if not (
                expected_min - GEOMETRY_TOLERANCE
                <= slider
                <= expected_max + GEOMETRY_TOLERANCE
            ):
                raise ValueError(
                    f"{CORNER_NAMES[corner]} slider outside rail limits."
                )

            length = shock_length(
                corner,
                q,
                slider,
            )

            if not (
                SHOCK_MIN_LENGTH - 0.001
                <= length
                <= SHOCK_MAX_LENGTH + 0.001
            ):
                raise ValueError(
                    f"{CORNER_NAMES[corner]} shock geometry "
                    f"outside stroke at travel {height:.3f} m."
                )

    for corner in range(4):
        sx, _ = CORNER_SIGNS[corner]

        eye = lever_eye(corner, 0.0)

        expected_z = (
            -LEVER_RADIUS if sx > 0 else LEVER_RADIUS
        )

        if not np.isclose(eye[2], expected_z):
            raise ValueError(
                f"{CORNER_NAMES[corner]} lever orientation conflicts with SPEC."
            )

    for corner in (0, 2):
        if not np.isclose(
            slider_map(ACTIVE_MIN, corner),
            FRONT_SLIDER_MIN
            - (0.0 if corner == 0 else REAR_SLIDER_OFFSET),
        ):
            raise ValueError("Slider minimum conflicts with SPEC.")

        if not np.isclose(
            slider_map(ACTIVE_MAX, corner),
            FRONT_SLIDER_MAX
            - (0.0 if corner == 0 else REAR_SLIDER_OFFSET),
        ):
            raise ValueError("Slider maximum conflicts with SPEC.")

    # Verify that the adaptive solver does not alter the active limits.
    normal = terrain_normal(25.0, 0.0)

    geometry = solve_ride_geometry(
        normal,
        LOW_PIVOT_HEIGHT,
        adaptive_height=True,
    )

    if geometry.feasible:
        if np.any(
            geometry.travel < ACTIVE_MIN - GEOMETRY_TOLERANCE
        ):
            raise ValueError("Adaptive levelling exceeds maximum droop.")

        if np.any(
            geometry.travel > ACTIVE_MAX + GEOMETRY_TOLERANCE
        ):
            raise ValueError("Adaptive levelling exceeds maximum bump.")

        for corner in range(4):
            residual = contact_residual(
                normal,
                geometry.rotation,
                geometry.body_z,
                corner,
                geometry.q[corner],
            )

            if abs(residual) > 1e-6:
                raise ValueError(
                    f"{CORNER_NAMES[corner]} tyre contact is not geometrically closed."
                )


def main():
    validate_geometry()
    print_mass_table()
    print_results()


if __name__ == "__main__":
    main()
