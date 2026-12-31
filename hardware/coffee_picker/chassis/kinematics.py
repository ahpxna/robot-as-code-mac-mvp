"""Four-corner wheel-leg kinematics and geometric clearance audit.

Units: mm, kg, N, radians. Coordinates follow SPEC.md.
"""

import itertools
import math
from dataclasses import dataclass

import numpy as np


ARM_LENGTH = 350.0
ARM_WIDTH = 100.0
ARM_THICKNESS = 40.0
UPPER_ARM_Z = 110.0

FRONT_PIVOT_X = 30.0
REAR_PIVOT_X = -30.0
PIVOT_Y = 340.0

STEER_OFFSET_X = 60.0
WHEEL_OFFSET_Z = -265.0

WHEEL_RADIUS = 205.0
TYRE_WIDTH = 110.0
TYRE_CLEARANCE = 20.0

MOTOR_INBOARD_REACH = 215.0
MOTOR_DIAMETER = 90.0
MOTOR_RADIUS = MOTOR_DIAMETER / 2.0

TRACK = 680.0
WHEELBASE = 880.0

Q_LIMIT = math.radians(36.9)
STEER_LIMIT = math.radians(45.0)

ACTIVE_MIN = -174.0
ACTIVE_MAX = 126.0
PASSIVE_BUMP = 84.0
PASSIVE_DROOP = 36.0
WHEEL_TRAVEL_LIMIT = 210.0

LEVER_RADIUS = 120.0
SPRING_Y = 40.0
ACTUATOR_Y = 105.0

COILOVER_FREE_LENGTH = 220.0
COILOVER_MIN_LENGTH = 170.0
COILOVER_MAX_LENGTH = 220.0
COILOVER_RADIUS = 31.0
SPRING_RATE = 70.0

SPRUNG_MASS = 140.0
CORNER_COUNT = 4
GRAVITY = 9.81
SPRUNG_CORNER_LOAD = SPRUNG_MASS * GRAVITY / CORNER_COUNT

FRONT_SLIDER_MIN = 175.0
FRONT_SLIDER_MAX = 279.0
REAR_SLIDER_MIN = 115.0
REAR_SLIDER_MAX = 219.0

ACTUATOR_RADIUS = 32.0
ACTUATOR_RETRACTED = 300.0
ACTUATOR_STROKE_USED = 110.0
ACTUATOR_STROKE_ORDERED = 150.0
ACTUATOR_PULL_RATING = 5500.0
ACTUATOR_STATIC_HOLDING_RATING = 9000.0

SHAFT_RADIUS = 20.0
SHAFT_INBOARD_Y = 20.0

BODY_UNDERSIDE = -194.0
BODY_TOP = 165.0

TUNNEL_HALF_WIDTH = 150.0
TUNNEL_END_HALF_WIDTH = 125.0
TUNNEL_CENTRE_HALF_LENGTH = 230.0
TUNNEL_END_X = 300.0

POD_X_MIN = -150.0
POD_X_MAX = 150.0
POD_Y_MIN = 155.0
POD_Y_MAX = 280.0
POD_Z_MIN = -194.0
POD_Z_MAX = -35.0

ELECTRONICS_MIN = np.array([-290.0, -120.0, -185.0])
ELECTRONICS_MAX = np.array([-135.0, 120.0, -40.0])

ARM_Y_MIN = 290.0
ARM_Y_MAX = 390.0

Q_SAMPLES = 121
STEER_SAMPLES = 91
SLIDER_SAMPLES = 41
STATIC_SAMPLES = 61

EPS = 1e-8
GEOMETRY_TOLERANCE = 1e-7

# The lower arm is not an axis-aligned bounding box. The steering
# clearance calculation uses its actual oriented rectangular solid.
#
# The arm shift calculation is diagnostic only. It does not silently
# change the frozen pivot or arm geometry.
ARM_SHIFT_DIRECTION_FRONT = -1.0
ARM_SHIFT_DIRECTION_REAR = 1.0


@dataclass(frozen=True)
class Conflict:
    name: str
    clearance: float
    required: float
    context: str


def _pivot_x(rear):
    return REAR_PIVOT_X if rear else FRONT_PIVOT_X


def _direction(rear):
    return -1.0 if rear else 1.0


def _height(q):
    return ARM_LENGTH * math.sin(float(q))


def _validate_q(q):
    q = float(q)

    if not math.isfinite(q) or abs(q) > Q_LIMIT + EPS:
        raise ValueError(
            f"q outside mechanical stops: {math.degrees(q):.6f} deg"
        )

    return q


def _slider_limits(rear):
    return (
        (REAR_SLIDER_MIN, REAR_SLIDER_MAX)
        if rear
        else (FRONT_SLIDER_MIN, FRONT_SLIDER_MAX)
    )


def _wheel_position(q, rear):
    q = _validate_q(q)

    return np.array([
        _pivot_x(rear)
        + _direction(rear)
        * (ARM_LENGTH * math.cos(q) + STEER_OFFSET_X),
        PIVOT_Y,
        _height(q) + WHEEL_OFFSET_Z,
    ])


def wheel_position(q):
    """Return front-left wheel centre in BODY coordinates."""
    return _wheel_position(q, False)


def q_from_height(h):
    """Return arm angle for a wheel displacement relative to q=0."""
    h = float(h)
    maximum = ARM_LENGTH * math.sin(Q_LIMIT)

    if not math.isfinite(h) or abs(h) > maximum + EPS:
        raise ValueError(
            f"height outside mechanical travel: {h:.6f} mm"
        )

    return math.asin(np.clip(h / ARM_LENGTH, -1.0, 1.0))


def lever_end(q, rear):
    """Return spring lever eye in BODY coordinates."""
    q = _validate_q(q)
    sign = 1.0 if rear else -1.0

    return np.array([
        _pivot_x(rear) + LEVER_RADIUS * math.sin(q),
        SPRING_Y,
        sign * LEVER_RADIUS * math.cos(q),
    ])


def _slider_eye(slider_x, rear):
    return np.array([
        float(slider_x),
        SPRING_Y,
        LEVER_RADIUS if rear else -LEVER_RADIUS,
    ])


def coilover_length(q, slider_x, rear):
    """Return coilover eye-to-eye length."""
    return float(np.linalg.norm(
        _slider_eye(slider_x, rear) - lever_end(q, rear)
    ))


def _coilover_derivative(q, slider_x, rear):
    """Return dL/dq at fixed slider position."""
    q = _validate_q(q)
    delta = _slider_eye(slider_x, rear) - lever_end(q, rear)
    length = float(np.linalg.norm(delta))

    if length <= EPS:
        raise ValueError("zero coilover length")

    sign = 1.0 if rear else -1.0

    dlever = np.array([
        LEVER_RADIUS * math.cos(q),
        0.0,
        -sign * LEVER_RADIUS * math.sin(q),
    ])

    return -float(np.dot(delta, dlever)) / length


def _coilover_height_derivative(q, slider_x, rear):
    return (
        _coilover_derivative(q, slider_x, rear)
        / (ARM_LENGTH * math.cos(q))
    )


def _compression_ratio(q, slider_x, rear):
    return -_coilover_height_derivative(q, slider_x, rear)


def _spring_force(q, slider_x, rear):
    return SPRING_RATE * (
        COILOVER_FREE_LENGTH - coilover_length(q, slider_x, rear)
    )


def _equilibrium_residual(slider_x, q, wheel_load, rear):
    return (
        _spring_force(q, slider_x, rear)
        * _compression_ratio(q, slider_x, rear)
        - wheel_load
    )


def _bisect(function, low, high, tolerance=1e-10):
    f_low = function(low)
    f_high = function(high)

    if abs(f_low) <= tolerance:
        return low

    if abs(f_high) <= tolerance:
        return high

    if f_low * f_high > 0:
        raise ValueError(
            f"equilibrium not bracketed: "
            f"f({low:.6f})={f_low:.6f}, "
            f"f({high:.6f})={f_high:.6f}"
        )

    for _ in range(100):
        middle = (low + high) / 2.0
        f_middle = function(middle)

        if abs(f_middle) <= tolerance or high - low <= tolerance:
            return middle

        if f_low * f_middle <= 0:
            high = middle
        else:
            low = middle
            f_low = f_middle

    return (low + high) / 2.0


def _equilibrium_slider(q, wheel_load, rear):
    """Find spring equilibrium; rail violations are audited separately."""
    minimum, maximum = _slider_limits(rear)

    def residual(slider):
        return _equilibrium_residual(slider, q, wheel_load, rear)

    low, high = minimum, maximum
    f_low, f_high = residual(low), residual(high)

    if f_low * f_high <= 0:
        return _bisect(residual, low, high)

    span = maximum - minimum

    for _ in range(100):
        low -= span
        high += span

        f_low, f_high = residual(low), residual(high)

        if f_low * f_high <= 0:
            return _bisect(residual, low, high)

    raise ValueError("no spring equilibrium found over extended slider range")


def slider_for_height(h, rear):
    """Return loaded spring-equilibrium slider position."""
    return _equilibrium_slider(
        q_from_height(h),
        SPRUNG_CORNER_LOAD,
        rear,
    )


def _wheel_rate_components(q, slider_x, k_spring, rear):
    q = _validate_q(q)
    h = ARM_LENGTH * math.sin(q)

    ratio = _compression_ratio(q, slider_x, rear)
    spring_force = k_spring * (
        COILOVER_FREE_LENGTH - coilover_length(q, slider_x, rear)
    )

    step = 1e-3
    maximum = ARM_LENGTH * math.sin(Q_LIMIT)

    h_low = max(-maximum, h - step)
    h_high = min(maximum, h + step)

    if h_high - h_low <= EPS:
        raise ValueError("wheel-rate derivative unavailable")

    ratio_low = _compression_ratio(
        q_from_height(h_low), slider_x, rear
    )
    ratio_high = _compression_ratio(
        q_from_height(h_high), slider_x, rear
    )

    return (
        ratio,
        (ratio_high - ratio_low) / (h_high - h_low),
        spring_force,
    )


def motion_ratio(q):
    """Return nominal vertical lever-to-wheel motion ratio."""
    _validate_q(q)
    return LEVER_RADIUS / ARM_LENGTH


def wheel_rate(q, k_spring):
    """Return local wheel rate at fixed slider position."""
    q = _validate_q(q)
    k_spring = float(k_spring)

    if not math.isfinite(k_spring) or k_spring < 0:
        raise ValueError("spring rate must be finite and nonnegative")

    slider = _equilibrium_slider(q, SPRUNG_CORNER_LOAD, False)

    ratio, dr_dh, spring_force = _wheel_rate_components(
        q, slider, k_spring, False
    )

    return k_spring * ratio**2 + spring_force * dr_dh


def _coilover_slider_derivative(q, slider_x, rear):
    delta = _slider_eye(slider_x, rear) - lever_end(q, rear)
    length = float(np.linalg.norm(delta))

    if length <= EPS:
        raise ValueError("zero coilover length")

    return float(delta[0] / length)


def actuator_force(q, slider_x, wheel_load, rear=False):
    """Return signed slider force required to balance a wheel load."""
    q = _validate_q(q)
    wheel_load = float(wheel_load)

    if not math.isfinite(wheel_load):
        raise ValueError("wheel load must be finite")

    dlength_dq = _coilover_derivative(q, slider_x, rear)
    dlength_dx = _coilover_slider_derivative(q, slider_x, rear)

    if abs(dlength_dq) <= EPS:
        if wheel_load == 0:
            return 0.0

        return math.copysign(math.inf, wheel_load)

    return (
        wheel_load
        * ARM_LENGTH * math.cos(q)
        * dlength_dx
        / dlength_dq
    )


def _segment_distance(a, b, c, d):
    """Return shortest distance between two 3D line segments."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    d = np.asarray(d, dtype=float)

    u = b - a
    v = d - c
    w = a - c

    aa = float(np.dot(u, u))
    bb = float(np.dot(u, v))
    cc = float(np.dot(v, v))
    dd = float(np.dot(u, w))
    ee = float(np.dot(v, w))

    if aa <= EPS and cc <= EPS:
        return float(np.linalg.norm(a - c))

    if aa <= EPS:
        t = np.clip(ee / cc, 0.0, 1.0)
        return float(np.linalg.norm(a - c - t * v))

    if cc <= EPS:
        s = np.clip(-dd / aa, 0.0, 1.0)
        return float(np.linalg.norm(a + s * u - c))

    determinant = aa * cc - bb * bb

    if determinant <= EPS:
        s = 0.0
    else:
        s = np.clip(
            (bb * ee - cc * dd) / determinant,
            0.0,
            1.0,
        )

    t = (bb * s + ee) / cc

    if t < 0.0:
        t = 0.0
        s = np.clip(-dd / aa, 0.0, 1.0)
    elif t > 1.0:
        t = 1.0
        s = np.clip((bb - dd) / aa, 0.0, 1.0)

    return float(np.linalg.norm(w + s * u - t * v))


def _closest_simplex(points):
    """Find the closest point to the origin in a simplex's convex hull."""
    points = np.asarray(points, dtype=float)
    count = len(points)

    best_distance = math.inf
    best_point = None
    best_points = None

    for size in range(1, min(count, 4) + 1):
        for indices in itertools.combinations(range(count), size):
            subset = points[list(indices)]
            gram = subset @ subset.T

            matrix = np.empty((size + 1, size + 1))
            matrix[:size, :size] = 2.0 * gram
            matrix[:size, size] = 1.0
            matrix[size, :size] = 1.0
            matrix[size, size] = 0.0

            target = np.zeros(size + 1)
            target[size] = 1.0

            weights = np.linalg.lstsq(
                matrix, target, rcond=None
            )[0][:size]

            if np.min(weights) < -1e-9:
                continue

            weights = np.maximum(weights, 0.0)
            total = float(np.sum(weights))

            if total <= EPS:
                continue

            weights /= total
            closest = weights @ subset
            distance = float(np.dot(closest, closest))

            if distance < best_distance:
                best_distance = distance
                best_point = closest
                best_points = [
                    subset[i]
                    for i, weight in enumerate(weights)
                    if weight > 1e-10
                ]

    if best_point is None:
        raise ArithmeticError("GJK simplex reduction failed")

    return best_point, best_points


def _gjk_distance(support, initial_direction):
    """Distance between two convex solids using their Minkowski support."""
    direction = np.asarray(initial_direction, dtype=float)

    if np.linalg.norm(direction) <= EPS:
        direction = np.array([1.0, 0.0, 0.0])

    simplex = [support(direction)]
    closest, simplex = _closest_simplex(simplex)

    for _ in range(100):
        distance_squared = float(np.dot(closest, closest))

        if distance_squared <= GEOMETRY_TOLERANCE**2:
            return 0.0

        direction = -closest
        candidate = support(direction)

        improvement = (
            distance_squared
            - float(np.dot(closest, candidate))
        )

        if improvement <= GEOMETRY_TOLERANCE * max(
            1.0, distance_squared
        ):
            return math.sqrt(distance_squared)

        if any(
            np.linalg.norm(candidate - point)
            <= GEOMETRY_TOLERANCE
            for point in simplex
        ):
            return math.sqrt(distance_squared)

        simplex.append(candidate)
        closest, simplex = _closest_simplex(simplex)

    return float(np.linalg.norm(closest))


def _cylinder_support(centre, axis, half_length, radius, direction):
    """Support point of a finite solid cylinder."""
    direction = np.asarray(direction, dtype=float)
    axial = float(np.dot(direction, axis))

    point = centre + (
        half_length * axis
        if axial >= 0.0
        else -half_length * axis
    )

    radial = direction - axial * axis
    radial_length = float(np.linalg.norm(radial))

    if radial_length > EPS:
        point = point + radius * radial / radial_length

    return point


def _box_support(low, high, direction):
    direction = np.asarray(direction, dtype=float)
    return np.where(direction >= 0.0, high, low)


def _cylinder_box_distance(
    centre,
    axis,
    half_length,
    radius,
    low,
    high,
):
    """GJK distance between a finite solid cylinder and an AABB."""
    centre = np.asarray(centre, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)

    def support(direction):
        return (
            _cylinder_support(
                centre, axis, half_length, radius, direction
            )
            - _box_support(low, high, -direction)
        )

    return _gjk_distance(
        support,
        (low + high) / 2.0 - centre,
    )


def _arm_solid(q, rear, right, shift=0.0):
    """Return the actual oriented lower-arm rectangular solid.

    Its longitudinal axis follows the 350 mm arm. Its cross-section
    is 100 mm wide and 40 mm thick. The optional shift is diagnostic.
    """
    q = _validate_q(q)

    pivot = np.array([
        _pivot_x(rear),
        PIVOT_Y,
        0.0,
    ])

    outer = np.array([
        _pivot_x(rear)
        + _direction(rear) * ARM_LENGTH * math.cos(q),
        PIVOT_Y,
        ARM_LENGTH * math.sin(q),
    ])

    pivot = _mirror(pivot, right)
    outer = _mirror(outer, right)

    centre = (pivot + outer) / 2.0
    centre[0] += shift

    longitudinal = outer - pivot
    longitudinal /= np.linalg.norm(longitudinal)

    lateral = np.array([0.0, 1.0, 0.0])
    if right:
        lateral[1] = -1.0

    thickness_axis = np.cross(longitudinal, lateral)
    thickness_axis /= np.linalg.norm(thickness_axis)

    return (
        centre,
        longitudinal,
        lateral,
        thickness_axis,
        np.array([
            ARM_LENGTH / 2.0,
            ARM_WIDTH / 2.0,
            ARM_THICKNESS / 2.0,
        ]),
    )


def _arm_support(centre, axes, half_extents, direction):
    point = np.asarray(centre, dtype=float).copy()

    for axis, half_extent in zip(axes, half_extents):
        point += (
            half_extent * axis
            if np.dot(direction, axis) >= 0.0
            else -half_extent * axis
        )

    return point


def _cylinder_arm_distance(
    tyre_centre,
    tyre_axis,
    tyre_half_length,
    tyre_radius,
    arm,
):
    """Exact convex-solid clearance between tyre and oriented arm."""
    (
        arm_centre,
        longitudinal,
        lateral,
        thickness_axis,
        half_extents,
    ) = arm

    axes = (
        longitudinal,
        lateral,
        thickness_axis,
    )

    def support(direction):
        tyre_point = _cylinder_support(
            tyre_centre,
            tyre_axis,
            tyre_half_length,
            tyre_radius,
            direction,
        )

        arm_point = _arm_support(
            arm_centre,
            axes,
            half_extents,
            -direction,
        )

        return tyre_point - arm_point

    return _gjk_distance(
        support,
        np.asarray(arm_centre) - np.asarray(tyre_centre),
    )


def _tyre_axis(steer, right=False):
    """Return wheel axle direction in BODY coordinates."""
    effective_steer = -steer if right else steer

    return np.array([
        -math.sin(effective_steer),
        math.cos(effective_steer) * (-1.0 if right else 1.0),
        0.0,
    ])


def _wheel_centre(q, rear, right):
    return _mirror(_wheel_position(q, rear), right)


def _tyre_cylinder(centre, steer, right=False):
    return (
        np.asarray(centre, dtype=float),
        _tyre_axis(steer, right),
        TYRE_WIDTH / 2.0,
        WHEEL_RADIUS,
    )


def _motor_cylinder(centre, steer, right=False):
    axis = _tyre_axis(steer, right)
    inward = -axis

    motor_centre = (
        np.asarray(centre, dtype=float)
        + inward * (
            TYRE_WIDTH / 2.0 + MOTOR_INBOARD_REACH
        ) / 2.0
    )

    motor_length = MOTOR_INBOARD_REACH - TYRE_WIDTH / 2.0

    return (
        motor_centre,
        axis,
        motor_length / 2.0,
        MOTOR_RADIUS,
    )


def _cylinder_aabb_bounds(centres, axes, half_lengths, radii):
    """Vectorised world-axis bounds for finite circular cylinders."""
    axes = np.asarray(axes, dtype=float)
    centres = np.asarray(centres, dtype=float)
    half_lengths = np.asarray(half_lengths, dtype=float)
    radii = np.asarray(radii, dtype=float)

    extents = (
        half_lengths[:, None] * np.abs(axes)
        + radii[:, None] * np.sqrt(
            np.maximum(0.0, 1.0 - axes**2)
        )
    )

    return centres - extents, centres + extents


def _aabb_candidate_mask(solid_low, solid_high, box_low, box_high):
    """Conservative rejection before exact GJK testing."""
    gap = np.maximum(
        np.maximum(
            box_low[None, :] - solid_high,
            solid_low - box_high[None, :],
        ),
        0.0,
    )

    return np.all(gap <= GEOMETRY_TOLERANCE, axis=1)


def _cylinder_box_overlap_diagnostic(
    centre,
    axis,
    half_length,
    radius,
    low,
    high,
):
    """Calculate the smallest single-axis AABB trimming needed."""
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)

    centre = np.asarray(centre, dtype=float)
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)

    candidates = []

    for dimension, name in enumerate(("x", "y", "z")):
        radial_extent = radius * math.sqrt(
            max(0.0, 1.0 - axis[dimension] ** 2)
        )

        cylinder_extent = (
            half_length * abs(axis[dimension])
            + radial_extent
        )

        cylinder_min = centre[dimension] - cylinder_extent
        cylinder_max = centre[dimension] + cylinder_extent

        overlap = min(
            cylinder_max, high[dimension]
        ) - max(
            cylinder_min, low[dimension]
        )

        if overlap > 0.0:
            candidates.append((
                overlap,
                name,
                cylinder_min,
                cylinder_max,
                low[dimension],
                high[dimension],
            ))

    if not candidates:
        return "no single-axis projection overlap"

    overlap, name, cmin, cmax, bmin, bmax = min(
        candidates,
        key=lambda item: item[0],
    )

    if cmin >= bmin:
        face = "lower"
        action = f"move the {name} lower envelope face upward/inward"
    else:
        face = "upper"
        action = f"move the {name} upper envelope face downward/inward"

    return (
        f"smallest single-axis projection trim={overlap:.3f} mm "
        f"on {name} ({face} face); {action} by at least "
        f"{overlap:.3f} mm, plus manufacturing clearance"
    )


def _tunnel_boxes():
    return [
        (
            np.array([-230.0, -150.0, BODY_UNDERSIDE]),
            np.array([230.0, 150.0, BODY_TOP]),
        ),
        (
            np.array([-300.0, -125.0, BODY_UNDERSIDE]),
            np.array([-230.0, 125.0, BODY_TOP]),
        ),
        (
            np.array([230.0, -125.0, BODY_UNDERSIDE]),
            np.array([300.0, 125.0, BODY_TOP]),
        ),
    ]


def _pod_boxes():
    return [
        (
            np.array([POD_X_MIN, POD_Y_MIN, POD_Z_MIN]),
            np.array([POD_X_MAX, POD_Y_MAX, POD_Z_MAX]),
        ),
        (
            np.array([POD_X_MIN, -POD_Y_MAX, POD_Z_MIN]),
            np.array([POD_X_MAX, -POD_Y_MIN, POD_Z_MAX]),
        ),
    ]


def _corner_name(rear, right):
    return (
        ("rear" if rear else "front")
        + "_"
        + ("right" if right else "left")
    )


def _mirror(point, right):
    result = np.array(point, dtype=float)

    if right:
        result[1] *= -1.0

    return result


def _report(conflicts, name, clearance, required, context):
    if clearance < required - EPS:
        conflicts.append(Conflict(
            name,
            float(clearance),
            float(required),
            context,
        ))


def _arm_tyre_clearance(q, steer, rear, right, shift=0.0):
    centre = _wheel_centre(q, rear, right)

    tyre = _tyre_cylinder(centre, steer, right)
    arm = _arm_solid(q, rear, right, shift)

    return _cylinder_arm_distance(*tyre, arm)


def _minimum_arm_clearance(steer, shift=0.0):
    """Return minimum clearance over suspension travel and four corners."""
    best = (math.inf, None)

    for q in np.linspace(-Q_LIMIT, Q_LIMIT, Q_SAMPLES):
        for rear in (False, True):
            for right in (False, True):
                clearance = _arm_tyre_clearance(
                    q, steer, rear, right, shift
                )

                if clearance < best[0]:
                    best = (
                        clearance,
                        (q, rear, right),
                    )

    return best


def _required_arm_shift(steer, required=TYRE_CLEARANCE):
    """Find minimum centreward longitudinal arm translation.

    This is a diagnostic design change, not an applied geometry change.
    """
    maximum_shift = 100.0

    def clearance(amount):
        return _minimum_arm_clearance(
            steer,
            -amount,
        )[0]

    if clearance(0.0) >= required:
        return 0.0

    if clearance(maximum_shift) < required:
        raise ValueError(
            "required arm shift exceeds diagnostic search range"
        )

    low, high = 0.0, maximum_shift

    for _ in range(45):
        middle = (low + high) / 2.0

        if clearance(middle) >= required:
            high = middle
        else:
            low = middle

    return high


def _maximum_safe_steering():
    """Find largest symmetric steering magnitude meeting 20 mm at every q."""
    low, high = 0.0, STEER_LIMIT

    for _ in range(35):
        middle = (low + high) / 2.0
        clearance, _ = _minimum_arm_clearance(middle)

        if clearance >= TYRE_CLEARANCE:
            low = middle
        else:
            high = middle

    return low


def _audit_steering_clearance():
    """Print the requested finite-solid clearance table and limits."""
    q_degrees = (-36.9, 0.0, 7.0, 36.9)
    steer_degrees = (0.0, 15.0, 30.0, 45.0)

    print()
    print("LOWER ARM / TYRE STEERING CLEARANCE")
    print("Actual oriented 350 x 100 x 40 mm arm solid")
    print("Actual finite tyre: radius 205 mm, width 110 mm")
    print("Values are shortest solid-to-solid distances in mm.")
    print()
    print(
        f"{'q (deg)':>10}"
        + "".join(f"{angle:>12.0f}" for angle in steer_degrees)
    )
    print("-" * 58)

    for q_degree in q_degrees:
        q = math.radians(q_degree)
        row = f"{q_degree:10.1f}"

        for steer_degree in steer_degrees:
            clearance = _arm_tyre_clearance(
                q,
                math.radians(steer_degree),
                False,
                False,
            )

            row += f"{clearance:12.3f}"

        print(row)

    safe_angle = _maximum_safe_steering()
    shift = _required_arm_shift(STEER_LIMIT)

    print()
    print(
        "Largest symmetric steering angle retaining "
        f"{TYRE_CLEARANCE:.1f} mm at every suspension position: "
        f"{math.degrees(safe_angle):.3f} deg"
    )
    print(
        "Centreward longitudinal arm translation required "
        f"for +/-{math.degrees(STEER_LIMIT):.1f} deg steering: "
        f"{shift:.3f} mm"
    )
    print(
        "Shift direction: front arm toward -x; "
        "rear arm toward +x."
    )
    print(
        "The shift is diagnostic only; the frozen pivot interfaces "
        "and arm geometry are not silently changed."
    )


def _audit_travel(conflicts):
    maximum = ARM_LENGTH * math.sin(Q_LIMIT)

    _report(
        conflicts,
        "mechanical travel",
        2.0 * maximum,
        2.0 * WHEEL_TRAVEL_LIMIT,
        f"available={2.0 * maximum:.3f} mm",
    )

    for h in np.linspace(ACTIVE_MIN, ACTIVE_MAX, STATIC_SAMPLES):
        q = q_from_height(h)

        for rear in (False, True):
            minimum, maximum_slider = _slider_limits(rear)

            try:
                position = slider_for_height(h, rear)
            except ValueError as exc:
                _report(
                    conflicts,
                    "static spring equilibrium",
                    -math.inf,
                    0.0,
                    f"rear={rear} h={h:.3f}: {exc}",
                )
                continue

            _report(
                conflicts,
                "loaded slider outside rail",
                min(
                    position - minimum,
                    maximum_slider - position,
                ),
                0.0,
                f"rear={rear} h={h:.3f} "
                f"slider={position:.3f} "
                f"rail=[{minimum:.3f},{maximum_slider:.3f}]",
            )

            static_length = coilover_length(q, position, rear)

            _report(
                conflicts,
                "static coilover stroke",
                min(
                    static_length - COILOVER_MIN_LENGTH,
                    COILOVER_MAX_LENGTH - static_length,
                ),
                0.0,
                f"rear={rear} h={h:.3f} "
                f"slider={position:.3f} "
                f"length={static_length:.3f}",
            )

            for displacement, label in (
                (PASSIVE_BUMP, "bump"),
                (-PASSIVE_DROOP, "droop"),
            ):
                target = h + displacement

                if abs(target) > maximum + EPS:
                    _report(
                        conflicts,
                        "passive travel beyond mechanical stop",
                        maximum - abs(target),
                        0.0,
                        f"rear={rear} static={h:.3f} "
                        f"mode={label} target={target:.3f}",
                    )
                    continue

                length = coilover_length(
                    q_from_height(target),
                    position,
                    rear,
                )

                _report(
                    conflicts,
                    "fixed-slider passive coilover stroke",
                    min(
                        length - COILOVER_MIN_LENGTH,
                        COILOVER_MAX_LENGTH - length,
                    ),
                    0.0,
                    f"rear={rear} static={h:.3f} "
                    f"mode={label} slider={position:.3f} "
                    f"length={length:.3f}",
                )

    for rear in (False, True):
        minimum, maximum_slider = _slider_limits(rear)

        _report(
            conflicts,
            "actuator rail travel",
            ACTUATOR_STROKE_USED - (
                maximum_slider - minimum
            ),
            0.0,
            f"rear={rear} rail_travel="
            f"{maximum_slider - minimum:.3f} mm "
            f"working_stroke={ACTUATOR_STROKE_USED:.3f} mm",
        )


def _audit_arm_tyre(conflicts):
    """Audit the actual oriented arm and finite tyre solids."""
    best = (math.inf, None)

    for q in np.linspace(-Q_LIMIT, Q_LIMIT, Q_SAMPLES):
        for steer in np.linspace(
            -STEER_LIMIT, STEER_LIMIT, STEER_SAMPLES
        ):
            for rear in (False, True):
                for right in (False, True):
                    clearance = _arm_tyre_clearance(
                        q, steer, rear, right
                    )

                    if clearance < best[0]:
                        best = (
                            clearance,
                            (q, steer, rear, right),
                        )

    clearance, state = best
    q, steer, rear, right = state

    required_shift = _required_arm_shift(STEER_LIMIT)

    _report(
        conflicts,
        "lower arm swept solid to steered tyre",
        clearance,
        TYRE_CLEARANCE,
        f"corner={_corner_name(rear, right)} "
        f"q={math.degrees(q):.3f} "
        f"steer={math.degrees(steer):.3f}; "
        f"required additional separation="
        f"{max(0.0, TYRE_CLEARANCE - clearance):.3f} mm; "
        f"centreward arm translation required at 45 deg="
        f"{required_shift:.3f} mm",
    )


def _solid_envelope_diagnostic(
    centre,
    axis,
    half_length,
    radius,
    low,
    high,
):
    return _cylinder_box_overlap_diagnostic(
        centre,
        axis,
        half_length,
        radius,
        low,
        high,
    )


def _audit_wheel_body(conflicts):
    """Audit finite tyre and motor cylinders against body AABBs."""
    boxes = [
        ("tunnel", low, high)
        for low, high in _tunnel_boxes()
    ] + [
        ("pod", low, high)
        for low, high in _pod_boxes()
    ] + [
        ("electronics", ELECTRONICS_MIN, ELECTRONICS_MAX)
    ]

    q_values = np.linspace(-Q_LIMIT, Q_LIMIT, Q_SAMPLES)
    steer_values = np.linspace(
        -STEER_LIMIT, STEER_LIMIT, STEER_SAMPLES
    )

    for rear in (False, True):
        for right in (False, True):
            corner = _corner_name(rear, right)

            for q in q_values:
                centre = _wheel_centre(q, rear, right)

                for steer in steer_values:
                    for solid_name, solid in (
                        ("tyre", _tyre_cylinder(
                            centre, steer, right
                        )),
                        ("motor", _motor_cylinder(
                            centre, steer, right
                        )),
                    ):
                        c, axis, half_length, radius = solid

                        for box_name, low, high in boxes:
                            low = np.asarray(low, dtype=float)
                            high = np.asarray(high, dtype=float)

                            distance = _cylinder_box_distance(
                                c,
                                axis,
                                half_length,
                                radius,
                                low,
                                high,
                            )

                            if distance > GEOMETRY_TOLERANCE:
                                continue

                            diagnostic = _solid_envelope_diagnostic(
                                c,
                                axis,
                                half_length,
                                radius,
                                low,
                                high,
                            )

                            _report(
                                conflicts,
                                f"{solid_name} against {box_name}",
                                -GEOMETRY_TOLERANCE,
                                0.0,
                                f"corner={corner} "
                                f"q={math.degrees(q):.3f} "
                                f"steer={math.degrees(steer):.3f}; "
                                f"diameter={2.0 * radius:.1f} mm; "
                                f"axial length={2.0 * half_length:.1f} mm; "
                                f"{diagnostic}",
                            )

    print(
        "SOLID GEOMETRY: tyre is a finite 205 mm radius x 110 mm "
        "cylinder; motor is a finite 45 mm radius cylinder extending "
        "from the tyre inner face to the specified 215 mm inboard reach."
    )


def _arm_segment(q, rear, right, upper=False):
    pivot = np.array([
        _pivot_x(rear),
        PIVOT_Y,
        UPPER_ARM_Z if upper else 0.0,
    ])

    outer = np.array([
        _pivot_x(rear)
        + _direction(rear) * ARM_LENGTH * math.cos(q),
        PIVOT_Y,
        (UPPER_ARM_Z if upper else 0.0) + _height(q),
    ])

    return _mirror(pivot, right), _mirror(outer, right)


def _lane_segments(q, slider_x, rear, right):
    pivot = _mirror(
        [_pivot_x(rear), SPRING_Y, 0.0],
        right,
    )

    lever = _mirror(lever_end(q, rear), right)
    slider = _mirror(_slider_eye(slider_x, rear), right)

    actuator_slider = slider.copy()
    actuator_slider[1] = -ACTUATOR_Y if right else ACTUATOR_Y

    fixed_x = _slider_limits(rear)[0] - ACTUATOR_RETRACTED

    actuator_fixed = _mirror(
        [fixed_x, ACTUATOR_Y, actuator_slider[2]],
        right,
    )

    shaft_start = _mirror(
        [_pivot_x(rear), SHAFT_INBOARD_Y, 0.0],
        right,
    )

    shaft_end = _mirror(
        [_pivot_x(rear), PIVOT_Y, 0.0],
        right,
    )

    return {
        "lever": (pivot, lever, SHAFT_RADIUS),
        "coilover": (lever, slider, COILOVER_RADIUS),
        "actuator": (
            actuator_fixed,
            actuator_slider,
            ACTUATOR_RADIUS,
        ),
        "shaft": (shaft_start, shaft_end, SHAFT_RADIUS),
    }


def _audit_lanes(conflicts):
    worst = {}

    for rear in (False, True):
        minimum, maximum = _slider_limits(rear)

        for right in (False, True):
            corner = _corner_name(rear, right)

            for q in np.linspace(-Q_LIMIT, Q_LIMIT, Q_SAMPLES):
                for slider in np.linspace(
                    minimum,
                    maximum,
                    SLIDER_SAMPLES,
                ):
                    segments = _lane_segments(
                        q, slider, rear, right
                    )

                    for name_a, name_b in (
                        ("coilover", "actuator"),
                        ("coilover", "shaft"),
                        ("actuator", "shaft"),
                    ):
                        a0, a1, ra = segments[name_a]
                        b0, b1, rb = segments[name_b]

                        clearance = (
                            _segment_distance(a0, a1, b0, b1)
                            - ra - rb
                        )

                        key = (corner, name_a, name_b)

                        if (
                            key not in worst
                            or clearance < worst[key][0]
                        ):
                            worst[key] = (clearance, q, slider)

    for (corner, name_a, name_b), (
        clearance, q, slider
    ) in worst.items():
        _report(
            conflicts,
            f"{name_a} against {name_b}",
            clearance,
            0.0,
            f"corner={corner} q={math.degrees(q):.3f} "
            f"slider={slider:.3f}",
        )

    for right in (False, True):
        for name in ("lever", "coilover", "actuator", "shaft"):
            best = (math.inf, 0.0, 0.0, 0.0, 0.0)

            for q_front in np.linspace(-Q_LIMIT, Q_LIMIT, 25):
                for q_rear in np.linspace(-Q_LIMIT, Q_LIMIT, 25):
                    for front_slider in (
                        FRONT_SLIDER_MIN,
                        FRONT_SLIDER_MAX,
                    ):
                        for rear_slider in (
                            REAR_SLIDER_MIN,
                            REAR_SLIDER_MAX,
                        ):
                            front = _lane_segments(
                                q_front,
                                front_slider,
                                False,
                                right,
                            )[name]

                            rear = _lane_segments(
                                q_rear,
                                rear_slider,
                                True,
                                right,
                            )[name]

                            clearance = (
                                _segment_distance(
                                    front[0],
                                    front[1],
                                    rear[0],
                                    rear[1],
                                )
                                - front[2]
                                - rear[2]
                            )

                            if clearance < best[0]:
                                best = (
                                    clearance,
                                    q_front,
                                    q_rear,
                                    front_slider,
                                    rear_slider,
                                )

            clearance, qf, qr, sf, sr = best

            _report(
                conflicts,
                f"front/rear {name} lane",
                clearance,
                0.0,
                f"right={right} "
                f"front_q={math.degrees(qf):.3f} "
                f"rear_q={math.degrees(qr):.3f} "
                f"front_slider={sf:.3f} "
                f"rear_slider={sr:.3f}",
            )

    for name, y, radius in (
        ("coilover", SPRING_Y, COILOVER_RADIUS),
        ("actuator", ACTUATOR_Y, ACTUATOR_RADIUS),
        ("shaft", SHAFT_INBOARD_Y, SHAFT_RADIUS),
    ):
        _report(
            conflicts,
            f"left/right {name} lanes",
            2.0 * (y - radius),
            0.0,
            f"y=+/-{y:.3f} radius={radius:.3f}",
        )


def _audit_actuator_geometry(conflicts):
    for rear in (False, True):
        minimum, maximum = _slider_limits(rear)
        fixed_x = minimum - ACTUATOR_RETRACTED

        for slider in np.linspace(
            minimum,
            maximum,
            SLIDER_SAMPLES,
        ):
            pin_distance = slider - fixed_x

            _report(
                conflicts,
                "actuator retracted pin distance",
                pin_distance - ACTUATOR_RETRACTED,
                0.0,
                f"rear={rear} slider={slider:.3f} "
                f"pin_distance={pin_distance:.3f}",
            )

            _report(
                conflicts,
                "actuator ordered stroke",
                ACTUATOR_RETRACTED
                + ACTUATOR_STROKE_ORDERED
                - pin_distance,
                0.0,
                f"rear={rear} slider={slider:.3f} "
                f"pin_distance={pin_distance:.3f}",
            )


def _audit_force(conflicts):
    for rear in (False, True):
        for h in np.linspace(ACTIVE_MIN, ACTIVE_MAX, STATIC_SAMPLES):
            q = q_from_height(h)

            try:
                slider = slider_for_height(h, rear)
                force = actuator_force(
                    q,
                    slider,
                    SPRUNG_CORNER_LOAD,
                    rear,
                )
            except ValueError as exc:
                _report(
                    conflicts,
                    "actuator force equilibrium",
                    -math.inf,
                    0.0,
                    f"rear={rear} h={h:.3f}: {exc}",
                )
                continue

            if not math.isfinite(force):
                _report(
                    conflicts,
                    "actuator force singularity",
                    -math.inf,
                    0.0,
                    f"rear={rear} h={h:.3f} "
                    f"slider={slider:.3f} force={force}",
                )
                continue

            _report(
                conflicts,
                "actuator working pull rating",
                ACTUATOR_PULL_RATING - abs(force),
                0.0,
                f"rear={rear} h={h:.3f} "
                f"slider={slider:.3f} "
                f"force={force:.3f} N "
                f"required working pull={ACTUATOR_PULL_RATING:.0f} N",
            )

            _report(
                conflicts,
                "actuator static holding rating",
                ACTUATOR_STATIC_HOLDING_RATING - abs(force),
                0.0,
                f"rear={rear} h={h:.3f} "
                f"slider={slider:.3f} "
                f"static force={force:.3f} N "
                f"required holding capacity="
                f"{ACTUATOR_STATIC_HOLDING_RATING:.0f} N",
            )


def main():
    conflicts = []

    print("KINEMATICS AND CLEARANCE AUDIT")
    print("=" * 72)
    print(f"Mechanical stops: +/-{math.degrees(Q_LIMIT):.3f} deg")
    print(f"Steering stops:   +/-{math.degrees(STEER_LIMIT):.3f} deg")
    print(
        f"Wheel height range: "
        f"+/-{ARM_LENGTH * math.sin(Q_LIMIT):.3f} mm"
    )
    print(f"Nominal motion ratio: {LEVER_RADIUS / ARM_LENGTH:.6f}")
    print(f"Spring rate: {SPRING_RATE:.3f} N/mm")
    print(f"Sprung corner load: {SPRUNG_CORNER_LOAD:.3f} N")
    print(
        f"Coilover limits: "
        f"{COILOVER_MIN_LENGTH:.1f}.."
        f"{COILOVER_MAX_LENGTH:.1f} mm"
    )
    print(
        f"Actuator ratings: working pull "
        f"{ACTUATOR_PULL_RATING:.0f} N, static holding "
        f"{ACTUATOR_STATIC_HOLDING_RATING:.0f} N"
    )
    print(
        f"Tyre: radius {WHEEL_RADIUS:.1f} mm, "
        f"width {TYRE_WIDTH:.1f} mm"
    )
    print(
        f"Motor: diameter {MOTOR_DIAMETER:.1f} mm, "
        f"inboard reach {MOTOR_INBOARD_REACH:.1f} mm"
    )

    print()
    print(
        "Corrected slider endpoints: "
        f"front={FRONT_SLIDER_MIN:.1f}..{FRONT_SLIDER_MAX:.1f} mm; "
        f"rear={REAR_SLIDER_MIN:.1f}..{REAR_SLIDER_MAX:.1f} mm"
    )
    print(
        "The +126 mm endpoint is 279 mm front / 219 mm rear, "
        "as specified by SPEC.md."
    )

    for rear in (False, True):
        minimum, maximum = _slider_limits(rear)

        print(
            f"{'REAR' if rear else 'FRONT'}: "
            f"slider {minimum:.1f}..{maximum:.1f} mm"
        )

        for h in (ACTIVE_MIN, 0.0, ACTIVE_MAX):
            q = q_from_height(h)

            try:
                slider = slider_for_height(h, rear)
                length = coilover_length(q, slider, rear)
                spring_force = _spring_force(q, slider, rear)
                ratio = _compression_ratio(q, slider, rear)
                actuator = actuator_force(
                    q,
                    slider,
                    SPRUNG_CORNER_LOAD,
                    rear,
                )

                print(
                    f"  h={h:+8.2f} mm "
                    f"q={math.degrees(q):+8.3f} deg "
                    f"slider={slider:9.3f} mm "
                    f"coil={length:8.3f} mm "
                    f"spring={spring_force:8.3f} N "
                    f"ratio={ratio:.5f} "
                    f"actuator={actuator:+9.3f} N"
                )

            except ValueError as exc:
                print(
                    f"  h={h:+8.2f} mm "
                    f"EQUILIBRIUM FAILURE: {exc}"
                )

    _audit_steering_clearance()

    print()
    print("Running mechanical travel and loaded spring checks...")
    _audit_travel(conflicts)

    print("Running lower-arm / steered-tyre checks...")
    _audit_arm_tyre(conflicts)

    print("Running tyre and motor / body-envelope checks...")
    _audit_wheel_body(conflicts)

    print("Running spring / actuator / shaft lane checks...")
    _audit_lanes(conflicts)

    print("Running actuator stroke checks...")
    _audit_actuator_geometry(conflicts)

    print("Running actuator load checks...")
    _audit_force(conflicts)

    print()
    print("=" * 72)
    print(f"CONFLICTS: {len(conflicts)}")
    print("=" * 72)

    for index, conflict in enumerate(conflicts, 1):
        print(
            f"{index:04d} | {conflict.name}\n"
            f"     clearance={conflict.clearance:+.3f} mm "
            f"required={conflict.required:.3f} mm\n"
            f"     {conflict.context}"
        )

    if conflicts:
        details = "; ".join(
            f"{conflict.name}: {conflict.context}"
            for conflict in conflicts
        )

        raise AssertionError(
            f"{len(conflicts)} frozen-interface conflicts detected. "
            f"{details}"
        )

    print("PASS: no conflicts detected in the audited geometry.")


if __name__ == "__main__":
    main()
