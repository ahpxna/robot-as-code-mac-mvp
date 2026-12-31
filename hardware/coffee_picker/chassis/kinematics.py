"""Four-corner wheel-leg kinematics and geometric clearance audit.

Units: mm, N, radians. Coordinates follow SPEC.md.

Positive q raises the wheel relative to BODY. Rear geometry is mirrored
longitudinally except for the explicitly specified spring lanes.

The audit reports geometric conflicts rather than modifying frozen interfaces.
"""

import math
from dataclasses import dataclass

import numpy as np


# Geometry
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

TRACK = 680.0
WHEELBASE = 880.0

Q_LIMIT = math.radians(36.9)
STEER_LIMIT = math.radians(45.0)

# Travel
ACTIVE_MIN = -174.0
ACTIVE_MAX = 126.0
PASSIVE_BUMP = 84.0
PASSIVE_DROOP = 36.0
WHEEL_TRAVEL_LIMIT = 210.0

# Spring and actuator
LEVER_RADIUS = 120.0
SPRING_Y = 40.0
ACTUATOR_Y = 105.0

COILOVER_FREE_LENGTH = 220.0
COILOVER_MIN_LENGTH = 175.0
COILOVER_MAX_LENGTH = 220.0
COILOVER_RADIUS = 31.0

FRONT_SLIDER_MIN = 175.0
FRONT_SLIDER_MAX = 278.0
REAR_SLIDER_MIN = 115.0
REAR_SLIDER_MAX = 218.0

ACTUATOR_RADIUS = 32.0
ACTUATOR_RETRACTED = 300.0
ACTUATOR_STROKE_USED = 110.0
ACTUATOR_STROKE_ORDERED = 150.0

SHAFT_RADIUS = 20.0
SHAFT_INBOARD_Y = 20.0

# Body envelopes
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
POD_Z_MAX = -25.0

ELECTRONICS_MIN = np.array([-290.0, -120.0, -185.0])
ELECTRONICS_MAX = np.array([-135.0, 120.0, -40.0])

ARM_Y_MIN = 290.0
ARM_Y_MAX = 390.0

# Audit sampling
Q_SAMPLES = 121
STEER_SAMPLES = 19
SLIDER_SAMPLES = 41
STATIC_SAMPLES = 61
EPS = 1e-8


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


def _q_from_height_unchecked(h):
    return math.asin(float(h) / ARM_LENGTH)


def _validate_q(q):
    q = float(q)
    if not math.isfinite(q) or abs(q) > Q_LIMIT + EPS:
        raise ValueError(f"q outside mechanical stops: {math.degrees(q):.6f} deg")
    return q


def _slider_limits(rear):
    if rear:
        return REAR_SLIDER_MIN, REAR_SLIDER_MAX
    return FRONT_SLIDER_MIN, FRONT_SLIDER_MAX


def _wheel_position(q, rear):
    q = _validate_q(q)
    direction = _direction(rear)
    return np.array([
        _pivot_x(rear)
        + direction * (ARM_LENGTH * math.cos(q) + STEER_OFFSET_X),
        PIVOT_Y,
        _height(q) + WHEEL_OFFSET_Z,
    ])


def wheel_position(q):
    """Front-left wheel centre in BODY coordinates."""
    return _wheel_position(q, rear=False)


def q_from_height(h):
    """Arm angle for wheel vertical displacement relative to q=0."""
    h = float(h)
    if not math.isfinite(h):
        raise ValueError("height must be finite")
    if abs(h) > ARM_LENGTH * math.sin(Q_LIMIT) + EPS:
        raise ValueError(f"height outside mechanical travel: {h:.6f} mm")
    return _q_from_height_unchecked(h)


def lever_end(q, rear):
    """Lever eye position in BODY coordinates."""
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
    """Eye-to-eye coilover length at arm angle and slider position."""
    return float(np.linalg.norm(
        _slider_eye(slider_x, rear) - lever_end(q, rear)
    ))


def _slider_for_length(q, length, rear):
    lever = lever_end(q, rear)
    dz = _slider_eye(0.0, rear)[2] - lever[2]
    radicand = length * length - dz * dz
    if radicand < -EPS:
        raise ValueError("target coilover length geometrically unreachable")
    return float(lever[0] + math.sqrt(max(0.0, radicand)))


def slider_for_height(h, rear):
    """Slider position for nominal 220 mm coilover at wheel height h.

    The specified fixed slider ranges may not contain the result.
    The geometric result is returned without silently clamping it.
    """
    q = q_from_height(h)
    return _slider_for_length(q, COILOVER_FREE_LENGTH, rear)


def motion_ratio(q):
    """Magnitude of lever vertical travel per wheel vertical travel."""
    q = _validate_q(q)
    wheel_derivative = ARM_LENGTH * math.cos(q)
    lever_derivative = LEVER_RADIUS * math.sin(q)
    return abs(lever_derivative / wheel_derivative)


def wheel_rate(q, k_spring):
    """Approximate vertical wheel rate using the local lever ratio.

    This neglects slider constraints, coilover orientation and geometric
    stiffness from spring preload. Use for preliminary comparison only.
    """
    k_spring = float(k_spring)
    if not math.isfinite(k_spring) or k_spring < 0:
        raise ValueError("spring rate must be finite and nonnegative")
    return k_spring * motion_ratio(q) ** 2


def _coilover_derivative(q, slider_x, rear):
    q = _validate_q(q)
    lever = lever_end(q, rear)
    slider = _slider_eye(slider_x, rear)
    delta = slider - lever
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


def _coilover_slider_derivative(q, slider_x, rear):
    delta = _slider_eye(slider_x, rear) - lever_end(q, rear)
    length = float(np.linalg.norm(delta))
    if length <= EPS:
        raise ValueError("zero coilover length")
    return float(delta[0] / length)


def actuator_force(q, slider_x, wheel_load, rear=False):
    """Signed slider force from wheel load using virtual work.

    Positive wheel_load is upward at the wheel. Positive force acts
    in +x at the slider. A singular coilover derivative is reported
    explicitly rather than replaced with an arbitrary finite force.
    """
    q = _validate_q(q)
    wheel_load = float(wheel_load)
    if not math.isfinite(wheel_load):
        raise ValueError("wheel load must be finite")

    dlength_dq = _coilover_derivative(q, slider_x, rear)
    dlength_dx = _coilover_slider_derivative(q, slider_x, rear)

    if abs(dlength_dq) <= EPS:
        return math.copysign(math.inf, wheel_load) if wheel_load else 0.0

    wheel_dz_dq = ARM_LENGTH * math.cos(q)
    return wheel_load * wheel_dz_dq * dlength_dx / dlength_dq


def _segment_distance(a, b, c, d):
    """Shortest distance between two 3D line segments."""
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
    determinant = aa * cc - bb * bb

    if aa <= EPS and cc <= EPS:
        return float(np.linalg.norm(a - c))
    if aa <= EPS:
        t = np.clip(ee / cc, 0.0, 1.0)
        return float(np.linalg.norm(a - (c + t * v)))
    if cc <= EPS:
        s = np.clip(-dd / aa, 0.0, 1.0)
        return float(np.linalg.norm(a + s * u - c))

    if determinant <= EPS:
        s = 0.0
    else:
        s = np.clip((bb * ee - cc * dd) / determinant, 0.0, 1.0)

    t = (bb * s + ee) / cc

    if t < 0.0:
        t = 0.0
        s = np.clip(-dd / aa, 0.0, 1.0)
    elif t > 1.0:
        t = 1.0
        s = np.clip((bb - dd) / aa, 0.0, 1.0)

    return float(np.linalg.norm(w + s * u - t * v))


def _point_box_distance(point, low, high):
    point = np.asarray(point, dtype=float)
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    return float(np.linalg.norm(np.maximum(
        np.maximum(low - point, point - high), 0.0
    )))


def _segment_box_distance(a, b, low, high):
    """Exact segment-to-AABB distance by piecewise quadratic minimization."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    delta = b - a

    breaks = [0.0, 1.0]
    for axis in range(3):
        if abs(delta[axis]) <= EPS:
            continue
        for boundary in (low[axis], high[axis]):
            t = (boundary - a[axis]) / delta[axis]
            if 0.0 < t < 1.0:
                breaks.append(float(t))

    breaks = sorted(set(breaks))
    best = math.inf

    for t0, t1 in zip(breaks[:-1], breaks[1:]):
        midpoint = a + 0.5 * (t0 + t1) * delta
        outside = (midpoint < low) | (midpoint > high)

        if not np.any(outside):
            return 0.0

        target = np.clip(midpoint, low, high)
        intercept = a[outside] - target[outside]
        velocity = delta[outside]
        denominator = float(np.dot(velocity, velocity))

        candidates = [t0, t1]
        if denominator > EPS:
            t = -float(np.dot(intercept, velocity)) / denominator
            candidates.append(float(np.clip(t, t0, t1)))

        for t in candidates:
            best = min(
                best,
                _point_box_distance(a + t * delta, low, high),
            )

    return best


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
    return ("rear" if rear else "front") + "_" + (
        "right" if right else "left"
    )


def _mirror(point, right):
    result = np.array(point, dtype=float)
    if right:
        result[1] *= -1.0
    return result


def _wheel_centre(q, rear, right):
    return _mirror(_wheel_position(q, rear), right)


def _tyre_axis(steer):
    return np.array([
        -math.sin(steer),
        math.cos(steer),
        0.0,
    ])


def _tyre_segment(centre, steer):
    axis = _tyre_axis(steer)
    half_width = TYRE_WIDTH / 2.0
    return centre - half_width * axis, centre + half_width * axis


def _motor_segment(centre, steer, right):
    axis = _tyre_axis(steer)
    inward = -1.0 if not right else 1.0
    return (
        centre + inward * (TYRE_WIDTH / 2.0) * axis,
        centre + inward * MOTOR_INBOARD_REACH * axis,
    )


def _arm_segment(q, rear, right, upper=False):
    pivot = np.array([
        _pivot_x(rear),
        PIVOT_Y,
        UPPER_ARM_Z if upper else 0.0,
    ])
    outer = np.array([
        _pivot_x(rear) + _direction(rear) * ARM_LENGTH * math.cos(q),
        PIVOT_Y,
        (UPPER_ARM_Z if upper else 0.0) + _height(q),
    ])
    return _mirror(pivot, right), _mirror(outer, right)


def _lane_segments(q, slider_x, rear, right):
    pivot = _mirror(
        [_pivot_x(rear), SPRING_Y, 0.0], right
    )
    lever = _mirror(lever_end(q, rear), right)
    slider = _mirror(_slider_eye(slider_x, rear), right)

    actuator_slider = slider.copy()
    actuator_slider[1] = -ACTUATOR_Y if right else ACTUATOR_Y

    fixed_x = _slider_limits(rear)[0] - ACTUATOR_RETRACTED
    actuator_fixed = _mirror(
        [fixed_x, ACTUATOR_Y, actuator_slider[2]], right
    )

    shaft_start = _mirror(
        [_pivot_x(rear), SHAFT_INBOARD_Y, 0.0], right
    )
    shaft_end = _mirror(
        [_pivot_x(rear), PIVOT_Y, 0.0], right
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


def _report(conflicts, name, clearance, required, context):
    if clearance < required - EPS:
        conflicts.append(Conflict(
            name,
            float(clearance),
            float(required),
            context,
        ))


def _audit_travel(conflicts):
    q_range = np.linspace(-Q_LIMIT, Q_LIMIT, Q_SAMPLES)
    max_height = ARM_LENGTH * math.sin(Q_LIMIT)

    _report(
        conflicts,
        "mechanical travel",
        2.0 * max_height,
        2.0 * WHEEL_TRAVEL_LIMIT,
        f"available={2.0 * max_height:.3f} mm",
    )

    for h in np.linspace(ACTIVE_MIN, ACTIVE_MAX, STATIC_SAMPLES):
        for displacement, label in (
            (-PASSIVE_DROOP, "droop"),
            (PASSIVE_BUMP, "bump"),
        ):
            target = h + displacement
            if abs(target) > max_height + EPS:
                _report(
                    conflicts,
                    "passive travel beyond mechanical stop",
                    max_height - abs(target),
                    0.0,
                    f"static={h:.3f} displacement={displacement:.3f}"
                    f" ({label}) target={target:.3f}",
                )

    for rear in (False, True):
        minimum, maximum = _slider_limits(rear)

        for h in np.linspace(ACTIVE_MIN, ACTIVE_MAX, STATIC_SAMPLES):
            q = q_from_height(h)
            slider = slider_for_height(h, rear)

            if slider < minimum - EPS or slider > maximum + EPS:
                _report(
                    conflicts,
                    "nominal slider outside rail",
                    min(slider - minimum, maximum - slider),
                    0.0,
                    f"rear={rear} h={h:.3f} "
                    f"slider={slider:.3f} rail=[{minimum:.3f},"
                    f"{maximum:.3f}]",
                )

            for displacement, label in (
                (0.0, "static"),
                (PASSIVE_BUMP, "bump"),
                (-PASSIVE_DROOP, "droop"),
            ):
                target = h + displacement
                if abs(target) > max_height + EPS:
                    continue

                length = coilover_length(
                    q_from_height(target), slider, rear
                )
                clearance = min(
                    length - COILOVER_MIN_LENGTH,
                    COILOVER_MAX_LENGTH - length,
                )

                _report(
                    conflicts,
                    "coilover stroke",
                    clearance,
                    0.0,
                    f"rear={rear} h={h:.3f} mode={label} "
                    f"slider={slider:.3f} length={length:.3f}",
                )

        for q in q_range:
            for slider in np.linspace(minimum, maximum, SLIDER_SAMPLES):
                length = coilover_length(q, slider, rear)
                _report(
                    conflicts,
                    "coilover full configuration envelope",
                    min(
                        length - COILOVER_MIN_LENGTH,
                        COILOVER_MAX_LENGTH - length,
                    ),
                    0.0,
                    f"rear={rear} q={math.degrees(q):.3f} "
                    f"slider={slider:.3f} length={length:.3f}",
                )

        rail_travel = maximum - minimum
        _report(
            conflicts,
            "actuator used stroke",
            ACTUATOR_STROKE_USED - rail_travel,
            0.0,
            f"rear={rear} rail_travel={rail_travel:.3f}",
        )


def _audit_arm_tyre(conflicts):
    worst = {}

    for rear in (False, True):
        for q in np.linspace(-Q_LIMIT, Q_LIMIT, Q_SAMPLES):
            centre = _wheel_centre(q, rear, False)
            arm_a, arm_b = _arm_segment(q, rear, False)
            for steer in np.linspace(
                -STEER_LIMIT, STEER_LIMIT, STEER_SAMPLES
            ):
                tyre_a, tyre_b = _tyre_segment(centre, steer)
                distance = _segment_distance(
                    arm_a, arm_b, tyre_a, tyre_b
                )
                clearance = (
                    distance - WHEEL_RADIUS - ARM_THICKNESS / 2.0
                )
                key = rear
                if key not in worst or clearance < worst[key][0]:
                    worst[key] = (
                        clearance,
                        q,
                        steer,
                    )

    for rear, (clearance, q, steer) in worst.items():
        _report(
            conflicts,
            "lower arm underside to steered tyre",
            clearance,
            TYRE_CLEARANCE,
            f"rear={rear} q={math.degrees(q):.3f} "
            f"steer={math.degrees(steer):.3f}",
        )


def _audit_wheel_body(conflicts):
    boxes = [
        ("tunnel", low, high)
        for low, high in _tunnel_boxes()
    ] + [
        ("pod", low, high)
        for low, high in _pod_boxes()
    ] + [
        ("electronics", ELECTRONICS_MIN, ELECTRONICS_MAX)
    ]

    worst = {}

    for rear in (False, True):
        for right in (False, True):
            name = _corner_name(rear, right)

            for q in np.linspace(-Q_LIMIT, Q_LIMIT, Q_SAMPLES):
                centre = _wheel_centre(q, rear, right)

                for steer in np.linspace(
                    -STEER_LIMIT, STEER_LIMIT, STEER_SAMPLES
                ):
                    tyre_a, tyre_b = _tyre_segment(centre, steer)
                    motor_a, motor_b = _motor_segment(
                        centre, steer, right
                    )

                    for component, a, b, radius in (
                        ("tyre", tyre_a, tyre_b, WHEEL_RADIUS),
                        ("motor", motor_a, motor_b, WHEEL_RADIUS),
                    ):
                        for box_name, low, high in boxes:
                            clearance = (
                                _segment_box_distance(a, b, low, high)
                                - radius
                            )
                            key = (name, component, box_name)

                            if (
                                key not in worst
                                or clearance < worst[key][0]
                            ):
                                worst[key] = (
                                    clearance,
                                    q,
                                    steer,
                                )

    for (corner, component, box_name), (
        clearance, q, steer
    ) in worst.items():
        _report(
            conflicts,
            f"{component} against {box_name}",
            clearance,
            0.0,
            f"corner={corner} q={math.degrees(q):.3f} "
            f"steer={math.degrees(steer):.3f}",
        )


def _audit_lanes(conflicts):
    """Check lane envelopes, shaft intersections and paired legs."""
    worst = {}

    q_values = np.linspace(-Q_LIMIT, Q_LIMIT, Q_SAMPLES)

    for rear in (False, True):
        minimum, maximum = _slider_limits(rear)

        for right in (False, True):
            corner = _corner_name(rear, right)

            for q in q_values:
                for slider in np.linspace(
                    minimum, maximum, SLIDER_SAMPLES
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
                            worst[key] = (
                                clearance, q, slider
                            )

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

    # The front/rear lanes occupy different specified z levels.
    # Their closest approach is evaluated over the full independent
    # endpoint ranges, not just synchronized leg positions.
    for right in (False, True):
        for name in ("lever", "coilover", "actuator", "shaft"):
            best = (math.inf, 0.0, 0.0, 0.0, 0.0)

            for q_front in np.linspace(
                -Q_LIMIT, Q_LIMIT, 25
            ):
                for q_rear in np.linspace(
                    -Q_LIMIT, Q_LIMIT, 25
                ):
                    for front_slider in (
                        FRONT_SLIDER_MIN,
                        FRONT_SLIDER_MAX,
                    ):
                        for rear_slider in (
                            REAR_SLIDER_MIN,
                            REAR_SLIDER_MAX,
                        ):
                            front = _lane_segments(
                                q_front, front_slider, False, right
                            )[name]
                            rear = _lane_segments(
                                q_rear, rear_slider, True, right
                            )[name]

                            clearance = (
                                _segment_distance(
                                    front[0], front[1],
                                    rear[0], rear[1],
                                )
                                - front[2] - rear[2]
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
                f"right={right} front_q={math.degrees(qf):.3f} "
                f"rear_q={math.degrees(qr):.3f} "
                f"front_slider={sf:.3f} rear_slider={sr:.3f}",
            )

    # Mirrored left/right lanes have a minimum centreline separation
    # determined by their y positions and occupied radii.
    for name, y, radius in (
        ("coilover", SPRING_Y, COILOVER_RADIUS),
        ("actuator", ACTUATOR_Y, ACTUATOR_RADIUS),
        ("shaft", SHAFT_INBOARD_Y, SHAFT_RADIUS),
    ):
        clearance = 2.0 * y - 2.0 * radius
        _report(
            conflicts,
            f"left/right {name} lanes",
            clearance,
            0.0,
            f"y=+/-{y:.3f} radius={radius:.3f}",
        )


def _audit_actuator_geometry(conflicts):
    for rear in (False, True):
        minimum, maximum = _slider_limits(rear)
        fixed_x = minimum - ACTUATOR_RETRACTED

        for slider in np.linspace(minimum, maximum, SLIDER_SAMPLES):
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
                ACTUATOR_RETRACTED + ACTUATOR_STROKE_ORDERED
                - pin_distance,
                0.0,
                f"rear={rear} slider={slider:.3f} "
                f"pin_distance={pin_distance:.3f}",
            )


def _audit_force(conflicts):
    for rear in (False, True):
        minimum, maximum = _slider_limits(rear)

        for h in np.linspace(ACTIVE_MIN, ACTIVE_MAX, STATIC_SAMPLES):
            q = q_from_height(h)
            slider = float(np.clip(
                slider_for_height(h, rear), minimum, maximum
            ))
            force = actuator_force(q, slider, 600.0, rear)

            if not math.isfinite(force):
                _report(
                    conflicts,
                    "actuator force singularity",
                    -math.inf,
                    0.0,
                    f"rear={rear} h={h:.3f} "
                    f"slider={slider:.3f} force={force}",
                )
            elif abs(force) > 4000.0:
                _report(
                    conflicts,
                    "actuator 4 kN pull rating",
                    4000.0 - abs(force),
                    0.0,
                    f"rear={rear} h={h:.3f} "
                    f"slider={slider:.3f} "
                    f"force={force:.3f} N at 600 N wheel load",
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
    print(
        f"Nominal lever ratio: "
        f"{LEVER_RADIUS / ARM_LENGTH:.6f}"
    )
    print(
        f"Coilover limits: "
        f"{COILOVER_MIN_LENGTH:.1f}.."
        f"{COILOVER_MAX_LENGTH:.1f} mm"
    )
    print()

    for rear in (False, True):
        minimum, maximum = _slider_limits(rear)
        print(
            f"{'REAR' if rear else 'FRONT'}: "
            f"slider {minimum:.1f}..{maximum:.1f} mm"
        )

        for h in (ACTIVE_MIN, 0.0, ACTIVE_MAX):
            q = q_from_height(h)
            slider = slider_for_height(h, rear)
            length = coilover_length(q, slider, rear)
            force = actuator_force(q, slider, 600.0, rear)
            print(
                f"  h={h:+8.2f} mm "
                f"q={math.degrees(q):+8.3f} deg "
                f"slider={slider:9.3f} mm "
                f"coil={length:8.3f} mm "
                f"force={force:+11.3f} N"
            )

    print()
    print("Running mechanical travel and coilover checks...")
    _audit_travel(conflicts)

    print("Running lower-arm / steered-tyre checks...")
    _audit_arm_tyre(conflicts)

    print("Running tyre / motor / body-envelope checks...")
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
        raise AssertionError(
            f"{len(conflicts)} frozen-interface conflicts detected"
        )

    print("PASS: no conflicts detected in the audited geometry.")


if __name__ == "__main__":
    main()
