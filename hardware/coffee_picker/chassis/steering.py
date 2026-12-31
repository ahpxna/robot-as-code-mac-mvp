"""Independent four-wheel steering, driving, and odometry.

Coordinates: x forward, y left; distances in mm, speeds in mm/s,
yaw rates in rad/s, steering angles in radians.
"""

import numpy as np


WHEEL_RADIUS = 205.0
HALF_WHEELBASE = 440.0
HALF_TRACK = 340.0

MAX_STEER = np.deg2rad(45.0)
MAX_STEER_RATE = np.deg2rad(60.0)
MAX_WHEEL_SPEED = 830.0
EPS = 1e-9

DEFAULT_CONTACT_POINTS = np.array(
    [
        [HALF_WHEELBASE, HALF_TRACK],
        [HALF_WHEELBASE, -HALF_TRACK],
        [-HALF_WHEELBASE, HALF_TRACK],
        [-HALF_WHEELBASE, -HALF_TRACK],
    ],
    dtype=float,
)

MODES = ("ackermann", "four_wheel", "crab", "turn_on_spot")


def _points(contact_points):
    """Validate four wheel contact positions in body coordinates."""
    points = np.asarray(contact_points, dtype=float)

    if points.shape not in ((4, 2), (4, 3)):
        raise ValueError("contact_points must have shape (4, 2) or (4, 3)")

    if not np.all(np.isfinite(points)):
        raise ValueError("contact_points must contain finite values")

    return points[:, :2].copy()


def _vector4(values, name):
    """Validate a four-element wheel measurement vector."""
    values = np.asarray(values, dtype=float)

    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain four finite values")

    return values.copy()


def _scalar(value, name):
    """Validate a finite scalar."""
    value = float(value)

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")

    return value


def _wrap(angle):
    """Wrap an angle into [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _steering_solution(vectors):
    """Choose feasible steering directions and signed wheel speeds."""
    angles = np.zeros(4, dtype=float)
    speeds = np.zeros(4, dtype=float)

    for i, (ux, uy) in enumerate(vectors):
        magnitude = float(np.hypot(ux, uy))

        if magnitude <= EPS:
            continue

        heading = float(np.arctan2(uy, ux))
        forward = _wrap(heading)
        reverse = _wrap(heading + np.pi)

        candidates = []

        if abs(forward) <= MAX_STEER + EPS:
            candidates.append((forward, magnitude))

        if abs(reverse) <= MAX_STEER + EPS:
            candidates.append((reverse, -magnitude))

        if not candidates:
            raise ValueError(
                "Requested wheel velocity cannot be represented "
                "within the steering limits"
            )

        angle, speed = min(candidates, key=lambda item: abs(item[0]))

        angles[i] = float(np.clip(angle, -MAX_STEER, MAX_STEER))
        speeds[i] = speed

    return angles, speeds


def _feasible_scale(vectors):
    """Find a common scale preserving all requested velocity directions."""
    magnitudes = np.linalg.norm(vectors, axis=1)
    maximum = float(np.max(magnitudes))

    if maximum <= EPS:
        return 1.0

    return min(1.0, MAX_WHEEL_SPEED / maximum)


def wheel_commands(vx, vy, wz, contact_points):
    """Compute independent steering angles and signed linear wheel speeds.

    A steering limit cannot be fixed by scaling velocity magnitude.
    Infeasible velocity directions raise ValueError instead of being
    silently clipped or discarded.

    Wheel order follows contact_points.
    """
    vx = _scalar(vx, "vx")
    vy = _scalar(vy, "vy")
    wz = _scalar(wz, "wz")
    points = _points(contact_points)

    vectors = np.column_stack(
        (
            vx - wz * points[:, 1],
            vy + wz * points[:, 0],
        )
    )

    angles, speeds = _steering_solution(vectors)

    scale = _feasible_scale(vectors)
    speeds *= scale

    return angles, speeds


def ackermann(vx, wz, contact_points):
    """Generate no-slip steering for forward motion and yaw."""
    return wheel_commands(vx, 0.0, wz, contact_points)


def four_wheel(vx, vy, wz, contact_points):
    """Generate independent four-wheel steering and drive commands."""
    return wheel_commands(vx, vy, wz, contact_points)


def crab(vx, vy, contact_points):
    """Translate with all wheels parallel and no body rotation."""
    return wheel_commands(vx, vy, 0.0, contact_points)


def turn_on_spot(wz, contact_points):
    """Request rotation about the body origin.

    At wheel positions (+/-440, +/-340) mm, pure rotation needs
    steering angles of approximately +/-52.31 degrees after wheel
    reversal. Therefore exact rotation in place is impossible
    with the specified +/-45-degree steering limit.

    Scaling wheel speeds cannot change this geometric requirement.
    """
    return wheel_commands(0.0, 0.0, wz, contact_points)


def steering_rate_limit(
    target_angles,
    current_angles,
    dt,
    max_rate=MAX_STEER_RATE,
):
    """Limit steering movement per time step without exceeding stops."""
    target = _vector4(target_angles, "target_angles")
    current = _vector4(current_angles, "current_angles")

    dt = _scalar(dt, "dt")
    max_rate = _scalar(max_rate, "max_rate")

    if dt < 0.0:
        raise ValueError("dt must be nonnegative")

    if max_rate <= 0.0:
        raise ValueError("max_rate must be positive")

    if np.any(np.abs(current) > MAX_STEER + EPS):
        raise ValueError("current steering angles exceed mechanical limits")

    if np.any(np.abs(target) > MAX_STEER + EPS):
        raise ValueError("target steering angles exceed mechanical limits")

    maximum_step = max_rate * dt
    delta = np.clip(target - current, -maximum_step, maximum_step)

    return np.clip(current + delta, -MAX_STEER, MAX_STEER)


def limited_wheel_commands(
    vx,
    vy,
    wz,
    contact_points,
    current_angles,
    dt,
    max_rate=MAX_STEER_RATE,
):
    """Apply steering rate limits and preserve no-slip feasibility.

    When steering is still moving, the requested velocity is uniformly
    reduced to zero rather than driving in an incorrect direction.
    """
    target, speeds = wheel_commands(vx, vy, wz, contact_points)

    current = _vector4(current_angles, "current_angles")
    angles = steering_rate_limit(target, current, dt, max_rate)

    active = np.abs(speeds) > EPS
    aligned = np.abs(angles - target) <= EPS

    if np.any(active & ~aligned):
        speeds[:] = 0.0

    return angles, speeds


def odometry(steer_angles, wheel_speeds, contact_points):
    """Estimate body vx, vy, wz from measured wheel states by least squares.

    Wheel speeds are signed linear ground speeds in mm/s.
    Positive yaw rate is counterclockwise when viewed from above.
    """
    angles = _vector4(steer_angles, "steer_angles")
    speeds = _vector4(wheel_speeds, "wheel_speeds")
    points = _points(contact_points)

    if np.any(np.abs(angles) > MAX_STEER + EPS):
        raise ValueError("measured steering angles exceed mechanical limits")

    matrix = np.empty((8, 3), dtype=float)
    observations = np.empty(8, dtype=float)

    for i, ((x, y), angle, speed) in enumerate(
        zip(points, angles, speeds)
    ):
        c = np.cos(angle)
        s = np.sin(angle)

        matrix[2 * i] = (1.0, 0.0, -y)
        matrix[2 * i + 1] = (0.0, 1.0, x)

        observations[2 * i] = speed * c
        observations[2 * i + 1] = speed * s

    solution, _, rank, _ = np.linalg.lstsq(
        matrix,
        observations,
        rcond=None,
    )

    if rank != 3:
        raise ValueError("wheel geometry cannot determine body motion")

    return tuple(float(value) for value in solution)


def wheel_angular_speeds(wheel_speeds):
    """Convert signed linear wheel speeds to axle angular speeds."""
    speeds = _vector4(wheel_speeds, "wheel_speeds")
    return speeds / WHEEL_RADIUS


def wheel_linear_speeds(wheel_angular_speeds):
    """Convert measured axle angular speeds to linear wheel speeds."""
    angular = _vector4(wheel_angular_speeds, "wheel_angular_speeds")
    return angular * WHEEL_RADIUS


def integrate_odometry(pose, body_velocity, dt):
    """Integrate planar body velocity into world-frame x, y, yaw."""
    pose = np.asarray(pose, dtype=float)
    velocity = np.asarray(body_velocity, dtype=float)

    if pose.shape != (3,) or not np.all(np.isfinite(pose)):
        raise ValueError("pose must contain finite x, y, yaw")

    if velocity.shape != (3,) or not np.all(np.isfinite(velocity)):
        raise ValueError("body_velocity must contain finite vx, vy, wz")

    dt = _scalar(dt, "dt")

    if dt < 0.0:
        raise ValueError("dt must be nonnegative")

    x, y, yaw = pose
    vx, vy, wz = velocity

    delta_yaw = wz * dt

    if abs(delta_yaw) < 1e-7:
        midpoint = yaw + 0.5 * delta_yaw

        dx = (vx * np.cos(midpoint) - vy * np.sin(midpoint)) * dt
        dy = (vx * np.sin(midpoint) + vy * np.cos(midpoint)) * dt
    else:
        next_yaw = yaw + delta_y

        dx = (
            vx * (np.sin(next_yaw) - np.sin(yaw))
            + vy * (np.cos(next_yaw) - np.cos(yaw))
        ) / wz

        dy = (
            vx * (np.cos(yaw) - np.cos(next_yaw))
            + vy * (np.sin(next_yaw) - np.sin(yaw))
        ) / wz

    return np.array(
        [x + dx, y + dy, _wrap(yaw + delta_yaw)],
        dtype=float,
    )


if __name__ == "__main__":
    points = DEFAULT_CONTACT_POINTS.copy()

    angles, speeds = wheel_commands(500.0, 0.0, 0.0, points)

    assert np.allclose(angles, 0.0)
    assert np.allclose(speeds, 500.0)
    assert np.allclose(
        odometry(angles, speeds, points),
        (500.0, 0.0, 0.0),
    )

    angles, speeds = crab(400.0, 400.0, points)

    assert np.allclose(angles, MAX_STEER)
    assert np.allclose(
        odometry(angles, speeds, points),
        (400.0, 400.0, 0.0),
    )

    angles, speeds = ackermann(400.0, 0.1, points)

    assert np.max(np.abs(angles)) <= MAX_STEER + EPS
    assert np.allclose(
        odometry(angles, speeds, points),
        (400.0, 0.0, 0.1),
        atol=1e-7,
    )

    angles, speeds = four_wheel(200.0, 50.0, 0.1, points)

    assert np.allclose(
        odometry(angles, speeds, points),
        (200.0, 50.0, 0.1),
        atol=1e-7,
    )

    angles, speeds = wheel_commands(2000.0, 0.0, 0.0, points)

    assert np.allclose(speeds, MAX_WHEEL_SPEED)
    assert np.allclose(
        odometry(angles, speeds, points),
        (MAX_WHEEL_SPEED, 0.0, 0.0),
    )

    try:
        turn_on_spot(0.1, points)
    except ValueError:
        pass
    else:
        raise AssertionError("Pure spot turn must exceed steering limits")

    required_spot_angle = np.arctan2(
        HALF_WHEELBASE,
        HALF_TRACK,
    )

    assert required_spot_angle > MAX_STEER
    assert np.isclose(np.rad2deg(required_spot_angle), 52.31, atol=0.01)

    limited = steering_rate_limit(
        np.full(4, MAX_STEER),
        np.zeros(4),
        0.1,
    )

    assert np.allclose(limited, np.deg2rad(6.0))

    angles, speeds = limited_wheel_commands(
        400.0,
        400.0,
        0.0,
        points,
        np.zeros(4),
        0.1,
    )

    assert np.allclose(angles, np.deg2rad(6.0))
    assert np.allclose(speeds, 0.0)

    angles, speeds = limited_wheel_commands(
        400.0,
        400.0,
        0.0,
        points,
        np.full(4, MAX_STEER),
        0.1,
    )

    assert np.allclose(angles, MAX_STEER)
    assert np.all(speeds > 0.0)

    angular = wheel_angular_speeds(speeds)

    assert np.allclose(wheel_linear_speeds(angular), speeds)

    pose = integrate_odometry(
        (0.0, 0.0, 0.0),
        (100.0, 0.0, 0.0),
        2.0,
    )

    assert np.allclose(pose, (200.0, 0.0, 0.0))

    pose = integrate_odometry(
        (0.0, 0.0, 0.0),
        (100.0, 0.0, 1.0),
        np.pi / 2.0,
    )

    assert np.allclose(pose, (100.0, 100.0, np.pi / 2.0))

    print("All steering and odometry assertions passed.")
