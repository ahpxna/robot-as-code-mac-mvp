"""MuJoCo terrain chassis acceptance tests."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

if __package__:
    from .chassis_model import build_xml
    from .leveling import Leveler
    from .steering import wheel_commands
    from .terrain import make, _sample_height
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from chassis_model import build_xml
    from leveling import Leveler
    from steering import wheel_commands
    from terrain import make, _sample_height


LEG_NAMES = ("FL", "FR", "RL", "RR")

DEFAULT_GROUNDS = (
    "flat",
    "side_slope_20",
    "side_slope_25",
    "climb_30",
    "cross_axle",
)

WHEEL_RADIUS_M = 0.205
WHEEL_OFFSET_Z = 0.265
ARM_LENGTH_M = 0.350

MAX_STEER_RAD = math.radians(45.0)
MAX_WHEEL_SPEED_MPS = 0.83

MIN_LEG_HEIGHT_MM = -174.0
MAX_LEG_HEIGHT_MM = 126.0
MIN_MEASURED_LEG_HEIGHT_MM = -210.0
MAX_MEASURED_LEG_HEIGHT_MM = 210.0

LEG_RATE_MMPS = 60.0

STANDING_TILT_LIMIT_DEG = 2.0
DRIVING_TILT_LIMIT_DEG = 5.0

MIN_WHEEL_LOAD_FRACTION = 0.05
MIN_FOUR_WHEEL_SHARE = 0.95
MIN_TIPPING_MARGIN_M = 0.0
MAX_SLIP_RATIO = 0.30

SETTLE_TIME_S = 3.0
MAX_SETTLE_TIME_S = 5.0
SETTLE_RATE_LIMIT_DEGPS = 1.0
SETTLE_STABLE_TIME_S = 0.5
CONTROL_DT_S = 0.02
PHYSICS_DT_S = 0.002
MAX_RUN_TIME_S = 120.0

GOAL_TOLERANCE_M = 0.35
SLOWDOWN_DISTANCE_M = 1.0
HEADING_GAIN = 1.5
MAX_YAW_RATE_RADPS = 0.35

TILT_FAILURE_DEG = 45.0
MIN_BODY_HEIGHT_M = 0.15

LOAD_FILTER_ALPHA = 0.25
CONTACT_FORCE_EPS_N = 1.0
SLIP_MEASUREMENT_MIN_MPS = 0.10
SLIP_SPEED_EPS_MPS = 0.05
MAX_WHEEL_ACCEL_MPS2 = 0.5
TRACTION_SPEED_MARGIN = 1.10
TRACTION_SPEED_OFFSET_MPS = 0.05

VIDEO_FPS = 20
VIDEO_WIDTH = 960
VIDEO_HEIGHT = 720

STEERING_SEARCH_ITERATIONS = 40


def _find_identifier(
    model: mujoco.MjModel,
    kind: int,
    names: tuple[str, ...],
) -> int:
    counts = {
        mujoco.mjtObj.mjOBJ_JOINT: model.njnt,
        mujoco.mjtObj.mjOBJ_ACTUATOR: model.nu,
        mujoco.mjtObj.mjOBJ_BODY: model.nbody,
        mujoco.mjtObj.mjOBJ_GEOM: model.ngeom,
    }

    if kind not in counts:
        raise ValueError(f"Unsupported MuJoCo object type: {kind}")

    matches = [
        index
        for index in range(counts[kind])
        if mujoco.mj_id2name(model, kind, index) in names
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one of {names}; found {len(matches)}"
        )

    return matches[0]


def _joint_map(
    model: mujoco.MjModel,
    prefix: str,
    alternative: str,
) -> np.ndarray:
    return np.asarray(
        [
            _find_identifier(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                (f"{prefix}{leg}", alternative.format(leg=leg)),
            )
            for leg in LEG_NAMES
        ],
        dtype=int,
    )


def _actuator_map(
    model: mujoco.MjModel,
    prefix: str,
    alternative: str,
) -> np.ndarray:
    return np.asarray(
        [
            _find_identifier(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                (f"{prefix}{leg}", alternative.format(leg=leg)),
            )
            for leg in LEG_NAMES
        ],
        dtype=int,
    )


def _rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    matrix = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


def _orientation(
    data: mujoco.MjData,
) -> tuple[float, float, float]:
    """Extract conventional ZYX Euler angles from body-to-world rotation."""
    rotation = _rotation_matrix(data.qpos[3:7])

    roll = math.atan2(rotation[2, 1], rotation[2, 2])
    pitch = math.asin(
        float(np.clip(-rotation[2, 0], -1.0, 1.0))
    )
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])

    return roll, pitch, yaw


def _body_rates(
    data: mujoco.MjData,
) -> tuple[float, float]:
    """Convert global angular velocity into chassis-frame rates."""
    rotation = _rotation_matrix(data.qpos[3:7])
    angular_velocity = rotation.T @ data.qvel[3:6]

    return (
        float(angular_velocity[0]),
        float(angular_velocity[1]),
    )


def _leveler_attitude(
    data: mujoco.MjData,
) -> tuple[float, float, float, float]:
    """Convert MuJoCo body-to-world attitude into Leveler conventions.

    Coordinates:
        x: forward
        y: left
        z: up

    MuJoCo's body-to-world ZYX Euler convention gives:

        positive roll  = left side rises relative to right
        positive pitch = nose falls relative to rear

    leveling.py uses the same signs, so no conversion is applied.
    """
    roll, pitch, _ = _orientation(data)
    roll_rate, pitch_rate = _body_rates(data)

    return (
        roll,
        pitch,
        roll_rate,
        pitch_rate,
    )


def _leg_height_from_angle(angle: float) -> float:
    return 1000.0 * ARM_LENGTH_M * math.sin(angle)


def _angle_from_leg_height(height_mm: float) -> float:
    ratio = height_mm / (1000.0 * ARM_LENGTH_M)

    if not -1.0 <= ratio <= 1.0:
        raise ValueError(
            f"Impossible leg height {height_mm:.3f} mm"
        )

    return math.asin(ratio)


def _wheel_bodies(
    model: mujoco.MjModel,
    wheel_joint_ids: np.ndarray,
) -> np.ndarray:
    result = np.asarray(
        [model.jnt_bodyid[index] for index in wheel_joint_ids],
        dtype=int,
    )

    if len(set(result.tolist())) != 4:
        raise ValueError(
            "Wheel joints do not identify four distinct bodies"
        )

    return result


def _wheel_geometries(
    model: mujoco.MjModel,
    wheel_body_ids: np.ndarray,
) -> tuple[frozenset[int], ...]:
    result = []

    for body_id in wheel_body_ids:
        geometries = frozenset(
            index
            for index in range(model.ngeom)
            if model.geom_bodyid[index] == body_id
            and model.geom_contype[index] != 0
        )

        if not geometries:
            raise ValueError(
                f"Wheel body {body_id} has no collision geometry"
            )

        result.append(geometries)

    return tuple(result)


def _wheel_loads(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    wheel_geom_sets: tuple[frozenset[int], ...],
) -> np.ndarray:
    loads = np.zeros(4, dtype=float)
    force = np.zeros(6, dtype=float)

    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]

        if contact.efc_address < 0:
            continue

        mujoco.mj_contactForce(
            model,
            data,
            contact_index,
            force,
        )

        frame = np.asarray(contact.frame).reshape(3, 3)
        normal_world = frame[0]

        vertical_force = abs(
            float(force[0] * normal_world[2])
        )

        for leg_index, geom_ids in enumerate(wheel_geom_sets):
            if (
                contact.geom1 in geom_ids
                or contact.geom2 in geom_ids
            ):
                loads[leg_index] += vertical_force
                break

    return loads


def _contact_points(
    data: mujoco.MjData,
    wheel_body_ids: np.ndarray,
) -> np.ndarray:
    """Return wheel positions in chassis coordinates, in metres."""
    rotation = _rotation_matrix(data.qpos[3:7])
    origin = data.qpos[:3]

    return np.asarray(
        [
            rotation.T @ (data.xpos[body_id] - origin)
            for body_id in wheel_body_ids
        ],
        dtype=float,
    )


def _mass_centre(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> np.ndarray:
    masses = np.asarray(model.body_mass, dtype=float)
    total_mass = float(np.sum(masses))

    if total_mass <= 0:
        raise ValueError("Model has no positive body mass")

    return np.sum(
        data.xipos * masses[:, None],
        axis=0,
    ) / total_mass


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    unique = sorted(set(map(tuple, np.asarray(points, dtype=float))))

    if len(unique) < 3:
        return np.empty((0, 2), dtype=float)

    def cross(a, b, c):
        return (
            (b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0])
        )

    lower = []

    for point in unique:
        while (
            len(lower) >= 2
            and cross(lower[-2], lower[-1], point) <= 1e-10
        ):
            lower.pop()

        lower.append(point)

    upper = []

    for point in reversed(unique):
        while (
            len(upper) >= 2
            and cross(upper[-2], upper[-1], point) <= 1e-10
        ):
            upper.pop()

        upper.append(point)

    hull = lower[:-1] + upper[:-1]

    if len(hull) < 3:
        return np.empty((0, 2), dtype=float)

    return np.asarray(hull, dtype=float)


def _support_margin(
    support_points: np.ndarray,
    loads: np.ndarray,
    cog_world: np.ndarray,
) -> float:
    active = np.asarray(support_points)[
        loads > CONTACT_FORCE_EPS_N
    ]

    if len(active) < 3:
        return -1.0

    if not np.all(np.isfinite(active)):
        return -1.0

    if not np.all(np.isfinite(cog_world)):
        return -1.0

    centre = np.mean(active, axis=0)
    centred = active - centre

    _, singular_values, vh = np.linalg.svd(
        centred,
        full_matrices=False,
    )

    if len(singular_values) < 2 or singular_values[1] < 1e-8:
        return -1.0

    normal = vh[-1]

    if normal[2] < 0:
        normal = -normal

    gravity = np.array([0.0, 0.0, -1.0])
    denominator = float(np.dot(normal, gravity))

    if abs(denominator) < 1e-8:
        return -1.0

    distance = float(
        np.dot(normal, centre - cog_world) / denominator
    )

    projected_cog = cog_world + distance * gravity

    axis_u = vh[0].copy()
    axis_u /= np.linalg.norm(axis_u)

    axis_v = np.cross(normal, axis_u)
    axis_v /= np.linalg.norm(axis_v)

    relative_support = active - centre

    support_2d = np.column_stack(
        (
            relative_support @ axis_u,
            relative_support @ axis_v,
        )
    )

    relative_cog = projected_cog - centre

    cog_2d = np.array(
        [
            np.dot(relative_cog, axis_u),
            np.dot(relative_cog, axis_v),
        ]
    )

    hull = _convex_hull_2d(support_2d)

    if len(hull) < 3:
        return -1.0

    margins = []

    for index, start in enumerate(hull):
        end = hull[(index + 1) % len(hull)]
        edge = end - start
        length = float(np.linalg.norm(edge))

        if length < 1e-9:
            continue

        relative = cog_2d - start

        signed_distance = (
            edge[0] * relative[1]
            - edge[1] * relative[0]
        ) / length

        margins.append(float(signed_distance))

    return min(margins) if margins else -1.0


def _wheel_ground_speeds(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    wheel_body_ids: np.ndarray,
    steer_joint_ids: np.ndarray,
) -> np.ndarray:
    body_rotation = _rotation_matrix(data.qpos[3:7])
    ground_speeds = np.zeros(4, dtype=float)

    for index in range(4):
        velocity = np.zeros(6, dtype=float)

        mujoco.mj_objectVelocity(
            model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            int(wheel_body_ids[index]),
            velocity,
            0,
        )

        steering_angle = float(
            data.qpos[
                model.jnt_qposadr[int(steer_joint_ids[index])]
            ]
        )

        forward_body = np.array([
            math.cos(steering_angle),
            math.sin(steering_angle),
            0.0,
        ])

        forward_world = body_rotation @ forward_body

        ground_speeds[index] = float(
            np.dot(velocity[3:6], forward_world)
        )

    return ground_speeds


def _wheel_slip(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    wheel_body_ids: np.ndarray,
    wheel_joint_ids: np.ndarray,
    steer_joint_ids: np.ndarray,
    loads: np.ndarray,
) -> float:
    """Calculate longitudinal tyre slip in consistent SI units.

    MuJoCo joint velocity is rad/s.
    Wheel radius is metres.
    Both wheel peripheral speed and ground speed are therefore m/s.

    mj_objectVelocity returns angular velocity followed by linear
    velocity. With flg_local=0, the linear component is world-frame
    velocity of the wheel body origin.

    The wheel joint axis is +Y after the steering transform.
    Positive spin produces positive forward rolling speed.
    """
    maximum = 0.0
    ground_speeds = _wheel_ground_speeds(
        model,
        data,
        wheel_body_ids,
        steer_joint_ids,
    )

    for index in range(4):
        if loads[index] <= CONTACT_FORCE_EPS_N:
            continue

        body_id = int(wheel_body_ids[index])
        wheel_joint = int(wheel_joint_ids[index])
        steer_joint = int(steer_joint_ids[index])

        angular_speed_radps = float(
            data.qvel[model.jnt_dofadr[wheel_joint]]
        )

        wheel_speed_mps = (
            angular_speed_radps * WHEEL_RADIUS_M
        )

        steering_angle = float(
            data.qpos[model.jnt_qposadr[steer_joint]]
        )

        forward_body = np.array(
            [
                math.cos(steering_angle),
                math.sin(steering_angle),
                0.0,
            ]
        )

        ground_speed_mps = float(ground_speeds[index])

        if max(
            abs(ground_speed_mps),
            abs(wheel_speed_mps),
        ) < SLIP_MEASUREMENT_MIN_MPS:
            continue

        denominator = max(
            abs(ground_speed_mps),
            abs(wheel_speed_mps),
            SLIP_SPEED_EPS_MPS,
        )

        slip = (
            abs(wheel_speed_mps - ground_speed_mps)
            / denominator
        )

        maximum = max(maximum, slip)

    return maximum


def _apply_controls(
    data: mujoco.MjData,
    arm_actuators: np.ndarray,
    steer_actuators: np.ndarray,
    wheel_actuators: np.ndarray,
    arm_targets: np.ndarray,
    steer_targets: np.ndarray,
    wheel_targets: np.ndarray,
) -> None:
    data.ctrl[arm_actuators] = arm_targets
    data.ctrl[steer_actuators] = steer_targets
    data.ctrl[wheel_actuators] = wheel_targets


def _initialise_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    start: tuple[float, float, float],
    heights: np.ndarray,
    size: tuple[float, float],
) -> float:
    x, y, yaw = map(float, start)

    rows, columns = heights.shape
    length, width = map(float, size)

    def sample(px: float, py: float) -> float:
        u = np.clip(
            (px / length + 0.5) * (columns - 1),
            0.0,
            columns - 1.0,
        )
        v = np.clip(
            (py / width + 0.5) * (rows - 1),
            0.0,
            rows - 1.0,
        )

        x0 = int(np.floor(u))
        y0 = int(np.floor(v))
        x1 = min(x0 + 1, columns - 1)
        y1 = min(y0 + 1, rows - 1)

        fx = u - x0
        fy = v - y0

        return float(
            (1.0 - fx) * (1.0 - fy) * heights[y0, x0]
            + fx * (1.0 - fy) * heights[y0, x1]
            + (1.0 - fx) * fy * heights[y1, x0]
            + fx * fy * heights[y1, x1]
        )

    local_wheels = (
        (0.440, 0.340),
        (0.440, -0.340),
        (-0.440, 0.340),
        (-0.440, -0.340),
    )

    cosine = math.cos(yaw)
    sine = math.sin(yaw)

    ground = np.asarray(
        [
            sample(
                x + cosine * wx - sine * wy,
                y + sine * wx + cosine * wy,
            )
            for wx, wy in local_wheels
        ],
        dtype=float,
    )

    wheel_xy = np.asarray(local_wheels, dtype=float)

    design = np.column_stack(
        (wheel_xy[:, 0], wheel_xy[:, 1], np.ones(4))
    )
    plane_coefficients, _, _, _ = np.linalg.lstsq(
        design,
        ground,
        rcond=None,
    )

    terrain_x_slope = float(plane_coefficients[0])
    terrain_y_slope = float(plane_coefficients[1])

    terrain_plane = (
        terrain_x_slope * wheel_xy[:, 0]
        + terrain_y_slope * wheel_xy[:, 1]
    )

    terrain_plane_range = float(np.ptp(terrain_plane))
    available_range = MAX_LEG_HEIGHT_MM - MIN_LEG_HEIGHT_MM

    body_slope_scale = (
        max(0.0, 1.0 - available_range / (1000.0 * terrain_plane_range))
        if terrain_plane_range * 1000.0 > available_range
        else 0.0
    )

    body_x_slope = terrain_x_slope * body_slope_scale
    body_y_slope = terrain_y_slope * body_slope_scale

    body_plane = (
        body_x_slope * wheel_xy[:, 0]
        + body_y_slope * wheel_xy[:, 1]
    )

    required_heights = ground - body_plane
    relative_heights = 1000.0 * (
        required_heights - float(np.mean(required_heights))
    )

    static_sag_mm = (
        float(np.sum(model.body_mass)) * 9.81
        / (4.0 * 8.2)
    )

    minimum_offset = (
        MIN_LEG_HEIGHT_MM - float(np.min(relative_heights))
    )
    maximum_offset = (
        MAX_LEG_HEIGHT_MM - float(np.max(relative_heights))
    )

    nominal_offset = (
        0.5 * (MIN_LEG_HEIGHT_MM + MAX_LEG_HEIGHT_MM)
        - static_sag_mm
    )

    offset = float(np.clip(
        nominal_offset,
        minimum_offset,
        maximum_offset,
    ))

    if terrain_plane_range * 1000.0 > available_range:
        residual_min = float(np.min(required_heights))
        residual_max = float(np.max(required_heights))
        if residual_max - residual_min <= 1e-12:
            raise ValueError("Terrain requires suspension travel but has no height range")
        commanded = (
            MIN_LEG_HEIGHT_MM
            + (required_heights - residual_min)
            * available_range
            / (residual_max - residual_min)
        )
    else:
        commanded = np.clip(
            relative_heights + offset,
            MIN_LEG_HEIGHT_MM + 1e-6,
            MAX_LEG_HEIGHT_MM - 1e-6,
        )

    if terrain_plane_range * 1000.0 > available_range:
        commanded = np.clip(
            commanded,
            MIN_LEG_HEIGHT_MM,
            MAX_LEG_HEIGHT_MM,
        )

    unavoidable_tilt_deg = math.degrees(
        math.atan(
            math.hypot(body_x_slope, body_y_slope)
        )
    )

    roll = math.atan(body_y_slope)
    pitch = -math.atan(body_x_slope)

    cr = math.cos(roll / 2.0)
    sr = math.sin(roll / 2.0)
    cp = math.cos(pitch / 2.0)
    sp = math.sin(pitch / 2.0)
    cy = math.cos(yaw / 2.0)
    sy = math.sin(yaw / 2.0)

    data.qpos[:3] = (
        x,
        y,
        float(np.mean(required_heights))
        + WHEEL_RADIUS_M
        + WHEEL_OFFSET_Z
        - float(np.mean(commanded)) / 1000.0,
    )

    data.qpos[3:7] = (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )

    for leg, height in zip(LEG_NAMES, commanded):
        arm_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            f"{leg}_arm",
        )
        upright_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            f"{leg}_upright",
        )

        angle = _angle_from_leg_height(float(height))

        data.qpos[model.jnt_qposadr[arm_id]] = angle
        data.qpos[model.jnt_qposadr[upright_id]] = -angle

    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    return unavoidable_tilt_deg


def _path_command(
    position: np.ndarray,
    yaw: float,
    goal: np.ndarray,
    speed: float,
    contact_points: np.ndarray,
) -> tuple[float, float, float, float]:
    """Generate forward path-following commands with feasible yaw rate.

    Translation is along the chassis forward axis. Heading error is
    corrected by yaw rate rather than by requesting an infeasible
    lateral crab velocity.

    The steering feasibility calculation uses the steering module's
    documented units: mm, mm/s and rad/s.

    If the requested yaw rate exceeds the steering envelope, reduce
    its magnitude by bisection. Never relax the mechanical steering
    limit and never replace an infeasible steering command by clipping
    the wheel angles.
    """
    delta = goal - position[:2]
    distance = float(np.linalg.norm(delta))

    if distance <= GOAL_TOLERANCE_M:
        return 0.0, 0.0, 0.0, distance

    heading = math.atan2(delta[1], delta[0])

    error = math.atan2(
        math.sin(heading - yaw),
        math.cos(heading - yaw),
    )

    desired_speed = min(
        speed,
        speed * distance / SLOWDOWN_DISTANCE_M,
    )

    vx = desired_speed
    vy = 0.0

    requested_wz = float(
        np.clip(
            HEADING_GAIN * error,
            -MAX_YAW_RATE_RADPS,
            MAX_YAW_RATE_RADPS,
        )
    )

    # steering.py operates in millimetres and millimetres/second.
    # The path follower and MuJoCo operate in metres and metres/second.
    points_mm = np.asarray(contact_points, dtype=float) * 1000.0
    vx_mmps = vx * 1000.0
    vy_mmps = vy * 1000.0

    def feasible(candidate_wz: float) -> bool:
        try:
            angles, _ = wheel_commands(
                vx_mmps,
                vy_mmps,
                candidate_wz,
                points_mm,
            )
        except ValueError:
            return False

        return bool(
            np.all(np.isfinite(angles))
            and np.all(
                np.abs(angles) <= MAX_STEER_RAD + 1e-9
            )
        )

    if feasible(requested_wz):
        wz = requested_wz
    elif feasible(0.0):
        low = 0.0
        high = 1.0

        for _ in range(STEERING_SEARCH_ITERATIONS):
            middle = (low + high) / 2.0
            candidate = requested_wz * middle

            if feasible(candidate):
                low = middle
            else:
                high = middle

        wz = requested_wz * low

    else:
        raise ValueError(
            "Path follower cannot represent its forward velocity "
            "within the mechanical steering limits"
        )

    return vx, vy, wz, distance


def _make_renderer(
    model: mujoco.MjModel,
    video_path: str | None,
) -> tuple[Any, Any]:
    if video_path is None:
        return None, None

    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise RuntimeError(
            "Video output requires imageio and an ffmpeg backend"
        ) from exc

    path = Path(video_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    renderer = mujoco.Renderer(
        model,
        height=VIDEO_HEIGHT,
        width=VIDEO_WIDTH,
    )

    try:
        writer = imageio.get_writer(
            str(path),
            fps=VIDEO_FPS,
            codec="libx264",
        )
    except Exception:
        renderer.close()
        raise

    return renderer, writer


def _capture_frame(
    renderer: Any,
    writer: Any,
    data: mujoco.MjData,
) -> None:
    renderer.update_scene(data)
    writer.append_data(renderer.render())


def _limits(
    name: str,
    reached_goal: bool,
    max_tilt_deg: float,
    max_standing_tilt_deg: float,
    unavoidable_tilt_deg: float,
    four_wheel_share: float,
    min_tipping_margin_m: float,
    max_slip: float,
    fell_over: bool,
) -> dict[str, bool]:
    return {
        "reached_goal": reached_goal,
        "standing_tilt": (
            max_standing_tilt_deg
            <= unavoidable_tilt_deg + STANDING_TILT_LIMIT_DEG
        ),
        "driving_tilt": (
            max_tilt_deg
            <= unavoidable_tilt_deg + DRIVING_TILT_LIMIT_DEG
        ),
        "tilt": (
            max_tilt_deg
            <= unavoidable_tilt_deg + DRIVING_TILT_LIMIT_DEG
        ),
        "four_wheel_contact": (
            four_wheel_share >= MIN_FOUR_WHEEL_SHARE
        ),
        "tipping_margin": (
            min_tipping_margin_m >= MIN_TIPPING_MARGIN_M
        ),
        "slip": max_slip <= MAX_SLIP_RATIO,
        "no_fall": not fell_over,
    }


def run(
    name: str,
    seed: int,
    payload_kg: float,
    speed: float = 0.4,
    video_path: str | None = None,
) -> dict[str, Any]:
    if not math.isfinite(payload_kg) or not 0 <= payload_kg <= 50:
        raise ValueError("Payload must be between 0 and 50 kg")

    if not math.isfinite(speed) or not 0 < speed <= MAX_WHEEL_SPEED_MPS:
        raise ValueError(
            f"Speed must be in (0, {MAX_WHEEL_SPEED_MPS}] m/s"
        )

    heights, size, start, goal, friction = make(name, seed)

    heights = np.asarray(heights, dtype=float)
    goal = np.asarray(goal, dtype=float)
    size = tuple(map(float, size))

    if (
        heights.ndim != 2
        or min(heights.shape) < 2
        or not np.all(np.isfinite(heights))
    ):
        raise ValueError(
            "Terrain heights must be a finite 2D array"
        )

    if goal.shape != (2,) or not np.all(np.isfinite(goal)):
        raise ValueError(
            "Terrain goal must contain finite x and y"
        )

    if len(size) != 2 or min(size) <= 0:
        raise ValueError(
            "Terrain size must contain two positive dimensions"
        )

    if np.ptp(heights) <= 1e-10:
        heights = heights - float(np.mean(heights))
        terrain_argument = None
        size_argument = None
    else:
        terrain_argument = heights
        size_argument = size

    xml = build_xml(
        heights=terrain_argument,
        size=size_argument,
        payload_kg=payload_kg,
        friction=friction,
    )

    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.timestep = PHYSICS_DT_S

    data = mujoco.MjData(model)

    arm_joints = _joint_map(model, "arm_", "{leg}_arm")
    steer_joints = _joint_map(
        model,
        "steer_",
        "{leg}_steering",
    )
    wheel_joints = _joint_map(
        model,
        "wheel_",
        "{leg}_spin",
    )

    arm_actuators = _actuator_map(
        model,
        "arm_",
        "{leg}_spring",
    )
    steer_actuators = _actuator_map(
        model,
        "steer_",
        "{leg}_steer_servo",
    )
    wheel_actuators = _actuator_map(
        model,
        "wheel_",
        "{leg}_drive",
    )

    for joints, actuators, label in (
        (arm_joints, arm_actuators, "arm"),
        (steer_joints, steer_actuators, "steering"),
        (wheel_joints, wheel_actuators, "wheel"),
    ):
        for leg, joint_id, actuator_id in zip(
            LEG_NAMES,
            joints,
            actuators,
        ):
            if model.actuator_trnid[actuator_id, 0] != joint_id:
                raise ValueError(
                    f"{label} actuator mapping mismatch for {leg}"
                )

    wheel_body_ids = _wheel_bodies(model, wheel_joints)
    wheel_geom_sets = _wheel_geometries(
        model,
        wheel_body_ids,
    )

    wheel_dof_ids = model.jnt_dofadr[wheel_joints]
    model.dof_frictionloss[wheel_dof_ids] = 160.0

    unavoidable_tilt_deg = _initialise_pose(
        model,
        data,
        start,
        heights,
        size,
    )

    leveler = Leveler()
    # CAD low underside, including tunnel and battery pods (metres).
    xx, yy = np.meshgrid(np.linspace(-.30, .30, 31),
                         np.linspace(-.28, .28, 29))
    mask = ((abs(yy) <= .125) | ((abs(xx) <= .23) & (abs(yy) <= .15))
            | ((abs(xx) <= .15) & (abs(yy) >= .155)))
    underside = np.column_stack((xx[mask], yy[mask],
                                 np.full(np.count_nonzero(mask), -.194)))

    renderer, writer = _make_renderer(model, video_path)

    next_frame_time = 0.0
    frame_interval = 1.0 / VIDEO_FPS

    commanded_drive_speed = 0.0
    maximum_start_acceleration = speed / 2.0
    previous_wheel_speeds_mps = np.zeros(4, dtype=float)

    tilt_samples: list[float] = []
    standing_tilt_samples: list[tuple[float, float]] = []
    four_wheel_samples: list[bool] = []
    settle_rates_since: float | None = None
    driving_started_at: float | None = None
    fall_wheel_loads: np.ndarray | None = None
    lost_contact_wheels: set[str] = set()

    minimum_margin = math.inf
    maximum_slip = 0.0

    reached_goal = False
    fell_over = False
    run_error: str | None = None

    filtered_loads = np.zeros(4, dtype=float)

    initial_cog = _mass_centre(model, data)
    initial_rotation = _rotation_matrix(data.qpos[3:7])

    cog_offset_mm = 1000.0 * (
        initial_rotation.T
        @ (initial_cog - data.qpos[:3])
    )[:2]

    commanded_heights = np.asarray(
        [
            _leg_height_from_angle(
                float(data.qpos[model.jnt_qposadr[joint]])
            )
            for joint in arm_joints
        ],
        dtype=float,
    )

    if np.any(
        (commanded_heights < MIN_LEG_HEIGHT_MM)
        | (commanded_heights > MAX_LEG_HEIGHT_MM)
    ):
        raise ValueError(
            "Initial commanded suspension position "
            "exceeds static active travel"
        )

    total_steps = math.ceil(
        MAX_RUN_TIME_S / CONTROL_DT_S
    )

    substeps = round(
        CONTROL_DT_S / model.opt.timestep
    )

    if substeps < 1:
        raise ValueError(
            "Invalid physics/control timestep ratio"
        )

    try:
        try:
            for _ in range(total_steps):
                elapsed = float(data.time)

                roll, pitch, yaw = _orientation(data)

                # Convert attitude and angular rates together.
                # Do not independently invert signs elsewhere.
                level_roll, level_pitch, level_roll_rate, level_pitch_rate = (
                    _leveler_attitude(data)
                )

                measured_heights = np.asarray(
                    [
                        _leg_height_from_angle(
                            float(
                                data.qpos[
                                    model.jnt_qposadr[joint]
                                ]
                            )
                        )
                        for joint in arm_joints
                    ],
                    dtype=float,
                )

                loads = _wheel_loads(
                    model,
                    data,
                    wheel_geom_sets,
                )

                filtered_loads = (
                    LOAD_FILTER_ALPHA * loads
                    + (1.0 - LOAD_FILTER_ALPHA) * filtered_loads
                )

                rates_small = (
                    max(
                        abs(math.degrees(level_roll_rate)),
                        abs(math.degrees(level_pitch_rate)),
                    )
                    <= SETTLE_RATE_LIMIT_DEGPS
                )

                if elapsed >= SETTLE_TIME_S and rates_small:
                    if settle_rates_since is None:
                        settle_rates_since = elapsed
                else:
                    settle_rates_since = None

                driving = (
                    elapsed >= MAX_SETTLE_TIME_S
                    or (
                        settle_rates_since is not None
                        and elapsed - settle_rates_since
                        >= SETTLE_STABLE_TIME_S
                    )
                )

                if driving and driving_started_at is None:
                    driving_started_at = elapsed
                    model.dof_frictionloss[wheel_dof_ids] = 0.0

                points = _contact_points(
                    data,
                    wheel_body_ids,
                )

                if driving:
                    commanded_drive_speed = min(
                        speed,
                        commanded_drive_speed
                        + maximum_start_acceleration * CONTROL_DT_S,
                    )

                    vx, vy, wz, distance = _path_command(
                        data.qpos[:3],
                        yaw,
                        goal,
                        commanded_drive_speed,
                        points,
                    )

                    if distance <= GOAL_TOLERANCE_M:
                        reached_goal = True
                        break
                else:
                    commanded_drive_speed = 0.0
                    vx = vy = wz = 0.0

                ride = {}
                if name == "cross_axle":
                    rotation = _rotation_matrix(data.qpos[3:7])
                    # Sample the underside swept 0.6 m body-forward.
                    offsets = np.linspace(0.0, .6, 31)
                    surface = underside @ rotation.T + data.qpos[:3]
                    sweep = surface[None, :, :] + offsets[:, None, None] * (
                        np.array([math.cos(yaw), math.sin(yaw), 0.0]))
                    ground = _sample_height(heights, size, sweep[..., 0], sweep[..., 1])
                    rise = float(np.max(ground + .020 - sweep[..., 2]))
                    margin = _support_margin(data.xpos[wheel_body_ids], loads,
                                             _mass_centre(model, data))
                    # Reserve margin for CG shift and arm travel (|dx| <= .75|dh|).
                    stable = max(0.0, margin) / (np.linalg.norm(rotation[:2, 2]) + .75)
                    vertical = max(.1, float(rotation[2, 2]))
                    ride = dict(clearance_rise_mm=1000.0 * rise / vertical,
                                stable_rise_mm=1000.0 * stable)
                requested_heights = np.asarray(
                    leveler.step(
                        CONTROL_DT_S,
                        math.degrees(level_roll),
                        math.degrees(level_pitch),
                        math.degrees(level_roll_rate),
                        math.degrees(level_pitch_rate),
                        commanded_heights.copy(),
                        filtered_loads.copy(),
                        cog_offset_mm.copy(),
                        driving,
                        **ride,
                    ),
                    dtype=float,
                )

                if requested_heights.shape != (4,):
                    raise ValueError(
                        "Leveler must return four leg heights "
                        "in FL, FR, RL, RR order"
                    )

                if not np.all(np.isfinite(requested_heights)):
                    raise ValueError(
                        "Leveler returned non-finite leg heights"
                    )

                if np.any(
                    (requested_heights < MIN_LEG_HEIGHT_MM)
                    | (requested_heights > MAX_LEG_HEIGHT_MM)
                ):
                    raise ValueError(
                        "Leveler requested a leg position "
                        "outside active travel"
                    )

                droop_contact = (
                    (measured_heights < MIN_MEASURED_LEG_HEIGHT_MM)
                    & (measured_heights >= MIN_MEASURED_LEG_HEIGHT_MM - 5.0)
                    & (loads <= CONTACT_FORCE_EPS_N)
                )

                invalid_measured = (
                    (measured_heights < MIN_MEASURED_LEG_HEIGHT_MM - 5.0)
                    | (
                        (measured_heights < MIN_MEASURED_LEG_HEIGHT_MM)
                        & ~droop_contact
                    )
                    | (
                        measured_heights
                        > MAX_MEASURED_LEG_HEIGHT_MM + 1e-6
                    )
                )

                if np.any(invalid_measured):
                    raise ValueError(
                        "Measured suspension position exceeded "
                        "mechanical travel or droop softness: "
                        f"{np.round(measured_heights, 2).tolist()} mm; "
                        f"loads={np.round(loads, 2).tolist()} N"
                    )

                lost_contact_wheels.update(
                    LEG_NAMES[index]
                    for index in np.flatnonzero(droop_contact)
                )

                maximum_change = (
                    LEG_RATE_MMPS * CONTROL_DT_S
                )

                leg_targets = np.clip(
                    requested_heights,
                    commanded_heights - maximum_change,
                    commanded_heights + maximum_change,
                )

                if np.any(
                    (leg_targets < MIN_LEG_HEIGHT_MM - 1e-6)
                    | (leg_targets > MAX_LEG_HEIGHT_MM + 1e-6)
                ):
                    raise ValueError(
                        "Rate-limited static command "
                        "exceeds active travel"
                    )

                arm_targets = np.asarray(
                    [
                        _angle_from_leg_height(height)
                        for height in leg_targets
                    ],
                    dtype=float,
                )

                # steering.py uses millimetres and mm/s.
                # Acceptance and MuJoCo use metres and m/s.
                points_mm = points * 1000.0

                if driving:
                    steer_angles, wheel_speeds_mmps = wheel_commands(
                        vx * 1000.0,
                        vy * 1000.0,
                        wz,
                        points_mm,
                    )
                else:
                    steer_angles = np.zeros(4, dtype=float)
                    wheel_speeds_mmps = np.zeros(4, dtype=float)

                steer_angles = np.asarray(
                    steer_angles,
                    dtype=float,
                )

                wheel_speeds_mmps = np.asarray(
                    wheel_speeds_mmps,
                    dtype=float,
                )

                if steer_angles.shape != (4,):
                    raise ValueError(
                        "Steering must return four angles"
                    )

                if wheel_speeds_mmps.shape != (4,):
                    raise ValueError(
                        "Steering must return four wheel speeds"
                    )

                if (
                    not np.all(np.isfinite(steer_angles))
                    or not np.all(np.isfinite(wheel_speeds_mmps))
                ):
                    raise ValueError(
                        "Steering returned non-finite commands"
                    )

                if np.any(
                    np.abs(steer_angles) > MAX_STEER_RAD + 1e-6
                ):
                    raise ValueError(
                        "Steering command exceeds "
                        "the 45-degree limit"
                    )

                # Convert the steering module's mm/s into SI m/s
                # before applying the independent wheel-speed limit.
                wheel_speeds_mps = (
                    wheel_speeds_mmps / 1000.0
                )

                maximum_commanded_speed = float(
                    np.max(np.abs(wheel_speeds_mps))
                )

                if maximum_commanded_speed > MAX_WHEEL_SPEED_MPS:
                    wheel_speeds_mps *= (
                        MAX_WHEEL_SPEED_MPS
                        / maximum_commanded_speed
                    )

                ground_speeds_mps = _wheel_ground_speeds(
                    model,
                    data,
                    wheel_body_ids,
                    steer_joints,
                )

                traction_limits = (
                    TRACTION_SPEED_MARGIN
                    * np.abs(ground_speeds_mps)
                    + TRACTION_SPEED_OFFSET_MPS
                )

                wheel_speeds_mps = (
                    np.sign(wheel_speeds_mps)
                    * np.minimum(
                        np.abs(wheel_speeds_mps),
                        traction_limits,
                    )
                )

                maximum_acceleration_step = (
                    MAX_WHEEL_ACCEL_MPS2 * CONTROL_DT_S
                )

                wheel_speeds_mps = np.clip(
                    wheel_speeds_mps,
                    previous_wheel_speeds_mps
                    - maximum_acceleration_step,
                    previous_wheel_speeds_mps
                    + maximum_acceleration_step,
                )

                previous_wheel_speeds_mps = (
                    wheel_speeds_mps.copy()
                )

                # The MuJoCo velocity actuator expects rad/s.
                wheel_targets = (
                    wheel_speeds_mps / WHEEL_RADIUS_M
                )

                _apply_controls(
                    data,
                    arm_actuators,
                    steer_actuators,
                    wheel_actuators,
                    arm_targets,
                    steer_angles,
                    wheel_targets,
                )

                commanded_heights = leg_targets.copy()

                for _ in range(substeps):
                    mujoco.mj_step(model, data)

                    if not np.all(np.isfinite(data.qpos)):
                        fell_over = True
                        break

                    if (
                        renderer is not None
                        and data.time >= next_frame_time
                    ):
                        _capture_frame(
                            renderer,
                            writer,
                            data,
                        )
                        next_frame_time += frame_interval

                if fell_over:
                    break

                roll, pitch, _ = _orientation(data)

                tilt_deg = math.degrees(
                    math.acos(
                        float(
                            np.clip(
                                math.cos(roll)
                                * math.cos(pitch),
                                -1.0,
                                1.0,
                            )
                        )
                    )
                )

                if (
                    tilt_deg >= TILT_FAILURE_DEG
                    or data.qpos[2] < MIN_BODY_HEIGHT_M
                ):
                    fell_over = True
                    fall_wheel_loads = _wheel_loads(
                        model,
                        data,
                        wheel_geom_sets,
                    )

                if (
                    driving_started_at is None
                    or data.time <= driving_started_at
                ):
                    standing_tilt_samples.append(
                        (float(data.time), tilt_deg)
                    )
                else:
                    tilt_samples.append(tilt_deg)

                    loads = _wheel_loads(
                        model,
                        data,
                        wheel_geom_sets,
                    )

                    total_load = float(np.sum(loads))

                    all_loaded = (
                        total_load > CONTACT_FORCE_EPS_N
                        and bool(
                            np.all(
                                loads
                                >= MIN_WHEEL_LOAD_FRACTION * total_load
                            )
                        )
                    )

                    four_wheel_samples.append(all_loaded)

                    support_points = np.asarray(
                        data.xpos[wheel_body_ids],
                        dtype=float,
                    ).copy()

                    cog_world = _mass_centre(
                        model,
                        data,
                    )

                    margin = _support_margin(
                        support_points,
                        loads,
                        cog_world,
                    )

                    minimum_margin = min(
                        minimum_margin,
                        margin,
                    )

                    slip = _wheel_slip(
                        model,
                        data,
                        wheel_body_ids,
                        wheel_joints,
                        steer_joints,
                        loads,
                    )

                    maximum_slip = max(
                        maximum_slip,
                        slip,
                    )

                if fell_over:
                    break

        except Exception as exc:
            run_error = f"{type(exc).__name__}: {exc}"

        elapsed = float(data.time)

    finally:
        if writer is not None:
            writer.close()

        if renderer is not None:
            renderer.close()

    max_tilt = (
        max(tilt_samples)
        if tilt_samples
        else math.inf
    )

    standing_window_start = (
        driving_started_at
        if driving_started_at is not None
        else elapsed
    ) - 0.5

    standing_window = [
        tilt
        for sample_time, tilt in standing_tilt_samples
        if sample_time >= standing_window_start
    ]

    max_standing_tilt = (
        max(standing_window)
        if standing_window
        else math.inf
    )

    mean_tilt = (
        float(np.mean(tilt_samples))
        if tilt_samples
        else math.inf
    )

    four_wheel_share = (
        float(np.mean(four_wheel_samples))
        if four_wheel_samples
        else 0.0
    )

    if not math.isfinite(minimum_margin):
        minimum_margin = -1.0

    checks = _limits(
        name,
        reached_goal,
        max_tilt,
        max_standing_tilt,
        unavoidable_tilt_deg,
        four_wheel_share,
        minimum_margin,
        maximum_slip,
        fell_over,
    )

    result = {
        "terrain": name,
        "seed": int(seed),
        "payload_kg": float(payload_kg),
        "speed_mps": float(speed),
        "reached_goal": bool(reached_goal),
        "time_s": round(elapsed, 3),
        "max_tilt_deg": round(max_tilt, 4),
        "max_standing_tilt_deg": round(max_standing_tilt, 4),
        "unavoidable_tilt_deg": round(unavoidable_tilt_deg, 4),
        "mean_tilt_deg": round(mean_tilt, 4),
        "four_wheel_loaded_share": round(
            four_wheel_share,
            4,
        ),
        "min_tipping_margin_m": round(
            minimum_margin,
            4,
        ),
        "max_slip": round(maximum_slip, 4),
        "lost_contact_wheels": sorted(lost_contact_wheels),
        "fall_wheel_loads_n": (
            np.round(fall_wheel_loads, 2).tolist()
            if fall_wheel_loads is not None
            else None
        ),
        "fell_over": bool(fell_over),
        "checks": checks,
        "passed": all(checks.values()) and run_error is None,
    }

    if run_error is not None:
        result["error"] = run_error

    return result


def _parse_seeds(value: str) -> list[int]:
    try:
        if "," in value:
            seeds = [
                int(item.strip())
                for item in value.split(",")
            ]
        else:
            count = int(value)

            if count <= 0:
                raise ValueError

            seeds = list(range(count))

        if not seeds or any(seed < 0 for seed in seeds):
            raise ValueError

    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Provide a positive seed count or "
            "non-negative comma-separated seeds"
        ) from exc

    return seeds


def _video_filename(
    path: str,
    name: str,
    seed: int,
    multiple: bool,
) -> str:
    destination = Path(path)

    if not multiple:
        return str(destination)

    suffix = destination.suffix or ".mp4"

    return str(
        destination.with_name(
            f"{destination.stem}_{name}_seed{seed}{suffix}"
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MuJoCo terrain chassis acceptance tests"
    )

    parser.add_argument(
        "names",
        nargs="*",
        default=list(DEFAULT_GROUNDS),
        help="Terrain names to test",
    )

    parser.add_argument(
        "--payload",
        type=float,
        default=50.0,
        help="Payload mass in kg",
    )

    parser.add_argument(
        "--seeds",
        type=_parse_seeds,
        default=[0],
        help="Seed count or comma-separated seed values",
    )

    parser.add_argument(
        "--speed",
        type=float,
        default=0.4,
        help="Travel speed in m/s",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON results",
    )

    parser.add_argument(
        "--video",
        metavar="PATH",
        help="Save offscreen simulation video",
    )

    args = parser.parse_args()

    if (
        not math.isfinite(args.payload)
        or not 0 <= args.payload <= 50
    ):
        parser.error(
            "--payload must be between 0 and 50 kg"
        )

    if (
        not math.isfinite(args.speed)
        or not 0 < args.speed <= MAX_WHEEL_SPEED_MPS
    ):
        parser.error(
            f"--speed must be in (0, {MAX_WHEEL_SPEED_MPS}]"
        )

    results = []
    multiple = len(args.names) * len(args.seeds) > 1

    for name in args.names:
        for seed in args.seeds:
            video_path = (
                _video_filename(
                    args.video,
                    name,
                    seed,
                    multiple,
                )
                if args.video
                else None
            )

            try:
                result = run(
                    name=name,
                    seed=seed,
                    payload_kg=args.payload,
                    speed=args.speed,
                    video_path=video_path,
                )

            except Exception as exc:
                result = {
                    "terrain": name,
                    "seed": seed,
                    "payload_kg": args.payload,
                    "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }

            results.append(result)

    passed = sum(
        bool(result["passed"])
        for result in results
    )

    summary = {
        "passed": passed == len(results),
        "total": len(results),
        "passed_count": passed,
        "failed_count": len(results) - passed,
        "results": results,
    }

    if args.json:
        print(
            json.dumps(
                summary,
                indent=2,
                allow_nan=False,
            )
        )

    else:
        for result in results:
            status = (
                "PASS"
                if result["passed"]
                else "FAIL"
            )

            if "error" in result:
                if "max_tilt_deg" in result:
                    print(
                        f"{status} {result['terrain']} "
                        f"seed={result['seed']} "
                        f"payload={result['payload_kg']:.1f}kg "
                        f"error={result['error']} "
                        f"goal={result['reached_goal']} "
                        f"tilt_max={result['max_tilt_deg']:.2f}deg "
                        f"unavoidable={result['unavoidable_tilt_deg']:.2f}deg "
                        f"four_wheel="
                        f"{result['four_wheel_loaded_share']:.1%} "
                        f"margin={result['min_tipping_margin_m']:.3f}m"
                    )
                else:
                    print(
                        f"{status} {result['terrain']} "
                        f"seed={result['seed']}: "
                        f"{result['error']}"
                    )

                continue

            print(
                f"{status} {result['terrain']} "
                f"seed={result['seed']} "
                f"payload={result['payload_kg']:.1f}kg "
                f"goal={result['reached_goal']} "
                f"time={result['time_s']:.1f}s "
                f"tilt_max={result['max_tilt_deg']:.2f}deg "
                f"tilt_mean={result['mean_tilt_deg']:.2f}deg "
                f"standing_max={result['max_standing_tilt_deg']:.2f}deg "
                f"unavoidable={result['unavoidable_tilt_deg']:.2f}deg "
                f"four_wheel="
                f"{result['four_wheel_loaded_share']:.1%} "
                f"margin={result['min_tipping_margin_m']:.3f}m "
                f"slip={result['max_slip']:.2f} "
                f"lost_contact={','.join(result['lost_contact_wheels']) or 'none'} "
                f"fall_loads={result['fall_wheel_loads_n']} "
                f"fell={result['fell_over']}"
            )

            failed_checks = [
                key
                for key, value in result["checks"].items()
                if not value
            ]

            if failed_checks:
                print(
                    "  Failed checks: "
                    + ", ".join(failed_checks)
                )

        print(
            f"\nAcceptance: {passed}/{len(results)} passed"
        )

    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
