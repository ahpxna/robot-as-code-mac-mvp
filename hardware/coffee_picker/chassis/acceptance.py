"""MuJoCo terrain acceptance tests for the four-wheel-leg chassis."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from chassis_model import build_xml
from leveling import Leveler
from steering import wheel_commands
from terrain import make

LEG_NAMES = ("FL", "FR", "RL", "RR")
DEFAULT_GROUNDS = (
    "flat",
    "side_slope_20",
    "side_slope_25",
    "climb_30",
    "cross_axle",
)

GRAVITY = 9.81
WHEEL_RADIUS_M = 0.205
WHEELBASE_M = 0.880
TRACK_M = 0.680
ARM_LENGTH_M = 0.350
ARM_PIVOT_X_M = 0.030
STEER_OFFSET_X_M = 0.060

MAX_STEER_RAD = math.radians(45.0)
MAX_WHEEL_SPEED_MPS = 0.83
MAX_WHEEL_TORQUE_NM = 80.0
MAX_STEER_TORQUE_NM = 60.0

MIN_LEG_HEIGHT_MM = -174.0
MAX_LEG_HEIGHT_MM = 126.0
LEG_RATE_MMPS = 60.0

STANDING_TILT_LIMIT_DEG = 2.0
DRIVING_TILT_LIMIT_DEG = 5.0
MIN_WHEEL_LOAD_FRACTION = 0.05
MIN_FOUR_WHEEL_SHARE = 0.95
MIN_TIPPING_MARGIN_M = 0.0
MAX_SLIP_RATIO = 0.30

SETTLE_TIME_S = 2.0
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
SLIP_SPEED_EPS_MPS = 0.05
SLIP_MEASUREMENT_MIN_MPS = 0.10

VIDEO_FPS = 20
VIDEO_WIDTH = 960
VIDEO_HEIGHT = 720

def _identifier(model: mujoco.MjModel, kind: int, name: str) -> int:
    """Resolve a named MuJoCo object."""
    result = mujoco.mj_name2id(model, kind, name)
    if result < 0:
        raise ValueError(f"Missing model object: {name}")
    return result

def _find_identifier(
    model: mujoco.MjModel,
    kind: int,
    prefix: str,
    suffix: str,
) -> int:
    """Resolve a joint or actuator using its prefix and leg suffix."""
    matches = []

    count = {
        mujoco.mjtObj.mjOBJ_JOINT: model.njnt,
        mujoco.mjtObj.mjOBJ_ACTUATOR: model.nu,
        mujoco.mjtObj.mjOBJ_BODY: model.nbody,
        mujoco.mjtObj.mjOBJ_GEOM: model.ngeom,
    }[kind]

    for index in range(count):
        name = mujoco.mj_id2name(model, kind, index)
        if name and name.startswith(prefix) and name.endswith(suffix):
            matches.append(index)

    if len(matches) != 1:
        raise ValueError(
            f"Expected one {prefix}*{suffix}, found {len(matches)}"
        )

    return matches[0]

def _rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Convert a MuJoCo quaternion to a rotation matrix."""
    matrix = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)

def _orientation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> tuple[float, float, float]:
    """Return body roll, pitch and yaw in radians."""
    quaternion = data.qpos[3:7]
    rotation = _rotation_matrix(quaternion)

    roll = math.atan2(rotation[2, 1], rotation[2, 2])
    pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])

    return roll, pitch, yaw

def _body_rates(data: mujoco.MjData) -> tuple[float, float]:
    """Return body-frame roll and pitch rates."""
    rotation = _rotation_matrix(data.qpos[3:7])
    angular_velocity = rotation.T @ data.qvel[3:6]
    return float(angular_velocity[0]), float(angular_velocity[1])

def _angle_difference(target: float, current: float) -> float:
    """Return the shortest signed angular difference."""
    return math.atan2(
        math.sin(target - current),
        math.cos(target - current),
    )

def _leg_height_from_angle(angle: float) -> float:
    """Convert lower-arm angle to vertical travel in millimetres."""
    return 1000.0 * ARM_LENGTH_M * math.sin(angle)

def _angle_from_leg_height(height_mm: float) -> float:
    """Convert vertical travel in millimetres to lower-arm angle."""
    ratio = np.clip(
        height_mm / (1000.0 * ARM_LENGTH_M),
        -1.0,
        1.0,
    )
    return math.asin(float(ratio))

def _contact_points(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    wheel_body_ids: np.ndarray,
) -> np.ndarray:
    """Return wheel contact points in the chassis frame."""
    rotation = _rotation_matrix(data.qpos[3:7])
    origin = data.qpos[:3]

    points = np.empty((4, 3), dtype=float)

    for index, body_id in enumerate(wheel_body_ids):
        wheel_world = np.asarray(data.xpos[body_id])
        points[index] = rotation.T @ (wheel_world - origin)
        points[index, 2] -= WHEEL_RADIUS_M

    return points

def _wheel_loads(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    wheel_geom_sets: tuple[frozenset[int], ...],
) -> np.ndarray:
    """Sum vertical contact loads for each wheel."""
    loads = np.zeros(4, dtype=float)
    force = np.zeros(6, dtype=float)

    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]

        if contact.efc_address < 0:
            continue

        mujoco.mj_contactForce(model, data, contact_index, force)

        frame = np.asarray(contact.frame).reshape(3, 3)
        normal_world = frame[0]
        vertical_force = abs(float(force[0] * normal_world[2]))

        for leg_index, geom_ids in enumerate(wheel_geom_sets):
            if contact.geom1 in geom_ids or contact.geom2 in geom_ids:
                loads[leg_index] += vertical_force
                break

    return loads

def _support_margin(
    points_world: np.ndarray,
    loads: np.ndarray,
    cog_xy: np.ndarray,
) -> float:
    """Return signed distance from the CoG projection to the support hull."""
    active = points_world[loads > CONTACT_FORCE_EPS_N, :2]

    if len(active) < 3:
        return -1.0

    points = sorted(set(map(tuple, active)))

    if len(points) < 3:
        return -1.0

    def cross(
        origin: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> float:
        return (
            (a[0] - origin[0]) * (b[1] - origin[1])
            - (a[1] - origin[1]) * (b[0] - origin[0])
        )

    lower: list[tuple[float, float]] = []
    for point in points:
        while len(lower) >= 2 and cross(
            lower[-2], lower[-1], point
        ) <= 0:
            lower.pop()
        lower.append(point)

    upper: list[tuple[float, float]] = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(
            upper[-2], upper[-1], point
        ) <= 0:
            upper.pop()
        upper.append(point)

    hull = lower[:-1] + upper[:-1]

    if len(hull) < 3:
        return -1.0

    distances = []

    for index, start in enumerate(hull):
        end = hull[(index + 1) % len(hull)]
        edge = np.asarray(end) - np.asarray(start)
        length = float(np.linalg.norm(edge))

        if length < 1e-9:
            continue

        relative = cog_xy - np.asarray(start)
        signed_distance = (
            edge[0] * relative[1] - edge[1] * relative[0]
        ) / length

        distances.append(float(signed_distance))

    return min(distances) if distances else -1.0

def _wheel_slip(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    wheel_body_ids: np.ndarray,
    wheel_joint_ids: np.ndarray,
    steer_joint_ids: np.ndarray,
) -> float:
    """Measure maximum longitudinal wheel slip."""
    maximum = 0.0

    for index in range(4):
        body_id = int(wheel_body_ids[index])
        wheel_joint = int(wheel_joint_ids[index])
        steer_joint = int(steer_joint_ids[index])

        velocity = np.zeros(6, dtype=float)
        mujoco.mj_objectVelocity(
            model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            body_id,
            velocity,
            0,
        )

        wheel_speed = float(
            data.qvel[model.jnt_dofadr[wheel_joint]]
        ) * WHEEL_RADIUS_M

        steering_angle = float(
            data.qpos[model.jnt_qposadr[steer_joint]]
        )

        body_rotation = _rotation_matrix(data.qpos[3:7])
        forward_body = np.array(
            [math.cos(steering_angle), math.sin(steering_angle), 0.0]
        )
        forward_world = body_rotation @ forward_body

        ground_speed = float(np.dot(velocity[3:6], forward_world))

        if max(abs(ground_speed), abs(wheel_speed)) < SLIP_MEASUREMENT_MIN_MPS:
            continue

        denominator = max(
            abs(ground_speed),
            abs(wheel_speed),
            SLIP_SPEED_EPS_MPS,
        )

        slip = abs(wheel_speed - ground_speed) / denominator
        maximum = max(maximum, slip)

    return maximum

def _actuator_map(
    model: mujoco.MjModel,
    prefix: str,
) -> np.ndarray:
    """Find four actuators by their leg-specific names."""
    return np.array(
        [
            _find_identifier(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                prefix,
                suffix,
            )
            for suffix in LEG_NAMES
        ],
        dtype=int,
    )

def _joint_map(
    model: mujoco.MjModel,
    prefix: str,
) -> np.ndarray:
    """Find four joints by their leg-specific names."""
    return np.array(
        [
            _find_identifier(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                prefix,
                suffix,
            )
            for suffix in LEG_NAMES
        ],
        dtype=int,
    )

def _wheel_bodies(
    model: mujoco.MjModel,
    wheel_joint_ids: np.ndarray,
) -> np.ndarray:
    """Return bodies containing the wheel joints."""
    return np.asarray(
        [model.jnt_bodyid[index] for index in wheel_joint_ids],
        dtype=int,
    )

def _wheel_geometries(
    model: mujoco.MjModel,
    wheel_body_ids: np.ndarray,
) -> tuple[frozenset[int], ...]:
    """Find collision geometries attached to wheel bodies."""
    result = []

    for body_id in wheel_body_ids:
        geom_ids = frozenset(
            index
            for index in range(model.ngeom)
            if model.geom_bodyid[index] == body_id
            and model.geom_contype[index] != 0
        )

        if not geom_ids:
            raise ValueError(
                f"Wheel body {body_id} has no collision geometry"
            )

        result.append(geom_ids)

    return tuple(result)

def _apply_controls(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm_actuators: np.ndarray,
    steer_actuators: np.ndarray,
    wheel_actuators: np.ndarray,
    arm_targets: np.ndarray,
    steer_targets: np.ndarray,
    wheel_targets: np.ndarray,
) -> None:
    """Write commands to the model actuators."""
    for index in range(4):
        data.ctrl[arm_actuators[index]] = arm_targets[index]
        data.ctrl[steer_actuators[index]] = steer_targets[index]
        data.ctrl[wheel_actuators[index]] = wheel_targets[index]

def _initialise_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    start: tuple[float, float, float],
    heights: np.ndarray,
    size: tuple[float, float],
) -> None:
    """Place the robot at the terrain start pose."""
    x, y, yaw = map(float, start)

    rows, columns = heights.shape
    width, length = map(float, size)

    column = int(
        np.clip(
            (x / width + 0.5) * (columns - 1),
            0,
            columns - 1,
        )
    )
    row = int(
        np.clip(
            (y / length + 0.5) * (rows - 1),
            0,
            rows - 1,
        )
    )

    terrain_height = float(heights[row, column])

    data.qpos[:3] = (x, y, terrain_height + 0.45)
    data.qpos[3:7] = (
        math.cos(yaw / 2.0),
        0.0,
        0.0,
        math.sin(yaw / 2.0),
    )

    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

def _path_command(
    position: np.ndarray,
    yaw: float,
    goal: np.ndarray,
    speed: float,
) -> tuple[float, float, float, float]:
    """Compute body-frame velocity commands toward the goal."""
    delta = goal - position[:2]
    distance = float(np.linalg.norm(delta))

    if distance <= GOAL_TOLERANCE_M:
        return 0.0, 0.0, 0.0, distance

    heading = math.atan2(delta[1], delta[0])
    error = _angle_difference(heading, yaw)

    desired_speed = min(
        speed,
        speed * distance / SLOWDOWN_DISTANCE_M,
    )

    desired_speed = max(0.0, desired_speed)

    vx = desired_speed * math.cos(error)
    vy = desired_speed * math.sin(error)

    wz = float(
        np.clip(
            HEADING_GAIN * error,
            -MAX_YAW_RATE_RADPS,
            MAX_YAW_RATE_RADPS,
        )
    )

    return vx, vy, wz, distance

def _mass_centre(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> np.ndarray:
    """Return the system centre of mass in world coordinates."""
    masses = np.asarray(model.body_mass, dtype=float)
    total_mass = float(np.sum(masses))

    if total_mass <= 0:
        raise ValueError("Model has no positive body mass")

    positions = np.asarray(data.xipos)
    return np.sum(positions * masses[:, None], axis=0) / total_mass

def _make_renderer(
    model: mujoco.MjModel,
    video_path: str | None,
) -> tuple[Any, Any]:
    """Create an optional offscreen renderer and video writer."""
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

    writer = imageio.get_writer(
        str(path),
        fps=VIDEO_FPS,
        codec="libx264",
    )

    return renderer, writer

def _capture_frame(
    renderer: Any,
    writer: Any,
    data: mujoco.MjData,
) -> None:
    """Render and append a video frame."""
    renderer.update_scene(data)
    writer.append_data(renderer.render())

def _limits(
    name: str,
    reached_goal: bool,
    max_tilt_deg: float,
    four_wheel_share: float,
    min_tipping_margin_m: float,
    max_slip: float,
    fell_over: bool,
) -> dict[str, bool]:
    """Evaluate the acceptance criteria."""
    standing = name == "flat"

    tilt_limit = (
        STANDING_TILT_LIMIT_DEG
        if standing
        else DRIVING_TILT_LIMIT_DEG
    )

    return {
        "reached_goal": reached_goal,
        "tilt": max_tilt_deg <= tilt_limit,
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
    """Simulate one terrain and return its acceptance measurements."""
    if payload_kg < 0 or payload_kg > 50:
        raise ValueError("Payload must be between 0 and 50 kg")

    if not 0 < speed <= MAX_WHEEL_SPEED_MPS:
        raise ValueError(
            f"Speed must be in (0, {MAX_WHEEL_SPEED_MPS}] m/s"
        )

    heights, size, start, goal, friction = make(name, seed)

    heights = np.asarray(heights, dtype=float)
    goal = np.asarray(goal, dtype=float)

    if heights.ndim != 2 or min(heights.shape) < 2:
        raise ValueError("Terrain heights must be a 2D array")

    if goal.shape != (2,):
        raise ValueError("Terrain goal must contain x and y")

    xml = build_xml(
        heights=heights,
        size=size,
        payload_kg=payload_kg,
        friction=friction,
    )

    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.timestep = PHYSICS_DT_S

    data = mujoco.MjData(model)

    arm_joints = _joint_map(model, "arm_")
    steer_joints = _joint_map(model, "steer_")
    wheel_joints = _joint_map(model, "wheel_")

    arm_actuators = _actuator_map(model, "arm_")
    steer_actuators = _actuator_map(model, "steer_")
    wheel_actuators = _actuator_map(model, "wheel_")

    wheel_body_ids = _wheel_bodies(model, wheel_joints)
    wheel_geom_sets = _wheel_geometries(model, wheel_body_ids)

    _initialise_pose(model, data, start, heights, size)

    leveler = Leveler()

    renderer, writer = _make_renderer(model, video_path)

    next_frame_time = 0.0
    frame_interval = 1.0 / VIDEO_FPS

    tilt_samples: list[float] = []
    four_wheel_samples: list[bool] = []

    minimum_margin = math.inf
    maximum_slip = 0.0

    reached_goal = False
    fell_over = False

    filtered_loads = np.zeros(4, dtype=float)
    leg_targets = np.zeros(4, dtype=float)

    initial_cog = _mass_centre(model, data)
    initial_rotation = _rotation_matrix(data.qpos[3:7])
    cog_offset = (
        initial_rotation.T @ (initial_cog - data.qpos[:3])
    )[:2]

    total_steps = int(
        math.ceil(MAX_RUN_TIME_S / CONTROL_DT_S)
    )

    substeps = max(
        1,
        int(round(CONTROL_DT_S / model.opt.timestep)),
    )

    try:
        for step_index in range(total_steps):
            elapsed = float(data.time)

            roll, pitch, yaw = _orientation(model, data)
            roll_rate, pitch_rate = _body_rates(data)

            leg_heights = np.array(
                [
                    _leg_height_from_angle(
                        float(data.qpos[model.jnt_qposadr[joint]])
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

            driving = elapsed >= SETTLE_TIME_S

            if driving:
                vx, vy, wz, distance = _path_command(
                    np.asarray(data.qpos[:3]),
                    yaw,
                    goal,
                    speed,
                )

                if distance <= GOAL_TOLERANCE_M:
                    reached_goal = True
                    break
            else:
                vx = vy = wz = 0.0

            requested_heights = np.asarray(
                leveler.step(
                    CONTROL_DT_S,
                    roll,
                    pitch,
                    roll_rate,
                    pitch_rate,
                    leg_heights.copy(),
                    filtered_loads.copy(),
                    np.asarray(cog_offset).copy(),
                    driving,
                ),
                dtype=float,
            )

            if requested_heights.shape != (4,):
                raise ValueError(
                    "Leveler must return four leg heights"
                )

            if not np.all(np.isfinite(requested_heights)):
                raise ValueError(
                    "Leveler returned non-finite leg heights"
                )

            requested_heights = np.clip(
                requested_heights,
                MIN_LEG_HEIGHT_MM,
                MAX_LEG_HEIGHT_MM,
            )

            maximum_change = LEG_RATE_MMPS * CONTROL_DT_S

            leg_targets = np.clip(
                requested_heights,
                leg_heights - maximum_change,
                leg_heights + maximum_change,
            )

            arm_targets = np.array(
                [
                    _angle_from_leg_height(height)
                    for height in leg_targets
                ]
            )

            points = _contact_points(
                model,
                data,
                wheel_body_ids,
            )

            steer_angles, wheel_speeds = wheel_commands(
                vx,
                vy,
                wz,
                points,
            )

            steer_angles = np.asarray(
                steer_angles,
                dtype=float,
            )
            wheel_speeds = np.asarray(
                wheel_speeds,
                dtype=float,
            )

            if steer_angles.shape != (4,):
                raise ValueError(
                    "Steering must return four angles"
                )

            if wheel_speeds.shape != (4,):
                raise ValueError(
                    "Steering must return four wheel speeds"
                )

            if not np.all(np.isfinite(steer_angles)):
                raise ValueError(
                    "Steering returned non-finite angles"
                )

            if not np.all(np.isfinite(wheel_speeds)):
                raise ValueError(
                    "Steering returned non-finite wheel speeds"
                )

            if np.any(
                np.abs(steer_angles) > MAX_STEER_RAD + 1e-6
            ):
                raise ValueError(
                    "Steering command exceeds the 45-degree limit"
                )

            maximum_commanded_speed = float(
                np.max(np.abs(wheel_speeds))
            )

            if maximum_commanded_speed > MAX_WHEEL_SPEED_MPS:
                wheel_speeds *= (
                    MAX_WHEEL_SPEED_MPS / maximum_commanded_speed
                )

            wheel_targets = wheel_speeds / WHEEL_RADIUS_M

            _apply_controls(
                model,
                data,
                arm_actuators,
                steer_actuators,
                wheel_actuators,
                arm_targets,
                steer_angles,
                wheel_targets,
            )

            for _ in range(substeps):
                mujoco.mj_step(model, data)

                if not np.all(np.isfinite(data.qpos)):
                    fell_over = True
                    break

                if renderer is not None:
                    if data.time >= next_frame_time:
                        _capture_frame(
                            renderer,
                            writer,
                            data,
                        )
                        next_frame_time += frame_interval

            if fell_over:
                break

            roll, pitch, yaw = _orientation(model, data)

            tilt_deg = math.degrees(
                math.acos(
                    float(
                        np.clip(
                            math.cos(roll) * math.cos(pitch),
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

            if data.time >= SETTLE_TIME_S:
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

                wheel_positions_world = np.asarray(
                    data.xpos[wheel_body_ids]
                ).copy()

                wheel_positions_world[:, 2] -= WHEEL_RADIUS_M

                cog = _mass_centre(model, data)

                margin = _support_margin(
                    wheel_positions_world,
                    loads,
                    cog[:2],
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
                )

                maximum_slip = max(
                    maximum_slip,
                    slip,
                )

            if fell_over:
                break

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
        "fell_over": bool(fell_over),
        "checks": checks,
        "passed": all(checks.values()),
    }

    return result

def _parse_seeds(value: str) -> list[int]:
    """Parse comma-separated seeds or a seed count."""
    if "," in value:
        seeds = [int(item.strip()) for item in value.split(",")]
    else:
        count = int(value)
        if count <= 0:
            raise argparse.ArgumentTypeError(
                "Seed count must be positive"
            )
        seeds = list(range(count))

    if not seeds or any(seed < 0 for seed in seeds):
        raise argparse.ArgumentTypeError(
            "Seeds must be non-negative integers"
        )

    return seeds

def _video_filename(
    path: str,
    name: str,
    seed: int,
    multiple: bool,
) -> str:
    """Create a unique video filename for each test."""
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
    """Run requested acceptance tests and report failures."""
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
        help="Payload mass in kg (default: 50)",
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
        help="Commanded travel speed in m/s",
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
            status = "PASS" if result["passed"] else "FAIL"

            if "error" in result:
                print(
                    f"{status} {result['terrain']} "
                    f"seed={result['seed']}: {result['error']}"
                )
                continue

            print(
                f"{status} {result['terrain']} "
                f"seed={result['seed']} "
                f"goal={result['reached_goal']} "
                f"time={result['time_s']:.1f}s "
                f"tilt_max={result['max_tilt_deg']:.2f}deg "
                f"tilt_mean={result['mean_tilt_deg']:.2f}deg "
                f"four_wheel={result['four_wheel_loaded_share']:.1%} "
                f"margin={result['min_tipping_margin_m']:.3f}m "
                f"slip={result['max_slip']:.2f} "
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
