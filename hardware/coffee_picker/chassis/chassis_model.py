"""MuJoCo model of the four-wheel, independently suspended terrain chassis."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


ARM_LENGTH = 0.350
ARM_LIMIT_DEG = 36.9
WHEEL_RADIUS = 0.205
WHEEL_HALF_WIDTH = 0.055
WHEEL_OFFSET_X = 0.060
WHEEL_OFFSET_Z = -0.265
FRONT_PIVOT_X = 0.030
REAR_PIVOT_X = -0.030
PIVOT_Y = 0.340
UPPER_PIVOT_Z = 0.110

STATIC_HEIGHT_MIN = -0.174
STATIC_HEIGHT_MAX = 0.126
WHEEL_RATE = 8200.0
DAMPING_RATIO = 0.6

STEER_LIMIT_DEG = 45.0
STEER_KP = 3000.0
STEER_KV = 150.0
STEER_TORQUE_LIMIT = 60.0

DRIVE_TORQUE_LIMIT = 160.0
DRIVE_SPEED_LIMIT = 0.83 / WHEEL_RADIUS
DRIVE_KV = 100.0

CHASSIS_MASS = 180.0
PAYLOAD_LIMIT = 50.0

GRAVITY = 9.81
TIMESTEP = 0.001

LEG_ORDER = ("FL", "FR", "RL", "RR")

# Mass budget: 100 kg frame/equipment, 4 x 20 kg corner modules.
FRAME_MASS = 60.0
BATTERY_MASS = 20.0
ELECTRONICS_MASS = 10.0
DECK_MASS = 10.0

ARM_MASS = 5.0
UPPER_ARM_MASS = 1.0
HOUSING_MASS = 2.0
STEER_MASS = 4.0
WHEEL_MASS = 8.0

# Cylindrical tyres provide a consistent rolling radius on height fields.
TYRE_GEOM = "cylinder"

CORNER_SIGNS = {
    "FL": (1, 1),
    "FR": (1, -1),
    "RL": (-1, 1),
    "RR": (-1, -1),
}


def _vec(*values: float) -> str:
    return " ".join(f"{float(value):.10g}" for value in values)


def _add(parent: ET.Element, tag: str, **attributes: object) -> ET.Element:
    return ET.SubElement(
        parent,
        tag,
        {key: str(value) for key, value in attributes.items()},
    )


def _box(
    parent: ET.Element,
    name: str,
    pos: tuple[float, float, float],
    half_size: tuple[float, float, float],
    mass: float,
    collision: bool = True,
) -> None:
    _add(
        parent,
        "geom",
        name=name,
        type="box",
        pos=_vec(*pos),
        size=_vec(*half_size),
        mass=mass,
        contype=int(collision),
        conaffinity=int(collision),
        rgba="0.35 0.40 0.45 1",
    )


def _inertial(
    parent: ET.Element,
    mass: float,
    pos: tuple[float, float, float],
    diagonal: tuple[float, float, float],
) -> None:
    _add(
        parent,
        "inertial",
        pos=_vec(*pos),
        mass=f"{mass:.10g}",
        diaginertia=_vec(*diagonal),
    )


def _height_to_q(height: float) -> float:
    if not STATIC_HEIGHT_MIN <= height <= STATIC_HEIGHT_MAX:
        raise ValueError(
            f"Static wheel height must be within "
            f"[{STATIC_HEIGHT_MIN}, {STATIC_HEIGHT_MAX}] m"
        )
    return math.asin(height / ARM_LENGTH)


def _height_values(heights: object) -> np.ndarray:
    if heights is None:
        values = np.zeros(4, dtype=float)
    elif isinstance(heights, dict):
        if set(heights) != set(LEG_ORDER):
            raise ValueError("Height mapping must contain FL, FR, RL, RR")
        values = np.array(
            [heights[name] for name in LEG_ORDER],
            dtype=float,
        )
    else:
        values = np.asarray(heights, dtype=float)
        if values.shape == ():
            values = np.full(4, float(values))
        if values.shape != (4,):
            raise ValueError("heights must be a scalar or four values")

    if not np.all(np.isfinite(values)):
        raise ValueError("Wheel heights must be finite")

    if np.any(values < STATIC_HEIGHT_MIN) or np.any(
        values > STATIC_HEIGHT_MAX
    ):
        raise ValueError("Static wheel height exceeds active travel")

    return values


def _body_size(size: object) -> tuple[float, float, float]:
    if size is None:
        return (0.600, 0.300, 0.359)

    values = np.asarray(size, dtype=float)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError("size must contain three finite dimensions in metres")
    if np.any(values <= 0):
        raise ValueError("Body dimensions must be positive")

    return tuple(float(value) for value in values)


def _corner(
    world_body: ET.Element,
    equality: ET.Element,
    actuators: ET.Element,
    sensors: ET.Element,
    name: str,
    height: float,
    friction: float,
) -> None:
    x_sign, y_sign = CORNER_SIGNS[name]
    pivot_x = FRONT_PIVOT_X if x_sign > 0 else REAR_PIVOT_X

    # Positive q raises the wheel for both front and rear corners.
    arm_axis_y = -float(x_sign)
    arm_direction = float(x_sign)

    arm = _add(
        world_body,
        "body",
        name=f"{name}_lower_arm",
        pos=_vec(pivot_x, y_sign * PIVOT_Y, 0),
    )

    _add(
        arm,
        "joint",
        name=f"{name}_arm",
        type="hinge",
        axis=_vec(0, arm_axis_y, 0),
        limited="true",
        range=_vec(-ARM_LIMIT_DEG, ARM_LIMIT_DEG),
        damping="0",
        armature="0.05",
    )

    _box(
        arm,
        f"{name}_arm_geom",
        (arm_direction * ARM_LENGTH / 2, 0, 0),
        (ARM_LENGTH / 2, 0.045, 0.020),
        ARM_MASS,
        collision=False,
    )

    # The upper parallelogram member is represented by its moving mass.
    # The equality-constrained second hinge maintains upright housing.
    housing = _add(
        arm,
        "body",
        name=f"{name}_housing",
        pos=_vec(arm_direction * ARM_LENGTH, 0, 0),
    )

    _add(
        housing,
        "joint",
        name=f"{name}_upright",
        type="hinge",
        axis=_vec(0, arm_axis_y, 0),
        limited="false",
        damping="0",
        armature="0.001",
    )

    _add(
        equality,
        "joint",
        name=f"{name}_parallelogram",
        joint1=f"{name}_arm",
        joint2=f"{name}_upright",
        polycoef="0 -1 0 0 0",
        solref="0.002 1",
    )

    _inertial(
        housing,
        HOUSING_MASS + UPPER_ARM_MASS,
        (-arm_direction * 0.030, 0, 0.045),
        (0.025, 0.035, 0.025),
    )

    _box(
        housing,
        f"{name}_housing_geom",
        (WHEEL_OFFSET_X, 0, 0.045),
        (0.035, 0.035, 0.075),
        0.0,
        collision=False,
    )

    _add(
        housing,
        "site",
        name=f"{name}_upper_outer",
        pos=_vec(0, 0, UPPER_PIVOT_Z),
        size="0.005",
    )

    steer = _add(
        housing,
        "body",
        name=f"{name}_steer",
        pos=_vec(WHEEL_OFFSET_X, 0, WHEEL_OFFSET_Z),
    )

    _add(
        steer,
        "joint",
        name=f"{name}_steering",
        type="hinge",
        axis="0 0 1",
        limited="true",
        range=_vec(-STEER_LIMIT_DEG, STEER_LIMIT_DEG),
        damping="5",
        armature="0.02",
    )

    _inertial(
        steer,
        STEER_MASS,
        (0, -y_sign * 0.075, 0.080),
        (0.045, 0.045, 0.035),
    )

    wheel = _add(steer, "body", name=f"{name}_wheel")

    _add(
        wheel,
        "joint",
        name=f"{name}_spin",
        type="hinge",
        axis="0 1 0",
        limited="false",
        damping="0.5",
        armature="0.03",
    )

    _add(
        wheel,
        "geom",
        name=f"{name}_tyre",
        type=TYRE_GEOM,
        size=_vec(WHEEL_RADIUS, WHEEL_HALF_WIDTH),
        euler="90 0 0",
        mass=WHEEL_MASS,
        friction=_vec(friction, 0.01, 0.001),
        condim="4",
        solref="0.01 1",
        solimp="0.9 0.95 0.001",
        rgba="0.12 0.12 0.12 1",
    )

    _add(
        wheel,
        "site",
        name=f"{name}_contact",
        pos=_vec(0, 0, -WHEEL_RADIUS),
        size="0.015",
        rgba="1 0.4 0.1 1",
    )

    # d(z_wheel)/dq = L*cos(q); the actuator gain is converted
    # from wheel rate to angular stiffness at the static set point.
    q0 = _height_to_q(height)
    effective_radius = ARM_LENGTH * math.cos(q0)
    stiffness = WHEEL_RATE * effective_radius**2

    sprung_corner_mass = (
        FRAME_MASS
        + BATTERY_MASS
        + ELECTRONICS_MASS
        + DECK_MASS
    ) / 4

    damping = 2 * DAMPING_RATIO * math.sqrt(
        stiffness * sprung_corner_mass * effective_radius**2
    )

    _add(
        actuators,
        "general",
        name=f"{name}_spring",
        joint=f"{name}_arm",
        gaintype="fixed",
        gainprm=_vec(stiffness, 0, 0),
        biastype="affine",
        biasprm=_vec(0, -stiffness, -damping),
        ctrllimited="true",
        ctrlrange=_vec(
            -math.radians(ARM_LIMIT_DEG),
            math.radians(ARM_LIMIT_DEG),
        ),
    )

    _add(
        actuators,
        "position",
        name=f"{name}_steer_servo",
        joint=f"{name}_steering",
        kp=STEER_KP,
        kv=STEER_KV,
        ctrllimited="true",
        ctrlrange=_vec(
            -math.radians(STEER_LIMIT_DEG),
            math.radians(STEER_LIMIT_DEG),
        ),
        forcelimited="true",
        forcerange=_vec(
            -STEER_TORQUE_LIMIT,
            STEER_TORQUE_LIMIT,
        ),
    )

    _add(
        actuators,
        "velocity",
        name=f"{name}_drive",
        joint=f"{name}_spin",
        kv=DRIVE_KV,
        ctrllimited="true",
        ctrlrange=_vec(-DRIVE_SPEED_LIMIT, DRIVE_SPEED_LIMIT),
        forcelimited="true",
        forcerange=_vec(
            -DRIVE_TORQUE_LIMIT,
            DRIVE_TORQUE_LIMIT,
        ),
    )

    for joint_name in ("arm", "upright", "steering", "spin"):
        _add(
            sensors,
            "jointpos",
            name=f"{name}_{joint_name}_position",
            joint=f"{name}_{joint_name}"
            if joint_name != "upright"
            else f"{name}_upright",
        )

    _add(
        sensors,
        "touch",
        name=f"{name}_contact_force",
        site=f"{name}_contact",
    )


def build_xml(
    heights=None,
    size=None,
    payload_kg=0.0,
    friction=0.8,
) -> str:
    """Build a four-wheel MJCF chassis; cylindrical tyres roll consistently on height fields."""
    heights_array = _height_values(heights)
    dimensions = _body_size(size)

    payload_kg = float(payload_kg)
    friction = float(friction)

    if not math.isfinite(payload_kg) or not 0 <= payload_kg <= PAYLOAD_LIMIT:
        raise ValueError("payload_kg must be between 0 and 50")
    if not math.isfinite(friction) or friction <= 0:
        raise ValueError("friction must be finite and positive")

    root = ET.Element("mujoco", model="terrain_chassis")

    _add(root, "compiler", angle="degree", autolimits="true")
    _add(
        root,
        "option",
        timestep=TIMESTEP,
        gravity="0 0 -9.81",
        integrator="implicitfast",
        iterations="100",
        solver="Newton",
    )

    defaults = _add(root, "default")
    _add(defaults, "joint", solreflimit="0.005 1")
    _add(defaults, "geom", density="0")

    world = _add(root, "worldbody")

    _add(
        world,
        "geom",
        name="ground",
        type="plane",
        size="20 20 0.1",
        friction=_vec(friction, 0.01, 0.001),
        rgba="0.55 0.60 0.50 1",
    )

    # The initial body height follows the requested static wheel position.
    # With asymmetric heights, use the average as an initial estimate.
    body_z = WHEEL_RADIUS + WHEEL_OFFSET_Z
    body_z -= float(np.mean(heights_array))

    body = _add(
        world,
        "body",
        name="chassis",
        pos=_vec(0, 0, body_z),
    )

    _add(body, "freejoint", name="chassis_free")

    # Central tunnel, two battery pods, rear electronics and payload deck.
    _box(
        body,
        "central_frame",
        (0, 0, -0.015),
        (0.300, 0.125, 0.150),
        FRAME_MASS,
    )

    for side in (-1, 1):
        _box(
            body,
            f"battery_{'left' if side > 0 else 'right'}",
            (0, side * 0.2175, -0.1095),
            (0.150, 0.0625, 0.0845),
            BATTERY_MASS / 2,
        )

    _box(
        body,
        "electronics",
        (-0.2125, 0, -0.1125),
        (0.0775, 0.120, 0.0725),
        ELECTRONICS_MASS,
    )

    _box(
        body,
        "payload_deck",
        (0, 0, 0.165),
        (0.280, 0.150, 0.010),
        DECK_MASS,
    )

    if payload_kg:
        _box(
            body,
            "payload",
            (0, 0, 0.200),
            (0.250, 0.130, 0.025),
            payload_kg,
        )

    _add(
        body,
        "site",
        name="body_imu",
        pos="0 0 0",
        size="0.01",
    )

    equality = _add(root, "equality")
    actuators = _add(root, "actuator")
    sensors = _add(root, "sensor")

    _add(
        sensors,
        "framequat",
        name="body_quaternion",
        objtype="body",
        objname="chassis",
    )
    _add(
        sensors,
        "gyro",
        name="body_gyro",
        site="body_imu",
    )

    for name, height in zip(LEG_ORDER, heights_array):
        _corner(
            body,
            equality,
            actuators,
            sensors,
            name,
            float(height),
            friction,
        )

    return ET.tostring(root, encoding="unicode")


def _set_controls(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    height: float,
) -> None:
    q = _height_to_q(height)

    for name in LEG_ORDER:
        spring_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"{name}_spring",
        )
        steer_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"{name}_steer_servo",
        )
        drive_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"{name}_drive",
        )

        data.ctrl[spring_id] = q
        data.ctrl[steer_id] = 0.0
        data.ctrl[drive_id] = 0.0


def _initialize_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    height: float,
) -> None:
    q = _height_to_q(height)

    free_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "chassis_free",
    )
    free_address = model.jnt_qposadr[free_id]

    data.qpos[free_address + 2] = (
        WHEEL_RADIUS - WHEEL_OFFSET_Z - height
    )

    for name in LEG_ORDER:
        for joint_name, angle in (
            (f"{name}_arm", q),
            (f"{name}_upright", -q),
        ):
            joint_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_name,
            )
            data.qpos[model.jnt_qposadr[joint_id]] = angle

    mujoco.mj_forward(model, data)


def _wheel_loads(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> dict[str, float]:
    loads = {name: 0.0 for name in LEG_ORDER}
    force = np.zeros(6)

    wheel_ids = {
        name: mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            f"{name}_wheel",
        )
        for name in LEG_ORDER
    }

    for index in range(data.ncon):
        contact = data.contact[index]
        mujoco.mj_contactForce(model, data, index, force)

        geom1_body = int(model.geom_bodyid[contact.geom1])
        geom2_body = int(model.geom_bodyid[contact.geom2])

        for name, wheel_body in wheel_ids.items():
            if geom1_body != wheel_body and geom2_body != wheel_body:
                continue

            rotation = np.asarray(contact.frame).reshape(3, 3)
            world_force = rotation.T @ force[:3]

            if geom1_body == wheel_body:
                world_force = -world_force

            loads[name] += max(0.0, float(world_force[2]))

    return loads


def _tilt_degrees(quaternion: np.ndarray) -> float:
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quaternion)
    matrix = rotation.reshape(3, 3)

    return math.degrees(
        math.acos(float(np.clip(matrix[2, 2], -1.0, 1.0)))
    )


def _stand_test(height: float, label: str) -> None:
    model = mujoco.MjModel.from_xml_string(
        build_xml(heights=height)
    )
    data = mujoco.MjData(model)

    _initialize_pose(model, data, height)
    _set_controls(model, data, height)

    for _ in range(round(3.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)

    body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "chassis",
    )

    body_height = float(data.xpos[body_id, 2])
    tilt = _tilt_degrees(data.xquat[body_id])
    loads = _wheel_loads(model, data)

    free_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "chassis_free",
    )
    velocity_address = model.jnt_dofadr[free_id]
    linear_speed = float(
        np.linalg.norm(
            data.qvel[velocity_address : velocity_address + 3]
        )
    )
    angular_speed = float(
        np.linalg.norm(
            data.qvel[velocity_address + 3 : velocity_address + 6]
        )
    )

    print(f"{label}:")
    print(f"  Body height: {body_height:.4f} m")
    print(f"  Tilt: {tilt:.3f} deg")
    print(f"  Linear speed: {linear_speed:.5f} m/s")
    print(f"  Angular speed: {angular_speed:.5f} rad/s")
    for name in LEG_ORDER:
        print(f"  {name} wheel load: {loads[name]:.1f} N")

    assert np.isfinite(data.qpos).all(), "Non-finite configuration"
    assert np.isfinite(data.qvel).all(), "Non-finite velocity"
    assert body_height > 0.20, "Chassis collapsed"
    assert tilt < 2.0, "Excessive standing tilt"
    assert linear_speed < 0.02, "Chassis is moving"
    assert angular_speed < 0.02, "Chassis is rotating"
    assert all(load > 10.0 for load in loads.values()), (
        "One or more wheels are unloaded"
    )


if __name__ == "__main__":
    _stand_test(STATIC_HEIGHT_MAX, "Lowest ride height")
    _stand_test(STATIC_HEIGHT_MIN, "Highest ride height")
