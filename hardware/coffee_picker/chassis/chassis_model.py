"""MuJoCo model of the four-wheel, independently suspended terrain chassis."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

if __package__:
    from .stability import (
        BODY_ITEMS, CORNER_MASSES, PAYLOAD_POSITION,
        centre_of_gravity, leg_mass_items, mass_table, rotation_y, wheel_positions,
    )
else:
    from stability import (
        BODY_ITEMS, CORNER_MASSES, PAYLOAD_POSITION,
        centre_of_gravity, leg_mass_items, mass_table, rotation_y, wheel_positions,
    )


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
WHEEL_RATE = 8230.0
# Linearisation at the 205 mm installed length and 120 mm crank.
CRANK_M = 0.120
SHOCK_PRELOAD_TORQUE_NM = 70000.0 * (0.220 - 0.205) * CRANK_M
SLIDER_FORCE_LIMIT_N = 5500.0
DAMPING_RATIO = 0.6

STEER_LIMIT_DEG = 45.0
STEER_KP = 800.0
STEER_KV = 35.0
STEER_TORQUE_LIMIT = 60.0

DRIVE_TORQUE_LIMIT = 160.0
DRIVE_SPEED_LIMIT = 0.83 / WHEEL_RADIUS
DRIVE_KV = 300.0

CHASSIS_MASS = (
    sum(m for _, m, _ in BODY_ITEMS) + 4 * sum(CORNER_MASSES.values())
)
PAYLOAD_LIMIT = 50.0

GRAVITY = 9.81
TIMESTEP = 0.001

LEG_ORDER = ("FL", "FR", "RL", "RR")

SPRUNG_CORNER_ITEMS = ("coilover", "slider_rail", "linear_actuator")
SPRUNG_MASS = sum(m for _, m, _ in BODY_ITEMS) + 4 * sum(
    CORNER_MASSES[k] for k in SPRUNG_CORNER_ITEMS
)

TYRE_GEOM = "cylinder"

CONTACT_SOLREF = "0.025 1"
CONTACT_SOLIMP = "0.90 0.95 0.002"
CONTACT_MARGIN = 0.001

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


def _mass_proxy(parent, name, mass, pos, half_size=None):
    # Inertia only: no rendered or collidable geometry. Use the existing
    # box dimensions where available; other items are compact mass lumps.
    _add(
        parent, "geom", name=f"mass_{name}",
        type="sphere" if half_size is None else "box",
        size="0.025" if half_size is None else _vec(*half_size),
        pos=_vec(*pos), mass=mass,
        contype="0", conaffinity="0", rgba="0 0 0 0", group="5",
    )


def _height_to_q(height: float) -> float:
    if not STATIC_HEIGHT_MIN <= height <= STATIC_HEIGHT_MAX:
        raise ValueError(
            f"Static wheel height must be within "
            f"[{STATIC_HEIGHT_MIN}, {STATIC_HEIGHT_MAX}] m"
        )
    return math.asin(height / ARM_LENGTH)


def _leg_height_values(leg_heights: object) -> np.ndarray:
    if leg_heights is None:
        values = np.zeros(4, dtype=float)
    elif isinstance(leg_heights, dict):
        if set(leg_heights) != set(LEG_ORDER):
            raise ValueError(
                "leg_heights mapping must contain FL, FR, RL, RR"
            )
        values = np.array(
            [leg_heights[name] for name in LEG_ORDER],
            dtype=float,
        )
    else:
        values = np.asarray(leg_heights, dtype=float)
        if values.shape == ():
            values = np.full(4, float(values))
        if values.shape != (4,):
            raise ValueError(
                "leg_heights must be a scalar or four values"
            )

    if not np.all(np.isfinite(values)):
        raise ValueError("Leg heights must be finite")

    if np.any(values < STATIC_HEIGHT_MIN) or np.any(
        values > STATIC_HEIGHT_MAX
    ):
        raise ValueError("Static leg height exceeds active travel")

    return values


def _terrain_data(
    heights: object,
    size: object,
) -> tuple[np.ndarray | None, float, float]:
    """Validate terrain elevations in metres and horizontal dimensions."""
    if heights is None:
        if size is not None:
            raise ValueError("size must be None when heights is None")
        return None, 0.0, 0.0

    grid = np.asarray(heights, dtype=float)

    if grid.ndim != 2 or min(grid.shape) < 2:
        raise ValueError(
            "heights must be a 2D grid with at least 2 rows and columns"
        )

    if not np.all(np.isfinite(grid)):
        raise ValueError("Height field must contain finite values")

    if size is None:
        raise ValueError("size is required when heights are supplied")

    dimensions = np.asarray(size, dtype=float)

    if dimensions.shape == (2,):
        length, width = dimensions
    elif dimensions.shape == (4,):
        length, width = 2.0 * dimensions[:2]
    else:
        raise ValueError(
            "size must contain two horizontal dimensions "
            "or four MuJoCo-style height-field dimensions"
        )

    if (
        not np.all(np.isfinite(dimensions))
        or length <= 0
        or width <= 0
    ):
        raise ValueError("Terrain dimensions must be finite and positive")

    return grid, float(length), float(width)


def _add_terrain(
    asset: ET.Element,
    world: ET.Element,
    heights: np.ndarray,
    length: float,
    width: float,
    friction: float,
) -> None:
    """Use an exact plane for affine surfaces and a height field otherwise."""
    minimum = float(np.min(heights))
    maximum = float(np.max(heights))
    elevation_range = maximum - minimum

    dx = heights[0, -1] - heights[0, 0]
    dy = heights[-1, 0] - heights[0, 0]
    plane = (
        heights[0, 0] + np.linspace(0, dx, heights.shape[1])
        + np.linspace(0, dy, heights.shape[0])[:, None]
    )
    if np.allclose(heights, plane, rtol=0, atol=1e-12):
        _add(
            world,
            "geom",
            name="ground",
            type="plane",
            pos=_vec(0, 0, heights[0, 0] + (dx + dy) / 2),
            zaxis=_vec(-dx / length, -dy / width, 1),
            size="20 20 0.1",
            friction=_vec(friction, 0.01, 0.001),
            condim="4",
            solref=CONTACT_SOLREF,
            solimp=CONTACT_SOLIMP,
        )
        return

    normalized = (heights - minimum) / elevation_range

    # MuJoCo height-field XML elevation rows run opposite to model rows.
    elevation = np.flipud(normalized).ravel()

    _add(
        asset,
        "hfield",
        name="terrain_hfield",
        nrow=heights.shape[0],
        ncol=heights.shape[1],
        size=_vec(
            length / 2,
            width / 2,
            elevation_range,
            max(0.01, elevation_range * 0.1),
        ),
        elevation=_vec(*elevation),
    )

    _add(
        world,
        "geom",
        name="terrain",
        type="hfield",
        hfield="terrain_hfield",
        pos=_vec(0, 0, minimum),
        friction=_vec(friction, 0.01, 0.001),
        condim="4",
        solref=CONTACT_SOLREF,
        solimp=CONTACT_SOLIMP,
    )


def _corner(
    world_body: ET.Element,
    equality: ET.Element,
    actuators: ET.Element,
    sensors: ET.Element,
    name: str,
    height: float,
    friction: float,
    payload_kg: float,
) -> None:
    x_sign, y_sign = CORNER_SIGNS[name]

    pivot_x = FRONT_PIVOT_X if x_sign > 0 else REAR_PIVOT_X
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
        damping="0.5",
        armature="0.05",
        stiffness="0",
    )

    _box(
        arm,
        f"{name}_arm_geom",
        (arm_direction * ARM_LENGTH / 2, 0, 0),
        (ARM_LENGTH / 2, 0.045, 0.020),
        CORNER_MASSES["lower_arm"],
        collision=False,
    )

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
        damping="0.5",
        armature="0.01",
    )

    _add(
        equality,
        "joint",
        name=f"{name}_parallelogram",
        joint1=f"{name}_arm",
        joint2=f"{name}_upright",
        polycoef="0 -1 0 0 0",
        solref="0.01 1",
    )

    _box(
        housing,
        f"{name}_housing_geom",
        (x_sign * WHEEL_OFFSET_X, 0, 0.045),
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
        pos=_vec(x_sign * WHEEL_OFFSET_X, 0, WHEEL_OFFSET_Z),
    )

    _add(
        steer,
        "joint",
        name=f"{name}_steering",
        type="hinge",
        axis="0 0 1",
        limited="true",
        range=_vec(-STEER_LIMIT_DEG, STEER_LIMIT_DEG),
        damping="3",
        armature="0.05",
    )

    wheel = _add(
        steer,
        "body",
        name=f"{name}_wheel",
    )

    _add(
        wheel,
        "joint",
        name=f"{name}_spin",
        type="hinge",
        axis="0 1 0",
        limited="false",
        damping="1.0",
        armature="0.05",
    )

    _add(
        wheel,
        "geom",
        name=f"{name}_tyre",
        type=TYRE_GEOM,
        size=_vec(WHEEL_RADIUS, WHEEL_HALF_WIDTH),
        euler="90 0 0",
        mass=CORNER_MASSES["wheel_tyre"],
        friction=_vec(friction, 0.01, 0.001),
        condim="4",
        solref=CONTACT_SOLREF,
        solimp=CONTACT_SOLIMP,
        margin=CONTACT_MARGIN,
        rgba="0.12 0.12 0.12 1",
    )

    _add(
        wheel,
        "site",
        name=f"{name}_contact",
        pos=_vec(0, 0, -WHEEL_RADIUS),
        size="0.015",
    )

    q0 = _height_to_q(height)
    pivot = np.array([pivot_x, y_sign * PIVOT_Y, 0.0])
    arm_rotation = rotation_y(arm_axis_y * q0)
    outer = pivot + arm_rotation @ np.array(
        [arm_direction * ARM_LENGTH, 0, 0]
    )
    hub = outer + np.array([x_sign * WHEEL_OFFSET_X, 0, WHEEL_OFFSET_Z])

    # The model has no independent upper-arm/slider/coilover bodies.
    # Match their mass centroids in the selected static configuration.
    for item in leg_mass_items(LEG_ORDER.index(name), q0):
        key = item.name[len(name) + 1:]
        if key in ("lower_arm", "wheel_tyre"):
            continue
        if key in ("upper_arm", "torque_shaft_lever"):
            parent = arm
            pos = arm_rotation.T @ (item.position - pivot)
        elif key in ("housing", "steering_motor_gear"):
            parent, pos = housing, item.position - outer
        elif key in ("fork", "drive_motor_brake"):
            parent, pos = steer, item.position - hub
        else:
            assert key in SPRUNG_CORNER_ITEMS
            parent, pos = world_body, item.position
        half_size = (
            (ARM_LENGTH / 2, 0.045, 0.020) if key == "upper_arm" else None
        )
        _mass_proxy(parent, item.name, item.mass, pos, half_size)

    effective_radius = ARM_LENGTH * math.cos(q0)
    stiffness = WHEEL_RATE * effective_radius**2

    sprung_corner_mass = (SPRUNG_MASS + payload_kg) / 4.0

    rotational_inertia = (
        sprung_corner_mass * effective_radius**2
    )

    damping = (
        2.0
        * DAMPING_RATIO
        * math.sqrt(stiffness * rotational_inertia)
    )

    _add(
        actuators,
        "general",
        name=f"{name}_spring",
        joint=f"{name}_arm",
        gaintype="fixed",
        gainprm=_vec(stiffness, 0, 0),
        biastype="affine",
        biasprm=_vec(-SHOCK_PRELOAD_TORQUE_NM, -stiffness, -damping),
        ctrllimited="true",
        ctrlrange=_vec(
            -math.radians(ARM_LIMIT_DEG),
            math.radians(ARM_LIMIT_DEG),
        ),
        forcelimited="true",
        forcerange=_vec(-SLIDER_FORCE_LIMIT_N * CRANK_M, 0.0),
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
        ctrlrange=_vec(
            -DRIVE_SPEED_LIMIT,
            DRIVE_SPEED_LIMIT,
        ),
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
            joint=f"{name}_{joint_name}",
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
    *,
    leg_heights=None,
) -> str:
    """Build chassis MJCF with native height-field terrain and independent leg setpoints."""
    terrain, terrain_length, terrain_width = _terrain_data(
        heights,
        size,
    )
    leg_values = _leg_height_values(leg_heights)

    payload_kg = float(payload_kg)
    friction = float(friction)

    if (
        not math.isfinite(payload_kg)
        or not 0 <= payload_kg <= PAYLOAD_LIMIT
    ):
        raise ValueError("payload_kg must be between 0 and 50")

    if not math.isfinite(friction) or friction <= 0:
        raise ValueError("friction must be finite and positive")

    root = ET.Element("mujoco", model="terrain_chassis")

    _add(
        root,
        "compiler",
        angle="degree",
        autolimits="true",
    )

    _add(
        root,
        "option",
        timestep=TIMESTEP,
        gravity="0 0 -9.81",
        integrator="implicitfast",
        cone="elliptic",
        impratio=10,
        iterations="100",
        ls_iterations="50",
        solver="Newton",
        tolerance="1e-10",
    )

    defaults = _add(root, "default")

    _add(
        defaults,
        "joint",
        solreflimit="0.01 1",
    )

    _add(
        defaults,
        "geom",
        density="0",
        solref=CONTACT_SOLREF,
        solimp=CONTACT_SOLIMP,
    )

    asset = _add(root, "asset")
    world = _add(root, "worldbody")

    if terrain is None:
        _add(
            world,
            "geom",
            name="ground",
            type="plane",
            size="20 20 0.1",
            friction=_vec(friction, 0.01, 0.001),
            condim="4",
            solref=CONTACT_SOLREF,
            solimp=CONTACT_SOLIMP,
        )
        ground_max = 0.0
    else:
        _add_terrain(
            asset,
            world,
            terrain,
            terrain_length,
            terrain_width,
            friction,
        )
        ground_max = float(np.max(terrain))

    # The model's initial pose clears the highest terrain elevation.
    # External simulation initializers must additionally sample the
    # terrain beneath all four wheel footprints.
    body_z = (
        ground_max
        + WHEEL_RADIUS
        - WHEEL_OFFSET_Z
        - float(np.mean(leg_values))
    )

    body = _add(
        world,
        "body",
        name="chassis",
        pos=_vec(0, 0, body_z),
    )

    _add(
        body,
        "freejoint",
        name="chassis_free",
    )

    _box(
        body,
        "central_frame",
        (0, 0, -0.015),
        (0.300, 0.125, 0.150),
        0.0,
    )

    for side in (-1, 1):
        _box(
            body,
            f"battery_{'left' if side > 0 else 'right'}",
            (0, side * 0.2175, -0.1095),
            (0.150, 0.0625, 0.0845),
            0.0,
        )

    _box(
        body,
        "electronics",
        (-0.2125, 0, -0.1125),
        (0.0775, 0.120, 0.0725),
        0.0,
    )

    _box(
        body,
        "payload_deck",
        (0, 0, 0.165),
        (0.280, 0.150, 0.010),
        0.0,
    )

    if payload_kg > 0:
        _box(
            body,
            "payload",
            (0, 0, 0.200),
            (0.250, 0.130, 0.025),
            0.0,
        )
        _mass_proxy(
            body, "payload", payload_kg,
            PAYLOAD_POSITION, (0.250, 0.130, 0.025),
        )

    for name, mass, position in BODY_ITEMS:
        geom_name = "central_frame" if name == "tunnel_frame" else name
        geom = body.find(f"./geom[@name='{geom_name}']")
        half_size = (
            tuple(map(float, geom.attrib["size"].split()))
            if geom is not None else None
        )
        _mass_proxy(body, name, mass, position, half_size)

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

    for name, height in zip(LEG_ORDER, leg_values):
        _corner(
            body,
            equality,
            actuators,
            sensors,
            name,
            float(height),
            friction,
            payload_kg,
        )

    return ET.tostring(root, encoding="unicode")


def _set_controls(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    heights: object,
) -> None:
    values = _leg_height_values(heights)

    for name, height in zip(LEG_ORDER, values):
        q = _height_to_q(float(height))

        for actuator_name, control in (
            (f"{name}_spring", q),
            (f"{name}_steer_servo", 0.0),
            (f"{name}_drive", 0.0),
        ):
            actuator_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                actuator_name,
            )
            data.ctrl[actuator_id] = control


def _initialize_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    heights: object,
    ground_height: float = 0.0,
) -> None:
    values = _leg_height_values(heights)

    free_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "chassis_free",
    )
    free_address = model.jnt_qposadr[free_id]

    data.qpos[free_address + 2] = (
        WHEEL_RADIUS
        - WHEEL_OFFSET_Z
        - float(np.mean(values))
        + ground_height
    )

    for name, height in zip(LEG_ORDER, values):
        q = _height_to_q(float(height))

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
        build_xml(leg_heights=height)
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
            data.qvel[velocity_address:velocity_address + 3]
        )
    )
    angular_speed = float(
        np.linalg.norm(
            data.qvel[velocity_address + 3:velocity_address + 6]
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


def _terrain_self_check() -> None:
    """Verify a level plane, an inclined plane and a non-planar height field."""
    rows, columns = 5, 5

    x = np.linspace(-0.2, 0.2, columns)
    y = np.linspace(-0.2, 0.2, rows)

    slope = np.array([
        [0.10 * xx + 0.05 * yy for xx in x]
        for yy in y
    ])

    flat = np.zeros((rows, columns), dtype=float)

    flat_model = mujoco.MjModel.from_xml_string(
        build_xml(
            heights=flat,
            size=(0.4, 0.4),
        )
    )

    flat_id = mujoco.mj_name2id(
        flat_model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "ground",
    )

    assert flat_id >= 0
    assert flat_model.geom_type[flat_id] == mujoco.mjtGeom.mjGEOM_PLANE
    assert flat_model.nhfield == 0

    model = mujoco.MjModel.from_xml_string(
        build_xml(
            heights=slope,
            size=(0.4, 0.4),
        )
    )

    plane_id = model.geom("ground").id
    assert model.geom_type[plane_id] == mujoco.mjtGeom.mjGEOM_PLANE
    direction = np.array([-0.1, -0.05, 1.0])
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[plane_id])
    assert np.allclose(rotation.reshape(3, 3)[:, 2], direction / np.linalg.norm(direction))

    slope[2, 2] += 0.02
    model = mujoco.MjModel.from_xml_string(build_xml(heights=slope, size=(0.4, 0.4)))
    terrain_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "terrain",
    )

    assert terrain_id >= 0
    assert model.geom_type[terrain_id] == mujoco.mjtGeom.mjGEOM_HFIELD
    assert model.nhfield == 1
    assert model.hfield_nrow[0] == rows
    assert model.hfield_ncol[0] == columns

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    assert np.isfinite(data.qpos).all()
    assert np.isfinite(data.qvel).all()

    print("Terrain self-check passed.")
    print("  Flat terrain: plane")
    print("  Sloped terrain: native height field")
    print(f"  Grid: {rows} x {columns}")
    print(
        f"  Elevation range: "
        f"{float(slope.min()):.4f} .. {float(slope.max()):.4f} m"
    )


def _mass_self_check() -> None:
    """Compare compiled MuJoCo mass and centroids with stability.py."""
    for heights in (
        STATIC_HEIGHT_MIN, 0.0, STATIC_HEIGHT_MAX,
        (-0.174, 0.126, 0.050, -0.100),
    ):
        q = np.arcsin(_leg_height_values(heights) / ARM_LENGTH)
        for payload in (0.0, 50.0):
            model = mujoco.MjModel.from_xml_string(
                build_xml(leg_heights=heights, payload_kg=payload)
            )
            data = mujoco.MjData(model)
            _initialize_pose(model, data, heights)
            items = mass_table(q, payload=bool(payload))
            mass, cog = centre_of_gravity(items)
            chassis = model.body("chassis").id
            origin = data.xpos[chassis]
            actual_cog = np.average(
                data.xipos, axis=0, weights=model.body_mass
            ) - origin

            np.testing.assert_allclose(
                model.body_mass.sum(), 211.0 + payload, rtol=0, atol=1e-7
            )
            np.testing.assert_allclose(
                model.body_mass.sum(), mass, rtol=0, atol=1e-7
            )
            np.testing.assert_allclose(
                actual_cog, cog, rtol=0, atol=1e-7
            )
            np.testing.assert_allclose(
                model.body_mass[chassis], 97.0 + payload, rtol=0, atol=1e-7
            )

            for name, hub in zip(LEG_ORDER, wheel_positions(q)):
                for suffix, expected in (
                    ("lower_arm", 7.5), ("housing", 6.5),
                    ("steer", 8.5), ("wheel", 6.0),
                ):
                    body_id = model.body(f"{name}_{suffix}").id
                    np.testing.assert_allclose(
                        model.body_mass[body_id], expected, rtol=0, atol=1e-7
                    )
                np.testing.assert_allclose(
                    data.xpos[model.body(f"{name}_wheel").id] - origin,
                    hub, rtol=0, atol=1e-7,
                )

            for item in items:
                if item.name.endswith("_lower_arm"):
                    geom_name = item.name[:-len("_lower_arm")] + "_arm_geom"
                elif item.name.endswith("_wheel_tyre"):
                    geom_name = item.name[:-len("_wheel_tyre")] + "_tyre"
                elif item.name == "payload_50kg":
                    geom_name = "mass_payload"
                else:
                    geom_name = f"mass_{item.name}"
                geom_id = model.geom(geom_name).id
                np.testing.assert_allclose(
                    data.geom_xpos[geom_id] - origin,
                    item.position, rtol=0, atol=1e-7,
                )
                if geom_name.startswith("mass_"):
                    assert model.geom_contype[geom_id] == 0
                    assert model.geom_conaffinity[geom_id] == 0

    print("Mass self-check passed (8 static configurations).")


if __name__ == "__main__":
    _mass_self_check()
    _terrain_self_check()
    _stand_test(STATIC_HEIGHT_MAX, "Lowest ride height")
    _stand_test(STATIC_HEIGHT_MIN, "Highest ride height")
