"""MJX environment skeleton: learn reactive stepping and quick footwork at joint level.

    python -m robotcode.mjx.stepping_env                    # check without a GPU (MuJoCo + numpy)
    pip install "mujoco-mjx==<version of mujoco>"           # then the same command also runs MJX

The robot model is generated from the same YAML as everywhere else; the task (command, pushes,
rewards, randomisation) is tasks/rl/stepping.yaml. Observation, reward and termination are pure
functions of an array module `xp`, so the check runs exactly the code that MJX runs on the GPU.

Observation (what the real robot has): gyro, gravity direction from the IMU, joint positions
relative to the stance, joint velocities, load on each foot, command, previous action.
Rewards may use simulator state (centre of mass, true velocity).

Assumptions: MJX-JAX (automatic reset with `jnp.where` on the whole state); only the soles touch
the floor, an episode ends before anything else would; the arms hold the guard. A fresh episode is
computed at every step and used only where one ended: simple, but worth caching for long runs.
NOT verified: everything that needs JAX (reset, step, batching, speed) and training itself.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any, NamedTuple

import mujoco
import numpy as np

from ..config import load_robot, load_task
from ..description import el, robot_mjcf
from ..humanoid import joint_type, leg_geometry, pelvis_height, stance_joints

SIDES = ("L", "R")


def build_model(spec: dict, sim: dict) -> mujoco.MjModel:
    """One robot on a flat floor; only foot-floor contact pairs, to keep the constraint count small."""
    root = robot_mjcf(spec, floating=True)
    ET.SubElement(root, "option", timestep=str(sim["dt"]), iterations=str(sim["iterations"]),
                  ls_iterations=str(sim["ls_iterations"]))
    for geom in root.iter("geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
    el(root.find("worldbody"), "geom", name="floor", type="plane", size=[20, 20, 0.1], contype=0, conaffinity=0)
    foot = spec["base"]["legs"]["foot"]
    mu, torsion = foot["friction"], foot["torsional_friction"]
    contact = ET.SubElement(root, "contact")
    for side in SIDES:
        el(contact, "pair", name=f"{side}_sole", geom1="floor", geom2=f"{side}_foot_geom", condim=foot["condim"],
           friction=[mu, mu, torsion, 0.001, 0.001])
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class SteppingTask:
    """The task without the physics engine: works on MjData with numpy and on mjx.Data with jax.numpy."""

    def __init__(self, name: str = "rl/stepping"):
        self.cfg = cfg = load_task(name)
        self.spec = spec = load_robot(cfg["robot"])
        self.model = m = build_model(spec, cfg["sim"])
        self.dt = cfg["sim"]["dt"] * cfg["sim"]["substeps"]
        joints = [m.joint(int(j)).name for j in m.actuator_trnid[:, 0]]       # actuator order
        pose = stance_joints(spec, cfg["stance"], cfg["posture"])
        self.q0 = np.array([pose[j] for j in joints])
        scale = cfg["action"]["scale_deg"]
        self.active = np.array([i for i, j in enumerate(joints) if joint_type(j) in scale])
        self.action_map = np.zeros((m.nu, len(self.active)))                  # action -> joint offset
        for k, i in enumerate(self.active):
            self.action_map[i, k] = math.radians(scale[joint_type(joints[i])])
        self.qadr = np.array([m.joint(j).qposadr[0] for j in joints])
        self.dadr = np.array([m.joint(j).dofadr[0] for j in joints])
        self.height = pelvis_height(spec, cfg["stance"])
        self.gyro = int(m.sensor("imu_gyro").adr[0])
        self.touch = np.array([[m.sensor(f"{s}_{part}_force").adr[0] for part in ("heel", "toe")] for s in SIDES])
        self.feet = np.array([m.body(f"{s}_foot").id for s in SIDES])
        self.base, self.torso = m.body("base").id, m.body("torso_link").id
        self.weight = float(m.body_subtreemass[self.base]) * 9.81
        data = mujoco.MjData(m)                                               # standing start, soles on the floor
        data.qpos[self.qadr] = self.q0
        mujoco.mj_kinematics(m, data)
        data.qpos[2] -= min(data.xpos[f][2] for f in self.feet) - leg_geometry(spec)["ankle_height"]
        self.start = data.qpos.copy()
        self.obs_size = 3 + 3 + 2 * m.nu + 2 + 3 + len(self.active)

    # ---- state read from the simulator -----------------------------------------------------------
    def view(self, xp, d) -> dict:
        """Everything the reward and the observation need, from MjData or mjx.Data."""
        w, x, y, z = d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]
        gravity = xp.stack([-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))])
        yaw = xp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, s = xp.cos(yaw), xp.sin(yaw)
        vel = xp.stack([c * d.qvel[0] + s * d.qvel[1], -s * d.qvel[0] + c * d.qvel[1]])
        return dict(gravity=gravity, vel=vel, height=d.qpos[2], turn=d.qvel[5],
                    q=d.qpos[self.qadr] - self.q0, dq=d.qvel[self.dadr],
                    gyro=d.sensordata[self.gyro:self.gyro + 3], load=d.sensordata[self.touch].sum(axis=1),
                    com=d.subtree_com[self.base], feet=d.xpos[self.feet], torque=d.actuator_force)

    def memory(self, xp, v: dict, command) -> dict:
        """What the reward and the observation remember between control steps."""
        return dict(command=command, action=xp.zeros(len(self.active)), air=xp.zeros(2), com=v["com"], feet=v["feet"])

    def targets(self, xp, action):
        """Joint targets for the position servos (the HAL's `command_joints`)."""
        low, high = self.model.actuator_ctrlrange.T
        return xp.clip(self.q0 + self.action_map @ xp.clip(action, -1, 1), low, high)

    # ---- learning problem -------------------------------------------------------------------------
    def observe(self, xp, v: dict, mem: dict):
        return xp.concatenate([v["gyro"], v["gravity"], v["q"], 0.1 * v["dq"], v["load"] / self.weight,
                               mem["command"], mem["action"]])

    def fallen(self, xp, v: dict):
        e = self.cfg["episode"]
        return (v["height"] < e["min_pelvis_height"]) | (-v["gravity"][2] < math.cos(math.radians(e["max_tilt_deg"])))

    def rewards(self, xp, v: dict, mem: dict, action) -> tuple[dict, dict]:
        """Unweighted terms and the memory for the next step."""
        loaded = v["load"] > 5.0
        omega = xp.sqrt(9.81 / xp.maximum(v["com"][2], 0.3))
        capture = v["com"][:2] + (v["com"][:2] - mem["com"][:2]) / self.dt / omega
        off = xp.linalg.norm(capture - v["feet"][:, :2].mean(axis=0))
        needed = (xp.abs(mem["command"]).sum() > 0.05) | (off > 0.12)
        slip = xp.linalg.norm((v["feet"] - mem["feet"])[:, :2], axis=1) / self.dt
        flight = xp.where(loaded & (mem["air"] > 0), mem["air"] - self.cfg["gait"]["air_time"], 0.0)
        terms = dict(
            track_velocity=xp.exp(-((mem["command"][:2] - v["vel"]) ** 2).sum() / 0.05),
            track_turn=xp.exp(-(mem["command"][2] - v["turn"]) ** 2 / 0.25),
            capture_point=off,
            upright=(v["gravity"][:2] ** 2).sum(),
            height=(v["height"] - self.height) ** 2,
            air_time=flight.sum() * needed / self.dt,                         # per touch-down, not per second
            foot_slip=(slip * loaded).sum(),
            pose=(v["q"] ** 2).sum(),
            torque=(v["torque"] ** 2).sum(),
            action_rate=((action - mem["action"]) ** 2).sum(),
        )
        return terms, dict(mem, action=action, com=v["com"], feet=v["feet"],
                           air=xp.where(loaded, 0.0, mem["air"] + self.dt))

    def total(self, xp, terms: dict, fallen):
        weights = self.cfg["rewards"]
        return sum(weights[k] * t for k, t in terms.items()) * self.dt + xp.where(fallen, weights["fall"], 0.0)


class State(NamedTuple):
    data: Any                                 # mjx.Data
    obs: Any
    reward: Any
    done: Any                                 # fell or time over; the state is already the reset one
    timeout: Any                              # done by time only: bootstrap the value
    mem: dict
    params: dict                              # randomised physics of this episode
    step: Any
    key: Any


class SteppingEnv:
    """One environment; batch it with `jax.vmap(env.reset)(keys)` and `jax.vmap(env.step)(states, actions)`."""

    def __init__(self, name: str = "rl/stepping"):
        import jax
        from mujoco import mjx

        self.jax, self.jnp, self.mjx = jax, jax.numpy, mjx
        self.task = SteppingTask(name)
        self.cfg = self.task.cfg
        self.model = mjx.put_model(self.task.model)
        self.limit = round(self.cfg["episode"]["seconds"] / self.task.dt)

    # ---- randomisation ----------------------------------------------------------------------------
    def _uniform(self, key, bounds, shape=()):
        return self.jax.random.uniform(key, shape, minval=bounds[0], maxval=bounds[1])

    def sample_params(self, key) -> dict:
        r, m = self.cfg["randomise"], self.task.model
        k = self.jax.random.split(key, 7)
        tilt = math.radians(r["tilt_bias_deg"])
        return dict(friction=self._uniform(k[0], r["friction"]), mass=self._uniform(k[1], r["mass"], (m.nbody,)),
                    kp=self._uniform(k[2], r["servo_kp"], (m.nu,)), damping=self._uniform(k[3], r["joint_damping"]),
                    latency=self.jax.random.randint(k[4], (), r["latency_substeps"][0], r["latency_substeps"][1] + 1),
                    gyro=self._uniform(k[5], (-r["gyro_bias"], r["gyro_bias"]), (3,)),
                    gravity=self._uniform(k[6], (-tilt, tilt), (3,)))

    def physics(self, p: dict):
        """The nominal model with this episode's friction, masses and servos."""
        m = self.model
        return m.replace(pair_friction=m.pair_friction.at[:, :2].set(p["friction"]),
                         body_mass=m.body_mass * p["mass"], body_inertia=m.body_inertia * p["mass"][:, None],
                         actuator_gainprm=m.actuator_gainprm.at[:, 0].multiply(p["kp"]),
                         actuator_biasprm=m.actuator_biasprm.at[:, 1].multiply(p["kp"]),
                         dof_damping=m.dof_damping * p["damping"])

    def sample_command(self, key):
        c = self.cfg["command"]
        k = self.jax.random.split(key, 4)
        command = self.jnp.stack([self._uniform(k[i], c[n]) for i, n in enumerate(("forward", "left", "turn"))])
        return self.jnp.where(self.jax.random.uniform(k[3]) < c["stand_share"], 0.0, command)

    def _observe(self, v, mem, params, key):
        n = self.cfg["noise"]
        k = self.jax.random.split(key, 4)
        normal = self.jax.random.normal
        seen = dict(v, gyro=v["gyro"] + params["gyro"] + n["gyro"] * normal(k[0], (3,)),
                    gravity=v["gravity"] + params["gravity"] + n["gravity"] * normal(k[1], (3,)),
                    q=v["q"] + n["joint_pos"] * normal(k[2], v["q"].shape),
                    dq=v["dq"] + n["joint_vel"] * normal(k[3], v["dq"].shape))
        return self.task.observe(self.jnp, seen, mem)

    # ---- episode ----------------------------------------------------------------------------------
    def reset(self, key) -> State:
        jnp, task = self.jnp, self.task
        key, k_params, k_command, k_obs = self.jax.random.split(key, 4)
        params = self.sample_params(k_params)
        data = self.mjx.make_data(self.model).replace(qpos=jnp.asarray(task.start), ctrl=jnp.asarray(task.q0))
        data = self.mjx.forward(self.physics(params), data)
        v = task.view(jnp, data)
        mem = task.memory(jnp, v, self.sample_command(k_command))
        no = jnp.zeros((), bool)
        return State(data, self._observe(v, mem, params, k_obs), jnp.zeros(()), no, no, mem, params,
                     jnp.zeros((), int), key)

    def _push(self, key, step):
        """Force on the torso at this control step (the same key gives the same push for its whole duration)."""
        p, jnp = self.cfg["push"], self.jnp
        every, length = round(p["every"] / self.task.dt), max(1, round(p["duration"] / self.task.dt))
        k1, k2 = self.jax.random.split(self.jax.random.fold_in(key, step // every))
        angle = self._uniform(k1, (0.0, 2 * math.pi))
        force = self._uniform(k2, p["impulse"]) / (length * self.task.dt)
        on = (step % every) >= every - length
        return jnp.where(on, force, 0.0) * jnp.stack([jnp.cos(angle), jnp.sin(angle), 0.0])

    def step(self, state: State, action) -> State:
        jax, jnp, task = self.jax, self.jnp, self.task
        model = self.physics(state.params)
        old, new = task.targets(jnp, state.mem["action"]), task.targets(jnp, action)
        push = state.data.xfrc_applied.at[task.torso, :3].set(self._push(state.key, state.step))

        def substep(data, i):                                                 # the action arrives late
            return self.mjx.step(model, data.replace(ctrl=jnp.where(i < state.params["latency"], old, new))), None

        data, _ = jax.lax.scan(substep, state.data.replace(xfrc_applied=push), jnp.arange(self.cfg["sim"]["substeps"]))
        v = task.view(jnp, data)
        fallen = task.fallen(jnp, v) | jnp.isnan(data.qpos).any()
        terms, mem = task.rewards(jnp, v, state.mem, action)
        reward = jnp.nan_to_num(task.total(jnp, terms, fallen))
        count = state.step + 1
        done = fallen | (count >= self.limit)
        obs = self._observe(v, mem, state.params, jax.random.fold_in(state.key, 2 * self.limit + count))
        after = State(data, obs, reward, done, done & ~fallen, mem, state.params, count, state.key)
        fresh = self.reset(jax.random.fold_in(state.key, self.limit + count))
        fresh = fresh._replace(reward=reward, done=done, timeout=after.timeout)
        return jax.tree.map(lambda a, b: jnp.where(done, a, b), fresh, after)


# ---- check --------------------------------------------------------------------------------------------
def check_cpu(seconds: float = 4.0, push: float = 0.0) -> dict:
    """The stance pose (zero action) in plain MuJoCo, through the same task functions as MJX."""
    task = SteppingTask()
    m, d = task.model, mujoco.MjData(task.model)
    d.qpos[:], d.ctrl[:] = task.start, task.q0
    mujoco.mj_forward(m, d)
    action = np.zeros(len(task.active))
    mem = task.memory(np, task.view(np, d), np.zeros(3))
    total, terms, steps = 0.0, {}, round(seconds / task.dt)
    for i in range(steps):
        t = i * task.dt
        d.ctrl[:] = task.targets(np, action)
        d.xfrc_applied[task.torso, 0] = push / 0.1 if 1.0 <= t < 1.1 else 0.0
        for _ in range(task.cfg["sim"]["substeps"]):
            mujoco.mj_step(m, d)
        v = task.view(np, d)
        fallen = bool(task.fallen(np, v))
        terms, mem = task.rewards(np, v, mem, action)
        total += float(task.total(np, terms, fallen))
        obs = task.observe(np, v, mem)
        if fallen:
            break
    return dict(obs=obs, obs_size=task.obs_size, actions=len(task.active), contacts=d.ncon, seconds=(i + 1) * task.dt,
                fallen=fallen, total=total, height=float(v["height"]), terms={k: float(x) for k, x in terms.items()})


def check_mjx(batch: int = 8, steps: int = 50) -> str:
    import time

    import jax

    env = SteppingEnv()
    state = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), batch))
    step = jax.jit(jax.vmap(env.step))
    action = jax.numpy.zeros((batch, len(env.task.active)))
    state = jax.block_until_ready(step(state, action))                        # compiles
    start = time.perf_counter()
    for _ in range(steps):
        state = step(state, action)
    jax.block_until_ready(state)
    rate = batch * steps / (time.perf_counter() - start)
    finite = bool(jax.numpy.isfinite(state.obs).all() & jax.numpy.isfinite(state.reward).all())
    return f"{steps} steps x {batch} environments on {jax.devices()[0]}: finite={finite}, {rate:.0f} actions/s"


def main() -> None:
    for push in (0.0, 30.0):
        r = check_cpu(push=push)
        assert r["obs"].shape == (r["obs_size"],) and np.isfinite(r["obs"]).all()
        print(f"MuJoCo, stance pose, {push:.0f} N s push: {'fell' if r['fallen'] else 'standing'} after {r['seconds']:.1f} s, "
              f"pelvis {r['height']:.2f} m, return {r['total']:.1f}, obs {r['obs_size']}, actions {r['actions']}, "
              f"{r['contacts']} contacts")
        print("  last step: " + ", ".join(f"{k} {x:.3g}" for k, x in r["terms"].items()))
    try:
        print("MJX: " + check_mjx())
    except ImportError as exc:
        print(f"MJX: not checked ({exc}); install mujoco-mjx")


if __name__ == "__main__":
    main()
