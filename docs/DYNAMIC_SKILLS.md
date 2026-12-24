# Dynamic skills: stepping, getting up, jumping, spinning kicks

Design for the skills the model-based controller cannot do. Nothing in this document has been
trained yet. Every number is marked:

- **[C]** computed from `robots/humanoid_boxer.yaml` with the formula given,
- **[S]** measured in MuJoCo on this robot,
- **[E]** an estimate or a hand-picked starting value, to be corrected by the first training run.

## 1. Can this body do it?

| Skill | Verdict | What limits it | Change needed |
|---|---|---|---|
| Front kick, low kick | **Yes, done** | one-legged balance; about 2.1 s and 1.1 s per kick | none (`robotcode.kicks`) |
| Reactive step | **Yes** | control only | learned policy (section 3) |
| Getting up | **Probably** | contact planning, not torque | learned policy |
| Jump 0.15 m | **Not yet**: 0.08–0.11 m today | leg joint damping | lower leg damping |
| Jump 0.25 m | **Not shown**: at best 0.18 m | knee speed, damping | lower damping, better take-off, a real motor speed limit |
| Jump + 180° | **Close**: 148–158° in the air with changes | hip yaw range, flight time | as above, plus a stronger waist |
| Jump + 360° | **No** | half of the angular momentum it needs | another body design; use a pivot kick on one foot |

### Numbers

Robot: mass m = 46.8 kg, centre of mass 0.70 m up, ω = √(g/z) = 3.74 s⁻¹, yaw inertia in the guard
0.96 kg·m² (2.22 with the arms stretched out) **[C]**, from `pelvis`, `torso`, `head`, `legs`,
`arms`, `stances.orthodox`.

**Pushes** (linear inverted pendulum). Standing still, the impulse limit is m·ω·d, with d the
distance from the centre of mass to the edge of the soles: 35 N·s forwards, 30 N·s sideways
**[C]**. The controller holds 16–20 N·s **[S]**, because a real push lasts 0.1 s and tips the
torso. With one step of length *s* beyond that edge that lands after *T* (plus 0.05 s to react),
the limit is m·ω·(d + s·e^(−ω(T+0.05))):

| Step | T = 0.25 s | T = 0.35 s | T = 0.5 s |
|---|---|---|---|
| 0.25 m, forwards / sideways | 49 / 44 N·s | 44 / 40 | 40 / 35 |
| 0.40 m, forwards / sideways | 57 / 53 N·s | 50 / 45 | 44 / 39 |

So a 0.4 m step within 0.35 s raises the limit by 45–75 % **[C]**; the mean foot speed is 1.7–2.4 m/s. Today a
step pair takes 1.9 s and moves the robot 0.1 m, which is why it cannot catch itself.

**Getting up.** Deep squat, pelvis at 0.28 m: knee 58 N·m, hip 18, ankle 7 per leg **[C]**, against
limits of 180, 160 and 90 (`joints.*.torque`). A push-up with half of the weight on the hands needs
17 N·m per shoulder at a 0.15 m lever and 30 N·m at 0.26 m **[C]**; `shoulder_pitch` allows 32, so the
hands must stay close to the shoulders. Self-collision is off in the model
(`contype 2 / conaffinity 1`) and has to be switched on for this skill, or the policy will push
limbs through each other.

**Jump.** Take-off speed v = √(2gH), push force F = m(g + v²/2d) over a crouch of depth d, flight 2v/g:

| Height H | v | Flight | Force (d = 0.22 m) | Knee torque, peak | Knee speed at take-off |
|---|---|---|---|---|---|
| 0.15 m | 1.72 m/s | 0.35 s | 772 N (1.7 × weight) | 85 N·m | 10.9 rad/s |
| 0.25 m | 2.21 m/s | 0.45 s | 981 N (2.1 × weight) | 108 N·m | 14.0 rad/s |

All **[C]**. The torque is there; the **damping** is the problem: `knee.damping: 12` costs
12 × 14 = 168 of the 180 N·m at take-off speed. The YAML has no motor speed limit, so check
14 rad/s against a real actuator before trusting any jump.

Open-loop jump in MuJoCo (scripted crouch and push, nothing learned, landing not controlled) **[S]**:

| Joints | Aimed at | Rise of the centre of mass | Turn in the air, feet wound up by 28° |
|---|---|---|---|
| as in the YAML | 0.25 m | 0.11 m | 106° |
| leg damping 12 / 6 / 5 → 2 | 0.25 m | 0.13 m (0.18 m with the turn) | 148° |
| and waist 45 → 120 N·m | 0.25 m | 0.13 m (0.18 m with the turn) | 158° |

**Spin.** Turning by θ in the air needs L = I·θ/t_flight: 6.7 N·m·s for 180° and 13.3 for 360° at
H = 0.25 m **[C]**. Pushing off with the feet gave 6.1–6.5 **[S]**. Friction would allow about 20
**[C]** (μ·F·0.10 m over the push), but `hip_yaw: [-30, 30]` limits the wind-up. Hence 180° is within
reach and 360° is not.

### YAML changes for jumping (not applied)

```yaml
# robots/humanoid_boxer.yaml, base.joints: a variant such as robots/humanoid_jumper.yaml
hip_pitch:   {range: [-40, 100], kp: 700, damping: 2, torque: 160}
knee:        {range: [0, 140],   kp: 700, damping: 2, torque: 180}
ankle_pitch: {range: [-30, 45],  kp: 400, damping: 2, torque: 90}
hip_yaw:     {range: [-45, 45],  kp: 300, damping: 2, torque: 90}    # more wind-up; not simulated
waist_yaw:   {range: [-60, 60],  kp: 600, damping: 2, torque: 120}   # only for spins
```

Keep it a **separate robot file**: standing, footwork and kicks are tuned for today's damping.

## 2. Tools

- **Simulator: MuJoCo MJX**, because the model already comes out of `robotcode.description` as MJCF. It
  has no mesh, tendon or equality, 27 degrees of freedom and 21 actuators; planes, boxes,
  capsules, spheres, pyramidal cones, condim 4 and touch/gyro sensors are on the
  [MJX feature list](https://mujoco.readthedocs.io/en/stable/mjx.html).
- **MJX-JAX first**, on which the skeleton is based; MJX-Warp on the NVIDIA PC once contacts
  become the bottleneck (getting up, two robots). It resets with `data.where(done, reset_data)` and
  needs `naconmax` / `njmax`.
- **Learner: PPO** with an asymmetric critic (the critic sees simulator state, the policy only
  sensors), from Brax or `rsl_rl`. The policy is a 256-128-64 MLP **[E]**, small enough for the CPU
  loop on the robot.

## 3. Learning problem

Skeleton: `src/robotcode/mjx/stepping_env.py`, settings: `tasks/rl/stepping.yaml`. It covers push
recovery and footwork; the other skills reuse it with other rewards.

**Observation (66):** gyro 3, gravity direction from the IMU 3, joint positions relative to the
stance 21, joint speeds 21, load per foot 2, command (forward, left, turn) 3, previous action 13.
All of it exists in `RobotState`.

**Action (13):** offsets to the stance pose for 12 leg joints and the waist, 50 Hz, sent as
position-servo targets. The arms stay with `MoveExecutor`.

**Reward** (sum of weight × term × 0.02 s; all weights **[E]**):

| Term | Weight | Term | Weight |
|---|---|---|---|
| exp(−‖v_cmd − v‖² / 0.05) | 2.0 | Σ foot slip speed when loaded | −0.5 |
| exp(−(ω_cmd − ω)² / 0.25) | 1.0 | ‖q − q_stance‖² | −0.3 |
| capture point to middle of the feet (m) | −4.0 | ‖τ‖² | −2·10⁻⁵ |
| ‖horizontal gravity in the pelvis frame‖² | −5.0 | ‖a − a_prev‖² | −0.02 |
| (pelvis height − stance height)² | −20 | fall (once) | −100 |
| flight time − 0.25 s at touch-down, if a step is needed | 1.0 | | |

**Ends** when the pelvis is below 0.45 m, the tilt exceeds 50°, or after 10 s (a time-out bootstraps the value).

**Randomised** per episode **[E]**: sole friction 0.6–1.4, body masses ±10 %, servo stiffness ±15 %,
joint damping ±30 %, action latency 0–16 ms, gyro bias ±0.03 rad/s, tilt bias ±1° (the YAML has 0.5°),
sensor noise; pushes of 0–45 N·s every 3 s in any direction.

**Other skills**

| Skill | Difference |
|---|---|
| Getting up | start from random fallen poses, full-body contacts and self-collision on, 21 actions, no end on a fall; reward head height, upright, feet under the pelvis, low joint speed at the end |
| Jump, jump + 180° | track a reference (the open-loop jump of section 1): exp-rewards on pelvis pose, joints, foot height and landing; start at random phases of the reference |
| Pivot kick | track a reference built from `KickSwing`, plus a pivot of the stance foot |

**Cost [E].** The MJX documentation reports 950 000 physics steps/s for one humanoid on an NVIDIA A100 with
MJX-JAX. At 5 physics steps per action that is 190 000 actions/s, or 18 minutes for
2·10⁸ actions. Learning, randomisation and a consumer card are slower; plan with a factor of
3–5:

| Skill | Actions | GPU time |
|---|---|---|
| Stepping | 1–2·10⁸ | 0.5–1.5 h per run |
| Getting up | 2–4·10⁸ | 2–6 h (many more contacts) |
| Jump, 180° | 2–4·10⁸ | 1–3 h |

Expect 10–20 runs per skill until the rewards are right.

## 4. Into the 100 Hz loop

A `LearnedBalance` class with the surface of `BalanceController` that the rest of the code uses:

- `update(state, upper) -> joint targets`, `move(forward, left, turn)`, `stop_stepping()`, `set_stance()`
- `ready`, `stepping`, `status` (pelvis, capture point), `heading()`, `lead`, `body`, `t_shift`

`MoveExecutor` keeps producing the arm targets (`upper`), and the policy adds legs and waist.
`move(0.1, 0, 0)` becomes a velocity command until the distance is covered. The policy runs every
second tick and its targets are held in between. Weights are an `.npz` file read with numpy, so the
robot needs no JAX. `Referee`, `ScriptedBoxer` and `BoxingEnv` do not change: they never see which
controller is inside.

Kicks stay with `BalanceController` (`kick`, `steps`, `clock`, `weight_centred`). Both controllers get
every sensor reading; the change-over happens only with both feet loaded and the capture point within
3 cm of its reference, and blends the joint targets over 0.2 s. If the policy output is not finite or
leaves the joint limits, the model-based controller takes over.

## 5. Milestones

| # | Goal | Pass |
|---|---|---|
| 1 | The environment runs on the NVIDIA PC | `python -m robotcode.mjx.stepping_env` prints `finite=True` on the GPU, with the actions per second |
| 2 | Push recovery | 35 N·s for 0.1 s on the torso, 8 directions × 5 seeds in the arena: at least 36 / 40 standing (today: 5 / 8 at 24 N·s, one seed) |
| 3 | Footwork | 1 m forwards within 4 s; the existing footwork tests pass with `LearnedBalance` |
| 4 | Getting up | 20 random fallen poses: at least 18 standing within 6 s; the referee's count is stopped |
| 5 | Matches, then jumping | 36 matches × one round: at least 32 go the distance (today: 22). Then a 0.15 m jump and a 180° jump, 18 / 20 landings with tilt below 15° |

Order: 1 → 2 → 3 → 4 → 5. Falling is what loses matches today, so jumping comes last.

## 6. What is verified

`python -m robotcode.mjx.stepping_env` runs the model, observation, reward and termination in plain MuJoCo:
the stance pose stands for 4 s with the reduced solver settings and 4 ms steps, and falls after a 30 N·s
push, as it should without a policy **[S]**. JAX is not installed on the Mac, so `reset`, `step`,
randomisation, batching and speed under MJX are **not verified**, and no policy exists.
