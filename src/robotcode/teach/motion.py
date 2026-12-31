"""Motions taught by hand: averaging several demonstrations, and combining simple motions into complex ones.

A motion is a set of named channels at a fixed rate:
    joint names ("L_elbow", "waist_yaw", ...)   absolute angles, rad
    "gripper"                                   0 open .. 1 closed
    "hand_x", "hand_y", "hand_z"                gripper position, m (x forward, y left, z up)
    "base_x", "base_y", "base_yaw"              pose of the robot's base relative to where the motion starts
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt

RATE_HZ = 100.0
BASE = ("base_x", "base_y", "base_yaw")
LOWPASS_HZ = 8.0                        # arm movements of a person stay below this, sensor noise does not
MAX_GAP_S = 0.25
# Less than this is a hand shaking, not a movement (the base path is the puppet's, enlarged 5 times).
SMALL_STEP = {"hand_x": 0.01, "hand_y": 0.01, "hand_z": 0.01, "base_x": 0.03, "base_y": 0.03, "gripper": 0.05}


@dataclass(frozen=True, eq=False)
class Motion:
    name: str
    channels: dict[str, np.ndarray]
    spread: dict[str, float] = field(default_factory=dict)      # how much the demonstrations differed
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        channels = {k: np.asarray(v, dtype=float) for k, v in self.channels.items()}
        object.__setattr__(self, "channels", channels)
        if not channels or any(v.ndim != 1 for v in channels.values()) or (
                len({v.shape for v in channels.values()}) != 1 or len(self) < 2):
            raise ValueError(f"motion {self.name!r}: channels must be non-empty and equally long (at least 2 samples)")
        bad = [k for k, v in channels.items() if not np.isfinite(v).all()]
        if bad:
            raise ValueError(f"motion {self.name!r}: not finite: {', '.join(bad)}")
        if 0 < sum(k in channels for k in BASE) < len(BASE):
            raise ValueError(f"motion {self.name!r}: base_x, base_y and base_yaw come together")

    def __len__(self) -> int:
        return len(next(iter(self.channels.values())))

    @property
    def duration(self) -> float:
        return (len(self) - 1) / RATE_HZ

    def at(self, t: float) -> dict[str, float]:
        """Channel values at time t (seconds), clamped to the ends."""
        x = min(max(t, 0.0) * RATE_HZ, len(self) - 1.0)
        i = min(int(x), len(self) - 2)
        f = x - i
        return {k: float(v[i] + f * (v[i + 1] - v[i])) for k, v in self.channels.items()}

    def to_json(self, path: str | Path, knots_hz: float = 25.0) -> None:
        n = max(4, math.ceil(self.duration * knots_hz) + 1)
        knots = _stretch(self.channels, n)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {"name": self.name, "duration": round(self.duration, 4), "rate_hz": RATE_HZ, "spread": self.spread,
                "meta": self.meta, "channels": {k: [round(float(x), 5) for x in v] for k, v in knots.items()}}
        path.write_text(json.dumps(body), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> Motion:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
        t = np.linspace(0.0, 1.0, round(body["duration"] * RATE_HZ) + 1)
        channels = {}
        for k, values in body["channels"].items():
            knots = np.linspace(0.0, 1.0, len(values))
            # The gripper switches; a spline would overshoot there.
            channels[k] = np.interp(t, knots, values) if k == "gripper" else CubicSpline(knots, values)(t)
        return cls(body["name"], channels, body.get("spread", {}), body.get("meta", {}))


# ---- from raw samples ---------------------------------------------------------------------------
def from_samples(name: str, times: Iterable[float], channels: dict[str, Iterable[float]]) -> Motion:
    """Unevenly timed samples (NaN = missing) -> a smooth motion at RATE_HZ."""
    times = np.asarray(list(times), dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError(f"motion {name!r}: sample times must be finite and increasing")
    if len(times) < 2 or times[-1] - times[0] < 0.2:
        raise ValueError(f"motion {name!r}: record at least 0.2 s")
    grid = times[0] + np.arange(int((times[-1] - times[0]) * RATE_HZ + 1e-6) + 1) / RATE_HZ
    b, a = butter(2, LOWPASS_HZ / (RATE_HZ / 2))
    out = {}
    for key, values in channels.items():
        values = np.asarray(list(values), dtype=float)
        if values.shape != times.shape:
            raise ValueError(f"motion {name!r}: {key} must have one value per sample time")
        ok = np.isfinite(values)
        if not ok.any():
            raise ValueError(f"motion {name!r}: no data in {key} (loose cable?)")
        gaps = np.diff(np.concatenate(([times[0]], times[ok], [times[-1]])))
        if gaps.max() > MAX_GAP_S:
            raise ValueError(f"motion {name!r}: no data for {gaps.max():.2f} s in {key} (loose cable?)")
        x = np.unwrap(values[ok]) if key == "base_yaw" else values[ok]
        x = np.interp(grid, times[ok], x)
        out[key] = x if key == "gripper" else filtfilt(b, a, x)
    return Motion(name, _rebase(out))


def trim(motion: Motion, *, still: float = 0.03, pad_s: float = 0.08) -> Motion:
    """Cut the quiet start and end of a recording."""
    after_start = np.zeros(len(motion), dtype=bool)
    before_end = after_start.copy()
    for k, x in motion.channels.items():
        limit = SMALL_STEP.get(k, still)
        after_start |= np.abs(x - x[0]) > limit
        before_end |= np.abs(x - x[-1]) > limit
    if not after_start.any():
        raise ValueError(f"motion {motion.name!r}: nothing moves in this recording")
    pad = round(pad_s * RATE_HZ)
    first = max(0, int(np.argmax(after_start)) - pad)
    # A closed motion (a circle, a punch and back) ends where it starts; the later of the two cuts counts.
    last = len(motion) - 1 - int(np.argmax(before_end[::-1])) if before_end.any() else len(motion) - 1
    last = min(len(motion) - 1, last + pad)
    return replace(motion, channels=_rebase({k: x[first:last + 1].copy() for k, x in motion.channels.items()}))


def _rebase(channels: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Express the base path relative to its own first pose."""
    if BASE[0] not in channels:
        return channels
    x, y, yaw = (channels[k] for k in BASE)
    c, s = math.cos(yaw[0]), math.sin(yaw[0])
    dx, dy = x - x[0], y - y[0]
    return {**channels, "base_x": c * dx + s * dy, "base_y": -s * dx + c * dy, "base_yaw": yaw - yaw[0]}


# ---- learning from several demonstrations -------------------------------------------------------
def learn(name: str, demos: list[Motion]) -> Motion:
    """One clean motion from several demonstrations: line them up in time (dynamic time warping), then
    average. A person never repeats a movement at the same pace, so a plain average would blur it."""
    if not demos:
        raise ValueError(f"motion {name!r}: no demonstrations")
    keys = set(demos[0].channels)
    for d in demos[1:]:
        if set(d.channels) != keys:
            raise ValueError(f"motion {name!r}: demonstrations differ in channels: {sorted(keys ^ set(d.channels))}")
    lengths = np.array([len(d) for d in demos])
    middle = float(np.median(lengths))
    reference = int(np.argmin(np.abs(lengths - middle)))
    scale = {k: float(np.ptp(np.concatenate([d.channels[k] for d in demos]))) for k in sorted(keys)}
    used = [k for k, r in scale.items() if r > 1e-3]
    if not used:
        raise ValueError(f"motion {name!r}: nothing moves in the demonstrations")

    def features(m: Motion) -> np.ndarray:
        n = max(4, round(m.duration * 25) + 1)
        coarse = _stretch({k: m.channels[k] / scale[k] for k in used}, n)
        return np.stack([coarse[k] for k in used], axis=1)

    ref = demos[reference]
    ref_features = features(ref)
    aligned = []
    for i, d in enumerate(demos):
        if i == reference:
            aligned.append(ref.channels)
            continue
        time_map = _warp(ref_features, features(d))         # both ends pinned: 0..1 -> 0..1
        u = np.interp(np.linspace(0, 1, len(ref)), np.linspace(0, 1, len(time_map)), time_map)
        source = np.linspace(0, 1, len(d))
        aligned.append({k: np.interp(u, source, d.channels[k]) for k in keys})
    mean, spread = {}, {}
    for k in demos[0].channels:
        stack = np.stack([a[k] for a in aligned])
        mean[k] = stack.mean(axis=0)
        spread[k] = round(float(stack.std(axis=0).max()), 5)
    if "gripper" in mean and all(_on_off(d.channels["gripper"]) for d in demos):
        mean["gripper"] = (mean["gripper"] > 0.5).astype(float)
    n = max(2, round(middle))
    return Motion(name, _rebase(_stretch(mean, n)), spread, {"demos": len(demos)})


def _on_off(x: np.ndarray) -> bool:
    return bool(np.mean((x < 0.1) | (x > 0.9)) >= 0.8)


def _warp(a: np.ndarray, b: np.ndarray, band: float = 0.2) -> np.ndarray:
    """Dynamic time warping: for every row of `a`, the matching place in `b` (both as 0..1)."""
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    u, v = np.linspace(0, 1, n)[:, None], np.linspace(0, 1, m)[None, :]
    cost[np.abs(u - v) > band] = np.inf
    total = np.full((n + 1, m + 1), np.inf)
    total[0, 0] = 0.0
    # Cells on one anti-diagonal do not depend on each other, so each is filled in one go.
    for k in range(2, n + m + 1):
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        best = np.minimum(np.minimum(total[i - 1, j], total[i, j - 1]), total[i - 1, j - 1])
        total[i, j] = cost[i - 1, j - 1] + best
    partners = np.zeros(n)
    count = np.zeros(n)
    i, j = n, m
    while i > 0 and j > 0:
        partners[i - 1] += j - 1
        count[i - 1] += 1
        i, j = min(((i - 1, j - 1), (i - 1, j), (i, j - 1)), key=lambda c: total[c])
    path = partners / np.maximum(count, 1) / (m - 1)
    path = np.convolve(np.pad(path, 2, mode="edge"), np.full(5, 0.2), mode="valid")     # no jerks in time
    path = np.maximum.accumulate(path)
    path[0], path[-1] = 0.0, 1.0
    return path


def _stretch(channels: dict[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
    size = len(next(iter(channels.values())))
    x = np.linspace(0, size - 1, n)
    return {k: np.interp(x, np.arange(size), v) for k, v in channels.items()}


# ---- editing ------------------------------------------------------------------------------------
def ease(s: np.ndarray) -> np.ndarray:
    """Minimum-jerk ramp 0 -> 1."""
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def speed(m: Motion, factor: float) -> Motion:
    if not factor > 0:
        raise ValueError(f"speed must be positive, got {factor}")
    return replace(m, channels=_stretch(m.channels, max(2, round(m.duration / factor * RATE_HZ) + 1)))


def mirror(m: Motion) -> Motion:
    """The same motion with left and right swapped."""
    def swap(k: str) -> str:
        return {"L_": "R_", "R_": "L_"}.get(k[:2], k[:2]) + k[2:]

    flipped = ("waist_yaw", "hand_y", "base_y", "base_yaw")
    return replace(m, channels={swap(k): -x if k in flipped else x for k, x in m.channels.items()},
                   spread={swap(k): v for k, v in m.spread.items()})


def shift(m: Motion, offset: dict[str, float], by: float | None = None) -> Motion:
    """Move the goal of a motion: add `offset` smoothly, complete at time `by` (default: the end; 0: at once)."""
    unknown = [k for k in offset if k not in m.channels or k in BASE]
    if unknown:
        raise ValueError(f"motion {m.name!r}: cannot shift {', '.join(unknown)}")
    t = np.arange(len(m)) / RATE_HZ
    by = m.duration if by is None else by
    ramp = ease(t / by) if by > 0 else np.ones(len(t))
    return replace(m, channels={k: x + offset.get(k, 0.0) * ramp for k, x in m.channels.items()})


def fit_speed(m: Motion, limits: dict[str, float]) -> Motion:
    """Slow down the parts of a motion that go beyond the limits (units per second); the rest keeps its
    pace. The key "base" limits the speed over the ground."""
    for _ in range(3):                      # resampling blurs corners a little: check again
        rates = {k: np.abs(np.gradient(x) * RATE_HZ) for k, x in m.channels.items()}
        if BASE[0] in rates:
            rates["base"] = np.hypot(rates["base_x"], rates["base_y"])
        slower = np.max([np.ones(len(m)), *(rates[k] / limit for k, limit in limits.items() if k in rates)], axis=0)
        if slower.max() <= 1.001:
            break
        clock = np.concatenate(([0.0], np.cumsum((slower[1:] + slower[:-1]) / 2))) / RATE_HZ
        ticks = np.arange(int(clock[-1] * RATE_HZ) + 2) / RATE_HZ
        m = replace(m, channels={k: np.interp(ticks, clock, x) for k, x in m.channels.items()})
    return m


# ---- combining ----------------------------------------------------------------------------------
def sequence(name: str, parts: list[Motion], *, blend_s: float = 0.25) -> Motion:
    """One motion after another, with a smooth transition wherever the next one starts elsewhere. Each
    part starts from the place and heading where the base ended up."""
    if not parts:
        raise ValueError(f"motion {name!r}: nothing to combine")
    keys = list(dict.fromkeys(k for p in parts for k in p.channels))
    joints = [k for k in keys if k not in BASE]
    blocks: list[dict[str, np.ndarray]] = []
    last: dict[str, float] = {}
    pose = (0.0, 0.0, 0.0)
    for p in parts:
        jump = max((abs(p.channels[k][0] - last[k]) for k in joints if k in p.channels and k in last), default=0.0)
        if jump > 1e-3:
            ramp = ease(np.arange(1, max(2, round(blend_s * RATE_HZ))) / max(2, round(blend_s * RATE_HZ)))
            blocks.append({k: last[k] + (p.channels[k][0] - last[k]) * ramp if k in p.channels
                           else np.full(len(ramp), last[k]) for k in joints if k in last}
                          | dict(zip(BASE, (np.full(len(ramp), v) for v in pose))))
        block = {k: p.channels[k] if k in p.channels else np.full(len(p), last[k])
                 for k in joints if k in p.channels or k in last}
        if BASE[0] in p.channels:
            x, y, yaw = (p.channels[k] for k in BASE)
            c, s = math.cos(pose[2]), math.sin(pose[2])
            block |= {"base_x": pose[0] + c * x - s * y, "base_y": pose[1] + s * x + c * y, "base_yaw": pose[2] + yaw}
            pose = tuple(float(block[k][-1]) for k in BASE)
        else:
            block |= dict(zip(BASE, (np.full(len(p), v) for v in pose)))
        last |= {k: float(block[k][-1]) for k in block if k in joints}
        blocks.append(block)
    first = {k: next(float(b[k][0]) for b in blocks if k in b) for k in keys}
    channels = {k: np.concatenate([b[k] if k in b else np.full(len(next(iter(b.values()))), first[k])
                                   for b in blocks]) for k in keys}
    return Motion(name, channels, _worst_spread(parts), {"parts": [p.name for p in parts]})


def together(name: str, parts: list[Motion]) -> Motion:
    """Several motions at the same time (e.g. arms from one, feet from another)."""
    if not parts:
        raise ValueError(f"motion {name!r}: nothing to combine")
    channels: dict[str, np.ndarray] = {}
    n = max(len(p) for p in parts)
    for p in parts:
        clash = sorted(set(channels) & set(p.channels))
        if clash:
            raise ValueError(f"motion {name!r}: two parts move {', '.join(clash)} at the same time")
        channels |= {k: np.concatenate([x, np.full(n - len(x), x[-1])]) for k, x in p.channels.items()}
    return Motion(name, channels, _worst_spread(parts), {"parts": [p.name for p in parts]})


def repeat(m: Motion, times: int, *, blend_s: float = 0.25) -> Motion:
    if times < 1:
        raise ValueError(f"repeat must be at least 1, got {times}")
    return replace(sequence(m.name, [m] * times, blend_s=blend_s), meta=m.meta)


def _worst_spread(parts: list[Motion]) -> dict[str, float]:
    return {k: max(p.spread.get(k, 0.0) for p in parts) for p in parts for k in p.spread}
