"""The motion library: taught motions (motions/<name>.json) and combinations of them (motions/<name>.yaml).

A combination is a list of steps. A step is one of
    do: <name>              a taught motion or another combination
    together: [steps]       at the same time, e.g. feet from one motion and arms from another
    steps: [steps]          one after another
and may add
    speed: 1.5   repeat: 3   mirror: true   pause: 0.5 (seconds standing still afterwards)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import ROOT, load_yaml
from ..humanoid import UPPER_JOINTS
from .motion import RATE_HZ, Motion, fit_speed, mirror, repeat, sequence, speed, together

MOTIONS_DIR = ROOT / "motions"
_MODIFIERS = {"speed", "repeat", "mirror", "pause"}

# What the humanoid keeps up with: rad/s for the joints; its feet follow a path by short steps.
HUMANOID_LIMITS = {**{j: 6.0 for j in UPPER_JOINTS}, "waist_yaw": 3.0, "base": 0.05, "base_yaw": 0.12}


def names(directory: Path = MOTIONS_DIR) -> list[str]:
    return sorted({p.stem for p in (*directory.glob("*.json"), *directory.glob("*.yaml"))})


def load(name: str, limits: dict[str, float], directory: Path = MOTIONS_DIR, _open: tuple[str, ...] = ()) -> Motion:
    """A motion by name, slowed down where the robot could not keep up."""
    if name in _open:
        raise ValueError(f"combination {name!r} contains itself: {' > '.join((*_open, name))}")
    taught, combined = directory / f"{name}.json", directory / f"{name}.yaml"
    if taught.exists():
        return fit_speed(Motion.from_json(taught), limits)
    if not combined.exists():
        raise ValueError(f"no motion {name!r}; there are: {', '.join(names(directory)) or 'none yet'}")
    return _steps(name, load_yaml(combined).get("steps"), limits, directory, (*_open, name))


def _steps(name: str, steps: list[dict] | None, limits, directory: Path, _open) -> Motion:
    if not steps:
        raise ValueError(f"combination {name!r} has no steps")
    return sequence(name, [_step(name, s, limits, directory, _open) for s in steps])


def _step(name: str, step: dict, limits, directory: Path, _open) -> Motion:
    kinds = set(step) - _MODIFIERS
    if len(kinds) != 1 or not kinds <= {"do", "together", "steps"}:
        raise ValueError(f"combination {name!r}: each step needs exactly one of do / together / steps, got {step}")
    kind = kinds.pop()
    if kind == "do":
        m = load(step["do"], limits, directory, _open)
    elif kind == "together":
        m = together(name, [_step(name, s, limits, directory, _open) for s in step["together"]])
    else:
        m = _steps(name, step["steps"], limits, directory, _open)
    if step.get("mirror"):
        m = mirror(m)
    if "speed" in step:
        m = fit_speed(speed(m, float(step["speed"])), limits)
    if step.get("pause"):
        m = _hold(m, float(step["pause"]))
    return repeat(m, int(step.get("repeat", 1)))


def _hold(m: Motion, seconds: float) -> Motion:
    n = round(seconds * RATE_HZ)
    return Motion(m.name, {k: np.concatenate([x, np.full(n, x[-1])]) for k, x in m.channels.items()}, m.spread, m.meta)
