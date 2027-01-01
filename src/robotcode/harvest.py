"""Selective coffee harvesting: scan a tree, then pick its ripe cherries one by one into the on-board tray.

One pick: line the probe up beside the tree, look again (branches move), slide the open fingers over the cherry with
the roll that touches neither a branch nor an unripe neighbour, close, twist and pull, draw back over the tray, open.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .cherry_vision import CherryMap, find_cherries, find_wood
from .skills import SkillResult, resolve_target, skill


RADIUS = 0.0075
BRANCH_RADIUS = 0.004
REACH_MARGIN = 0.005
MATCH_DISTANCE = 0.012
ROLLS = np.deg2rad(np.arange(-90.0, 91.0, 5.0))
NARROWEST = 0.022               # finger opening that still leaves 3 mm beside a cherry for aiming errors
ROOMY, SNUG = 0.004, 0.001      # clearance beyond which more is no better / that needs no narrower opening
SQUEEZE_PAST = -0.003           # the fingers may push a neighbour aside by this much: branches give way
JAW_OVERLAP = 0.002            # tolerated error of a neighbour's position when judging what the jaw would squeeze


@dataclass
class HarvestStats:
    picked: int = 0
    attempts: int = 0
    misses: int = 0
    lost: int = 0
    skipped_poses: int = 0
    trees: int = 0
    started: float = 0.0
    ended: float = 0.0


class _HarvestStopped(Exception):
    pass


def _check_stop(ctx) -> None:
    if ctx.safety.estopped:
        raise _HarvestStopped("emergency stop")


def _guarded(ctx, action):
    """Check the emergency stop before advancing any controller."""
    try:
        while True:
            _check_stop(ctx)
            try:
                next(action)
            except StopIteration as result:
                _check_stop(ctx)
                return result.value
            yield
    finally:
        action.close()


def _settle(ctx, seconds: float):
    start = ctx.time
    while ctx.time - start < seconds:
        _check_stop(ctx)
        yield
    _check_stop(ctx)


def _move(ctx, targets: dict[str, float], *, speed_scale: float = 1.0,
          tol: float = 0.003, timeout: float = 12.0):
    return (yield from _guarded(ctx, ctx.arm.move_joints(
        targets, speed_scale=speed_scale, tol=tol, timeout=timeout)))


def _open(ctx, width: float | None = None):
    if not (yield from _guarded(ctx, ctx.gripper.open(width))):
        raise _HarvestStopped("gripper could not open")


def _retract(ctx):
    if not (yield from _move(ctx, {"reach": 0.0})):
        raise _HarvestStopped("probe could not retract")


def _look(ctx):
    """One picture of the tree, with the pose of the camera that took it."""
    _check_stop(ctx)
    return ctx.hal.capture_rgbd("carriage_camera"), *ctx.kin.camera("carriage_camera", ctx.state.joints)


def _zero_joints(ctx) -> dict[str, float]:
    return {joint: 0.0 for joint in ctx.kin.arm_joints}


def _grasp_offset(ctx) -> np.ndarray:
    return np.asarray(ctx.kin.site("grasp_site", _zero_joints(ctx))[0])


def _reachable_box(ctx) -> tuple[np.ndarray, np.ndarray]:
    offset = _grasp_offset(ctx)
    axes = ("reach", "side", "lift")
    limits = np.array([ctx.kin.limits[joint] for joint in axes], dtype=float)
    return offset + limits[:, 0] + REACH_MARGIN, offset + limits[:, 1] - REACH_MARGIN


def _reachable(position: np.ndarray, box: tuple[np.ndarray, np.ndarray]) -> bool:
    lo, hi = box
    return bool(np.all(position >= lo) and np.all(position <= hi))


def _joint_targets(position: np.ndarray, offset: np.ndarray) -> dict[str, float]:
    x, y, z = position - offset
    return {"reach": float(x), "side": float(y), "lift": float(z)}


def _trees(ctx, target: str | None) -> dict:
    trees = {name: place for name, place in ctx.prior.places.items() if place.kind == "tree"}
    if not target or not target.strip():
        return trees

    resolved = resolve_target(ctx, target)
    if resolved is None:
        return {}
    if resolved.kind == "place" and resolved.name in trees:
        return {resolved.name: trees[resolved.name]}
    if resolved.kind == "room":
        room = ctx.prior.rooms[resolved.name]
        return {name: tree for name, tree in trees.items() if room.contains(*tree.xy)}
    return {}


def _park_pose(tree, side: int, distance: float) -> np.ndarray:
    x, y = tree.xy
    return np.array([x, y + side * distance, -side * math.pi / 2], dtype=float)


def _rows(ctx, trees: dict) -> list[list[tuple[str, object]]]:
    groups = {}
    for name, tree in trees.items():
        room = next((name for name, room in ctx.prior.rooms.items()
                     if room.contains(*tree.xy)), None)
        key = ("room", room) if room is not None else ("y", round(float(tree.xy[1]), 3))
        groups.setdefault(key, []).append((name, tree))
    return [sorted(row, key=lambda item: item[1].xy[0]) for row in groups.values()]


def _poses(ctx, trees: dict):
    """Finish both sides of the nearest row before moving to another row."""
    distance = float(ctx.spec["harvester"]["park_distance"])
    remaining = _rows(ctx, trees)

    def distance_to(tree, side: int) -> float:
        pose = _park_pose(tree, side, distance)
        return float(np.linalg.norm(pose[:2] - ctx.pose[:2]))

    def nearest_end(row, side: int) -> float:
        return min(distance_to(row[0][1], side), distance_to(row[-1][1], side))

    while remaining:
        index = min(range(len(remaining)),
                    key=lambda i: min(nearest_end(remaining[i], side) for side in (-1, 1)))
        row = remaining.pop(index)
        first_side = min((-1, 1), key=lambda side: nearest_end(row, side))

        for side in (first_side, -first_side):
            reverse = distance_to(row[-1][1], side) < distance_to(row[0][1], side)
            ordered = reversed(row) if reverse else iter(row)
            for name, tree in ordered:
                yield name, _park_pose(tree, side, distance)


def _box_distance(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Euclidean distance from sphere centres to a closed axis-aligned box."""
    delta = np.maximum(np.maximum(lo - points, points - hi), 0.0)
    return np.linalg.norm(delta, axis=-1)


@dataclass
class Grip:
    """How to put the open fingers around a cherry."""
    roll: float
    width: float                # distance between the open finger pads (m)
    clearance: float            # gap to the nearest other thing; negative = pushes it aside


def _clearances(target: np.ndarray, soft: np.ndarray, hard: np.ndarray, radii: np.ndarray, gripper: dict,
                rolls: np.ndarray, width: float) -> np.ndarray:
    """Per roll: gap between the fingers, opened to `width`, and the neighbours. -inf where the closing jaw would
    also squeeze a `hard` neighbour (a branch or an unripe cherry). `radii` belong to soft, then hard."""
    delta = np.concatenate((soft, hard)) - target
    if not len(delta):
        return np.full(len(rolls), np.inf)
    finger = gripper["finger"]
    tip = finger["length"] - finger["grasp"]
    back, half, inner = tip - finger["length"] - 0.10, finger["height"] / 2, width / 2
    outer = inner + finger["thickness"]
    c, s = np.cos(rolls)[:, None], np.sin(rolls)[:, None]
    local = np.stack((np.broadcast_to(delta[:, 0], (len(rolls), len(delta))),
                      c * delta[:, 1] + s * delta[:, 2], -s * delta[:, 1] + c * delta[:, 2]), axis=-1)
    fingers = np.minimum(_box_distance(local, np.array([back, inner, -half]), np.array([tip, outer, half])),
                         _box_distance(local, np.array([back, -outer, -half]), np.array([tip, -inner, half])))
    clearance = (fingers - radii).min(axis=1)
    jaw = _box_distance(local[:, len(soft):], np.array([back, -inner, -half]), np.array([tip, inner, half]))
    clearance[np.any(jaw < radii[len(soft):] - JAW_OVERLAP, axis=1)] = -np.inf
    return clearance


def choose_grip(target: np.ndarray, ripe: np.ndarray, nonripe: np.ndarray, wood: np.ndarray, gripper: dict,
                current_roll: float = 0.0, *, exclude: tuple[float, ...] = ()) -> Grip:
    """The widest opening that fits between the neighbours, at its roomiest roll; the least bad one if none fits."""
    ripe, nonripe, wood = (np.asarray(p, dtype=float).reshape(-1, 3) for p in (ripe, nonripe, wood))
    radii = np.repeat([RADIUS, RADIUS, BRANCH_RADIUS], [len(ripe), len(nonripe), len(wood)])
    rolls = np.array([roll for roll in ROLLS if not np.isclose(roll, exclude).any()])
    best = Grip(current_roll, gripper["max_opening"], -np.inf)
    for width in np.linspace(gripper["max_opening"], NARROWEST, 4):
        clearance = _clearances(np.asarray(target), ripe, np.concatenate((nonripe, wood)), radii, gripper, rolls, width)
        score = np.minimum(clearance, ROOMY) - 1e-4 * np.abs(rolls - current_roll)
        k = int(np.argmax(score))
        if clearance[k] > best.clearance:
            best = Grip(float(rolls[k]), float(width), float(clearance[k]))
        if best.clearance >= SNUG:
            break
    return best


def _neighbours(cmap: CherryMap, entry) -> tuple[np.ndarray, np.ndarray]:
    """Unclassified neighbours are treated as non-ripe."""
    others = np.asarray(cmap.others(entry), dtype=float).reshape(-1, 3)
    ripe = np.asarray([e.position for e in cmap.ripe() if e is not entry],
                      dtype=float).reshape(-1, 3)

    if not len(others) or not len(ripe):
        return np.empty((0, 3)), others

    distances = np.linalg.norm(others[:, None, :] - ripe[None, :, :], axis=-1)
    is_ripe = np.any(distances < 1e-6, axis=1)
    return others[is_ripe], others[~is_ripe]


def _scan(ctx, cmap: CherryMap, box: tuple[np.ndarray, np.ndarray]):
    """Rebuild the local map because picking can displace branches."""
    cmap.clear()
    yield from _retract(ctx)

    camera_offset, _ = ctx.kin.camera("carriage_camera", _zero_joints(ctx))
    heights = np.arange(0.50, 1.56, 0.17) - camera_offset[2]
    heights = np.unique(np.clip(heights, *ctx.kin.limits["lift"]))

    observed = False
    for height in heights:
        ok = yield from _move(ctx, {"lift": float(height), "side": 0.0,
                                    "reach": 0.0, "roll": 0.0})
        if not ok:
            continue
        yield from _settle(ctx, 0.15)
        picture = _look(ctx)
        cmap.add([view for view in find_cherries(*picture) if _reachable(view.position, box)])
        cmap.add_wood(find_wood(*picture))
        observed = True

    return observed


def _next_entry(ctx, entries: list) -> int:
    """Prefer short carriage moves, but clear fruit blocking deeper fruit."""
    positions = np.asarray([entry.position for entry in entries])
    gripper = ctx.arm.gripper_position()

    lateral = np.linalg.norm(
        positions[:, None, 1:] - positions[None, :, 1:], axis=-1)
    in_front = positions[None, :, 0] < positions[:, None, 0] - 0.002
    blocked = np.any(in_front & (lateral < 2 * RADIUS), axis=1)

    distances = np.linalg.norm(positions[:, 1:] - gripper[None, 1:], axis=1)
    order = np.lexsort((positions[:, 0], distances, blocked.astype(int)))
    return int(order[0])


def _refine(ctx, cmap: CherryMap, entry, box: tuple[np.ndarray, np.ndarray]):
    yield from _settle(ctx, 0.10)
    views = find_cherries(*_look(ctx))
    expected = np.asarray(entry.position).copy()

    ripe = [view for view in views if view.ripeness == "ripe"]
    best = min(ripe, key=lambda view: np.linalg.norm(view.position - expected),
               default=None)

    if best is not None and np.linalg.norm(best.position - expected) <= 0.02:
        if not _reachable(best.position, box):
            return False
        cmap.move(entry, np.asarray(best.position).copy())
        cmap.add([view for view in views if view is not best and _reachable(view.position, box)])
    else:
        cmap.add([view for view in views if view.ripeness != "ripe" and _reachable(view.position, box)])

    return True


def _grip(ctx, cmap: CherryMap, entry, *, exclude: tuple[float, ...] = ()) -> Grip:
    ripe, nonripe = _neighbours(cmap, entry)
    return choose_grip(entry.position, ripe, nonripe, cmap.wood_near(entry.position), ctx.spec["gripper"],
                       float(ctx.state.joints["roll"]), exclude=exclude)


def _grasp(ctx, cmap: CherryMap, entry, grip: Grip,
           offset: np.ndarray, box: tuple[np.ndarray, np.ndarray]):
    q = _joint_targets(entry.position, offset)
    yield from _open(ctx, grip.width)

    aligned = yield from _move(ctx, {"lift": q["lift"], "side": q["side"],
                                     "roll": grip.roll, "reach": 0.0})
    if not aligned:
        yield from _retract(ctx)
        return "unreachable"

    pre_reach = max(0.0, q["reach"] - 0.09)
    if not (yield from _move(ctx, {"reach": pre_reach})):
        yield from _retract(ctx)
        return "unreachable"

    if not (yield from _refine(ctx, cmap, entry, box)):
        yield from _retract(ctx)
        return "blocked"

    q = _joint_targets(entry.position, offset)
    if not (yield from _move(ctx, {"lift": q["lift"], "side": q["side"]})):
        yield from _retract(ctx)
        return "unreachable"

    if not (yield from _move(ctx, {"reach": q["reach"]}, speed_scale=0.5, tol=0.002)):
        yield from _retract(ctx)
        return "unreachable"

    yield from _guarded(ctx, ctx.gripper.close())
    if not ctx.gripper.check().holding:
        yield from _open(ctx)
        yield from _retract(ctx)
        return "miss"

    return "holding"


def _detach(ctx, roll: float):
    """Twist and pull together, then retract before releasing into the tray."""
    q = ctx.state.joints
    pull = max(0.0, float(q["reach"]) - 0.05)

    direction = -1.0 if roll > 0.0 else 1.0
    twist = float(np.clip(roll + direction * math.radians(35), *ctx.kin.limits["roll"]))

    twisted = yield from _move(ctx, {"roll": twist, "reach": pull},
                               speed_scale=0.4, tol=0.003)
    if not twisted:
        ctx.log("twist did not settle; retracting probe")

    yield from _retract(ctx)

    if not ctx.gripper.check().holding:
        yield from _open(ctx)
        return False

    measured_roll = float(ctx.state.joints["roll"])
    tray_roll = float(np.clip(measured_roll, -math.pi / 2, math.pi / 2))

    if abs(tray_roll - measured_roll) > 0.005:
        if not (yield from _move(ctx, {"roll": tray_roll})):
            raise _HarvestStopped("could not align gripper over tray")

    if not ctx.gripper.check().holding:
        yield from _open(ctx)
        return False

    yield from _open(ctx)
    yield from _settle(ctx, 0.12)

    if ctx.gripper.check().holding:
        raise _HarvestStopped("cherry did not release")

    return True


def _pick(ctx, cmap: CherryMap, entry, stats: HarvestStats, *, max_attempts: int = 2):
    """Return zero on delivery, otherwise the number of failed opportunities."""
    offset = _grasp_offset(ctx)
    box = _reachable_box(ctx)
    tried: list[float] = []
    failures = 0

    for _ in range(max_attempts):
        _check_stop(ctx)

        if not _reachable(entry.position, box):
            return failures + 1

        grip = _grip(ctx, cmap, entry, exclude=tuple(tried))
        if grip.clearance < SQUEEZE_PAST:
            return failures + 1

        tried.append(grip.roll)
        stats.attempts += 1

        outcome = yield from _grasp(ctx, cmap, entry, grip, offset, box)

        if outcome == "miss":
            stats.misses += 1
            failures += 1
            continue

        if outcome != "holding":
            return failures + 1

        delivered = yield from _detach(ctx, grip.roll)
        if not delivered:
            stats.lost += 1
            return failures + 1

        stats.picked += 1
        cmap.mark_done(entry)
        return 0

    return failures


def _failure_index(failures: list[tuple[np.ndarray, int]], position: np.ndarray) -> int | None:
    if not failures:
        return None
    distances = np.array([np.linalg.norm(point - position) for point, _ in failures])
    index = int(np.argmin(distances))
    return index if distances[index] <= MATCH_DISTANCE else None


def _failure_count(failures: list[tuple[np.ndarray, int]], position: np.ndarray) -> int:
    index = _failure_index(failures, position)
    return failures[index][1] if index is not None else 0


def _record_failure(failures: list[tuple[np.ndarray, int]], position: np.ndarray,
                    previous_index: int | None, count: int) -> None:
    point = np.asarray(position).copy()
    if previous_index is None:
        failures.append((point, count))
    else:
        failures[previous_index] = (point, failures[previous_index][1] + count)


def _harvest_here(ctx, stats: HarvestStats):
    cmap = CherryMap()
    box = _reachable_box(ctx)
    failures: list[tuple[np.ndarray, int]] = []
    worked = False

    for _ in range(3):
        _check_stop(ctx)

        scanned = yield from _scan(ctx, cmap, box)
        if not scanned:
            break

        worked = True
        pending = [entry for entry in cmap.ripe()
                   if _reachable(entry.position, box) and _failure_count(failures, entry.position) < 2]

        if not pending:
            break

        while pending:
            _check_stop(ctx)
            entry = pending.pop(_next_entry(ctx, pending))

            if not _reachable(entry.position, box):
                continue

            failure_index = _failure_index(failures, entry.position)
            previous = failures[failure_index][1] if failure_index is not None else 0

            if previous >= 2:
                continue

            count = yield from _pick(ctx, cmap, entry, stats, max_attempts=2 - previous)
            if count:
                _record_failure(failures, entry.position, failure_index, count)

    return worked


def _result(ctx, stats: HarvestStats, ok: bool, message: str | None = None) -> SkillResult:
    stats.ended = ctx.time
    if message is None:
        message = (f"picked {stats.picked} cherries from {stats.trees} trees "
                   f"({stats.attempts} attempts, {stats.skipped_poses} poses skipped)")
    return SkillResult(ok, message, asdict(stats))


@skill("harvest", "Pick the ripe coffee cherries of a tree, a row or the whole field into the on-board tray.",
       {"target": "tree or row name; empty = every tree"}, needs=("navigate", "harvest"))
def harvest(ctx, target: str | None = None):
    stats = HarvestStats(started=ctx.time)
    worked_trees: set[str] = set()

    try:
        _check_stop(ctx)

        if ctx.gripper.check().holding:
            return _result(ctx, stats, False, "gripper must be empty before harvesting")

        trees = _trees(ctx, target)
        if not trees:
            return _result(ctx, stats, False, f"no trees found for {target or 'the field'}")

        yield from _open(ctx)

        for name, pose in _poses(ctx, trees):
            _check_stop(ctx)

            stowed = yield from _guarded(ctx, ctx.arm.stow())
            if not stowed:
                ctx.log(f"skipping {name}: arm could not stow")
                stats.skipped_poses += 1
                continue

            res = yield from _guarded(ctx, ctx.nav.approach(pose))
            if not res.ok:
                ctx.log(f"skipping {name} at {pose[0]:.2f}, {pose[1]:.2f}: {res.reason}")
                stats.skipped_poses += 1
                continue

            if (yield from _harvest_here(ctx, stats)):
                worked_trees.add(name)
                stats.trees = len(worked_trees)
            else:
                ctx.log(f"skipping {name}: no scan could be completed")
                stats.skipped_poses += 1

        _check_stop(ctx)
        holding = ctx.gripper.check().holding

        if not holding:
            yield from _guarded(ctx, ctx.arm.stow())

        return _result(ctx, stats, bool(worked_trees) and not holding)

    except _HarvestStopped as exc:
        ctx.log(str(exc))
        return _result(ctx, stats, False)
