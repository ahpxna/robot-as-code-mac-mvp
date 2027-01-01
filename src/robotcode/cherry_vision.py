from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


@dataclass
class CherryView:
    ripeness: str
    position: np.ndarray
    pixels: int
    fit_error: float


def _colour_masks(rgb: np.ndarray, valid: np.ndarray):
    """Use HSV sectors without divisions or sensitivity to overall brightness."""
    r, g, b = rgb.transpose(2, 0, 1).astype(np.int16)
    value = np.maximum(np.maximum(r, g), b)
    chroma = value - np.minimum(np.minimum(r, g), b)
    saturation = 100 * chroma
    hue_rg = 100 * (g - b)
    hue_gr = 100 * (r - b)

    yield "ripe", (
        valid
        & (r == value)
        & (np.abs(hue_rg) <= 30 * chroma)
        & (saturation >= 55 * value)
        & (value >= 22)
    )

    yield "turning", (
        valid
        & (r == value)
        & (hue_rg > 30 * chroma)
        & (hue_rg <= 98 * chroma)
        & (saturation >= 68 * value)
        & (value >= 45)
    )

    yield "green", (
        valid
        & (g == value)
        & (hue_gr >= 20 * chroma)
        & (hue_gr <= 95 * chroma)
        & (saturation >= 50 * value)
        & (value >= 35)
    )


def _components(labels: np.ndarray, minimum: int = 25):
    """Skip fragments too small to support a reliable sphere fit."""
    counts = np.bincount(labels.ravel())
    for index, window in enumerate(ndimage.find_objects(labels), 1):
        if window is not None and counts[index] >= minimum:
            yield window, labels[window] == index


def _depth_labels(mask: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Connect neighbouring pixels only when their depths agree."""
    height, width = mask.shape
    graph = np.zeros((2 * height - 1, 2 * width - 1), dtype=bool)

    graph[::2, ::2] = mask

    graph[::2, 1::2] = (
        mask[:, :-1]
        & mask[:, 1:]
        & (np.abs(depth[:, :-1] - depth[:, 1:]) <= 0.004)
    )

    graph[1::2, ::2] = (
        mask[:-1, :]
        & mask[1:, :]
        & (np.abs(depth[:-1, :] - depth[1:, :]) <= 0.004)
    )

    labels, _ = ndimage.label(graph)
    return labels[::2, ::2]


def _split_touching(mask: np.ndarray, expected_radius: float):
    """Use distance-transform peaks as markers for touching cherries."""
    distance = ndimage.distance_transform_edt(
        np.pad(mask, 1, constant_values=False)
    )[1:-1, 1:-1]

    maxima = (
        mask
        & (distance == ndimage.maximum_filter(distance, size=3))
        & (distance >= max(1.0, 0.30 * expected_radius))
    )

    candidates = np.argwhere(maxima)

    if not len(candidates):
        yield np.nonzero(mask)
        return

    heights = distance[candidates[:, 0], candidates[:, 1]]
    separation_sq = (0.8 * expected_radius) ** 2
    seeds: list[np.ndarray] = []

    for index in np.argsort(-heights):
        point = candidates[index]

        if all(
            np.sum((point - seed) ** 2) >= separation_sq
            for seed in seeds
        ):
            seeds.append(point)

    if len(seeds) <= 1:
        yield np.nonzero(mask)
        return

    markers = np.zeros(mask.shape, dtype=np.int32)

    for index, (row, col) in enumerate(seeds, 1):
        markers[row, col] = index

    nearest = ndimage.distance_transform_edt(
        markers == 0,
        return_distances=False,
        return_indices=True,
    )

    regions = markers[nearest[0], nearest[1]]

    for index in range(1, len(seeds) + 1):
        rows, cols = np.nonzero(mask & (regions == index))
        if len(rows) >= 25:
            yield rows, cols


def _fit_sphere(
    points: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, int, float] | None:
    """Recover the centre from the visible surface and the known radius."""
    if len(points) < 25:
        return None

    squared_range = np.einsum("ij,ij->i", points, points)
    count = max(3, len(points) // 5)
    nearest = np.argpartition(squared_range, count - 1)[:count]

    front = points[nearest].mean(axis=0)
    front_range = np.linalg.norm(front)

    if front_range <= 0:
        return None

    ray = front / front_range
    centre = front + 0.5 * radius * ray

    for iteration in range(6):
        offset = centre - points
        distance = np.linalg.norm(offset, axis=1)
        residual = distance - radius

        if iteration == 3:
            keep = np.abs(residual) <= 0.003
            points = points[keep]
            offset = offset[keep]
            distance = distance[keep]
            residual = residual[keep]

            if len(points) < 25:
                return None

        jacobian = offset / np.maximum(distance[:, None], 1e-12)
        normal = jacobian.T @ jacobian
        gradient = jacobian.T @ residual

        try:
            step = np.linalg.solve(normal, gradient)
        except np.linalg.LinAlgError:
            return None

        centre -= step

        if not np.all(np.isfinite(centre)):
            return None

    residual = np.linalg.norm(points - centre, axis=1) - radius
    rms = float(np.sqrt(np.mean(residual ** 2)))

    if rms > 0.0025:
        return None

    centre_range = np.linalg.norm(centre)

    if centre_range <= 0 or centre[2] >= 0:
        return None

    ray = centre / centre_range

    if np.mean((centre - points) @ ray) <= 0:
        return None

    return centre, len(points), rms


def find_cherries(
    frame,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    *,
    radius: float = 0.0075,
    max_range: float = 0.95,
) -> list[CherryView]:
    """Locate visible cherries in the robot base frame."""
    depth = frame.depth
    valid = (depth > 0) & (depth <= max_range)
    focal = np.sqrt(frame.fx * frame.fy)
    cam_pos = np.asarray(cam_pos, dtype=float)
    cam_rot = np.asarray(cam_rot, dtype=float)
    views: list[CherryView] = []

    for ripeness, mask in _colour_masks(frame.rgb, valid):
        labels, _ = ndimage.label(mask)

        for window, component in _components(labels):
            local_depth = depth[window]
            depth_labels = _depth_labels(component, local_depth)

            for part_window, part in _components(depth_labels):
                part_depth = local_depth[part_window]
                expected_radius = focal * radius / np.median(part_depth[part])

                row_offset = window[0].start + part_window[0].start
                col_offset = window[1].start + part_window[1].start

                for rows, cols in _split_touching(part, expected_radius):
                    if len(rows) < 25:
                        continue

                    z = part_depth[rows, cols].astype(np.float64)
                    u = cols + col_offset
                    v = rows + row_offset

                    points = np.column_stack((
                        (u - frame.cx) * z / frame.fx,
                        -(v - frame.cy) * z / frame.fy,
                        -z,
                    ))

                    fitted = _fit_sphere(points, radius)

                    if fitted is None:
                        continue

                    centre, pixels, error = fitted

                    if np.linalg.norm(centre) > max_range:
                        continue

                    views.append(CherryView(
                        ripeness=ripeness,
                        position=cam_pos + cam_rot @ centre,
                        pixels=pixels,
                        fit_error=error,
                    ))

    unique: list[CherryView] = []

    for view in sorted(views, key=lambda item: item.pixels, reverse=True):
        if all(
            np.linalg.norm(view.position - other.position) >= 0.010
            for other in unique
        ):
            unique.append(view)

    return unique


def find_wood(frame, cam_pos: np.ndarray, cam_rot: np.ndarray, *, branch_radius: float = 0.004,
              max_range: float = 0.95, min_height: float = 0.2) -> np.ndarray:
    """Points on the axis of the visible branches, base frame: what the fingers must not close on."""
    rgb, depth = frame.rgb[::2, ::2].astype(np.int16), frame.depth[::2, ::2].astype(float)
    r, g, b = rgb.transpose(2, 0, 1)
    chroma = r - b
    brown = ((r >= g) & (g >= b) & (r >= 15) & (depth > 0) & (depth <= max_range)
             & (100 * (g - b) > 30 * chroma) & (100 * (g - b) < 65 * chroma)
             & (100 * chroma > 35 * r) & (100 * chroma < 68 * r))
    v, u = np.nonzero(brown)
    z = depth[v, u]
    points = np.column_stack(((2 * u - frame.cx) * z / frame.fx, -(2 * v - frame.cy) * z / frame.fy, -z))
    points *= 1.0 + branch_radius / np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-6)
    points = np.asarray(cam_pos) + points @ np.asarray(cam_rot).T
    points = points[points[:, 2] > min_height]
    if not len(points):
        return points
    _, first = np.unique(np.round(points / 0.004).astype(int), axis=0, return_index=True)
    return points[first]


@dataclass(eq=False)
class CherryEntry:
    id: int
    position: np.ndarray
    ripeness: str
    pixels: int
    done: bool = False
    _votes: dict[str, int] = field(default_factory=dict, repr=False)


class CherryMap:
    """Keep one record per cherry while observing from a parked base."""

    def __init__(self) -> None:
        self.entries: list[CherryEntry] = []
        self.wood = np.empty((0, 3))
        self._next_id = 1

    def add(self, views: list[CherryView]) -> None:
        for view in views:
            nearest = None
            best_distance = 0.009

            for entry in self.entries:
                distance = float(np.linalg.norm(entry.position - view.position))

                if distance <= best_distance:
                    nearest = entry
                    best_distance = distance

            if nearest is None:
                self.entries.append(CherryEntry(
                    id=self._next_id,
                    position=np.array(view.position, dtype=float, copy=True),
                    ripeness=view.ripeness,
                    pixels=view.pixels,
                    _votes={view.ripeness: view.pixels},
                ))
                self._next_id += 1
                continue

            total = nearest.pixels + view.pixels

            nearest.position = (
                nearest.position * nearest.pixels
                + view.position * view.pixels
            ) / total

            nearest.pixels = total
            nearest._votes[view.ripeness] = (
                nearest._votes.get(view.ripeness, 0) + view.pixels
            )
            nearest.ripeness = max(nearest._votes, key=nearest._votes.__getitem__)

    def ripe(self) -> list[CherryEntry]:
        return [
            entry for entry in self.entries
            if not entry.done and entry.ripeness == "ripe"
        ]

    def others(self, entry: CherryEntry) -> np.ndarray:
        return np.asarray([
            other.position
            for other in self.entries
            if other is not entry and not other.done
        ], dtype=float).reshape(-1, 3)

    def mark_done(self, entry: CherryEntry) -> None:
        entry.done = True

    def move(self, entry: CherryEntry, position: np.ndarray) -> None:
        entry.position = np.array(position, dtype=float, copy=True)

    def add_wood(self, points: np.ndarray) -> None:
        self.wood = np.concatenate((self.wood, points))

    def wood_near(self, position: np.ndarray, radius: float = 0.14) -> np.ndarray:
        return self.wood[np.linalg.norm(self.wood - position, axis=1) < radius]

    def clear(self) -> None:
        self.entries.clear()
        self.wood = np.empty((0, 3))
        self._next_id = 1
