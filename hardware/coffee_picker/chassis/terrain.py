"""Deterministic height-field test grounds for the terrain chassis."""

import numpy as np


RESOLUTION = 0.02
WHEELBASE = 0.88
TRACK = 0.68

DEFAULT_SIZE = (12.0, 8.0)
LONG_SIZE = (16.0, 8.0)

HUMP_HEIGHT = 0.30
HUMP_SPACING = 0.88
STEP_HEIGHT = 0.15

STONE_MIN_HEIGHT = 0.05
STONE_MAX_HEIGHT = 0.15

PIT_WIDTH = 0.60
PIT_DEPTH = 0.25
PATH_WIDTH = 1.20

GRAVITY = 9.81

TERRAINS = (
    "flat",
    "side_slope_20",
    "side_slope_25",
    "climb_30",
    "cross_axle",
    "step_150",
    "stones",
    "planting_pits",
    "coffee_row",
)

FRICTION = {
    "flat": 0.8,
    "side_slope_20": 0.8,
    "side_slope_25": 0.8,
    "climb_30": 0.9,
    "cross_axle": 0.8,
    "step_150": 0.8,
    "stones": 0.9,
    "planting_pits": 0.7,
    "coffee_row": 0.7,
}


def _grid(size):
    """Create a 20 mm grid centred on the terrain."""
    nx = round(size[0] / RESOLUTION) + 1
    ny = round(size[1] / RESOLUTION) + 1

    x = np.linspace(-size[0] / 2, size[0] / 2, nx)
    y = np.linspace(-size[1] / 2, size[1] / 2, ny)

    return np.meshgrid(x, y, indexing="xy")


def _smoothstep(t):
    """Return a smooth transition clamped to [0, 1]."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bump(x, y, cx, cy, rx, ry, height):
    """Create a compact, smooth elliptical obstacle."""
    r = np.sqrt(
        ((x - cx) / rx) ** 2
        + ((y - cy) / ry) ** 2
    )
    return height * (1.0 - _smoothstep(r))


def _slope(angle):
    """Convert a slope angle in degrees to rise per metre."""
    return np.tan(np.deg2rad(angle))


def _flat(x, y, rng):
    """Level reference ground."""
    return np.zeros_like(x)


def _side_slope(x, y, rng, angle):
    """Constant lateral slope."""
    return _slope(angle) * y


def _climb(x, y, rng):
    """Constant 30-degree longitudinal climb."""
    return _slope(30.0) * x


def _cross_axle(x, y, rng):
    """Alternating 300 mm humps at 880 mm longitudinal spacing."""
    h = np.zeros_like(x)

    centers = np.arange(-4.4, 4.41, HUMP_SPACING)

    for i, cx in enumerate(centers):
        cy = TRACK / 2 if i % 2 == 0 else -TRACK / 2

        h = np.maximum(
            h,
            _bump(
                x, y,
                cx, cy,
                0.34, 0.30,
                HUMP_HEIGHT,
            ),
        )

    return h


def _step(x, y, rng):
    """Single 150 mm step crossing the travel direction."""
    return STEP_HEIGHT * (x >= 0.0).astype(float)


def _stones(x, y, rng):
    """Seeded scattered stones with heights of 50–150 mm."""
    h = np.zeros_like(x)

    for _ in range(100):
        cx = rng.uniform(-5.4, 5.4)
        cy = rng.uniform(-3.5, 3.5)

        radius = rng.uniform(0.10, 0.28)
        height = rng.uniform(
            STONE_MIN_HEIGHT,
            STONE_MAX_HEIGHT,
        )

        h = np.maximum(
            h,
            _bump(
                x, y,
                cx, cy,
                radius,
                radius * rng.uniform(0.7, 1.3),
                height,
            ),
        )

    return h


def _planting_pits(x, y, rng):
    """Coffee planting pits beside a 1.2 m hillside path."""
    h = _slope(10.0) * y

    for cx in np.arange(-5.0, 5.01, 1.6):
        for cy in (-1.15, 1.15):
            # Flat-bottomed 600 mm pits with narrow sloping edges.
            distance = np.maximum(
                np.abs(x - cx),
                np.abs(y - cy),
            )

            depth = PIT_DEPTH * (
                1.0 - _smoothstep(
                    (distance - 0.24) / 0.06
                )
            )

            h -= depth

    return h


def _coffee_row(x, y, rng):
    """Terraced coffee row with variable slopes, roots and ruts."""
    # The longitudinal gradient varies smoothly between
    # uphill and downhill sections, from 5 to 20 degrees.
    phase = 2.0 * np.pi * (x + 6.0) / 12.0

    longitudinal_slope = (
        _slope(12.5)
        + _slope(7.5) * np.sin(phase)
    )

    # Integrate the local slope along x.
    dx = RESOLUTION
    base = np.cumsum(longitudinal_slope, axis=1) * dx
    base -= base[:, :1]

    # Alternating transverse hillside slopes.
    lateral_angle = (
        12.5 + 7.5 * np.sin(phase + 0.8)
    )

    lateral = np.tan(
        np.deg2rad(lateral_angle)
    ) * y * np.sin(phase * 0.5)

    h = base + lateral

    # Terraces interrupt the natural hillside.
    for cx in (-4.0, 0.0, 4.0):
        terrace = 0.12 * np.tanh((x - cx) / 0.35)
        h -= terrace

    # Two wheel-track ruts.
    for cy in (-TRACK / 2, TRACK / 2):
        offset = 0.07 * np.sin(1.3 * x + cy)

        rut = 0.09 * np.exp(
            -0.5 * ((y - cy - offset) / 0.11) ** 2
        )

        h -= rut

    # Roots cross the row at irregular intervals.
    for cx in (-4.7, -2.6, -0.8, 1.4, 3.3, 5.1):
        angle = rng.uniform(-0.35, 0.35)

        distance = (
            x - cx - angle * y
        )

        root = rng.uniform(0.04, 0.10) * np.exp(
            -0.5 * (distance / 0.075) ** 2
        )

        root *= np.exp(
            -0.5 * (y / 1.4) ** 4
        )

        h += root

    # Small irregularities in the travelled strip.
    noise = (
        0.015 * np.sin(5.1 * x + 2.7 * y)
        + 0.010 * np.sin(8.3 * x - 4.1 * y)
    )

    h += noise * np.exp(-0.5 * (y / 1.2) ** 4)

    return h


def make(name, seed=0):
    """Return heights, size, start pose, goal and friction.

    Heights are metres on a 20 mm grid, indexed [y, x].
    Size is (x_length, y_length) in metres.
    Start pose is (x, y, yaw) with yaw in radians.
    Goal is (x, y).
    Friction is the dimensionless sliding coefficient.

    The returned height field is shifted to nonnegative
    elevations for MuJoCo height-field compatibility.
    """
    if name not in TERRAINS:
        raise ValueError(
            f"Unknown terrain {name!r}. "
            f"Choose from: {', '.join(TERRAINS)}"
        )

    rng = np.random.default_rng(seed)

    size = (
        LONG_SIZE
        if name == "coffee_row"
        else DEFAULT_SIZE
    )

    x, y = _grid(size)

    if name == "flat":
        h = _flat(x, y, rng)

    elif name == "side_slope_20":
        h = _side_slope(x, y, rng, 20.0)

    elif name == "side_slope_25":
        h = _side_slope(x, y, rng, 25.0)

    elif name == "climb_30":
        h = _climb(x, y, rng)

    elif name == "cross_axle":
        h = _cross_axle(x, y, rng)

    elif name == "step_150":
        h = _step(x, y, rng)

    elif name == "stones":
        h = _stones(x, y, rng)

    elif name == "planting_pits":
        h = _planting_pits(x, y, rng)

    else:
        h = _coffee_row(x, y, rng)

    h = np.asarray(h, dtype=np.float64)
    h -= h.min()

    h = np.ascontiguousarray(h)

    start = (-size[0] / 2 + 1.0, 0.0, 0.0)
    goal = (size[0] / 2 - 1.0, 0.0)

    return (
        h,
        size,
        start,
        goal,
        FRICTION[name],
    )


def _sample_height(h, size, x, y):
    """Bilinearly sample terrain height at world coordinates."""
    nx = h.shape[1]
    ny = h.shape[0]

    u = (x + size[0] / 2) / RESOLUTION
    v = (y + size[1] / 2) / RESOLUTION

    u = np.clip(u, 0.0, nx - 1.0)
    v = np.clip(v, 0.0, ny - 1.0)

    i0 = np.floor(u).astype(int)
    j0 = np.floor(v).astype(int)

    i1 = np.minimum(i0 + 1, nx - 1)
    j1 = np.minimum(j0 + 1, ny - 1)

    a = u - i0
    b = v - j0

    return (
        (1 - a) * (1 - b) * h[j0, i0]
        + a * (1 - b) * h[j0, i1]
        + (1 - a) * b * h[j1, i0]
        + a * b * h[j1, i1]
    )


def _max_slope(h):
    """Return maximum adjacent-cell slope in degrees."""
    gx = np.diff(h, axis=1) / RESOLUTION
    gy = np.diff(h, axis=0) / RESOLUTION

    # Cell-centred gradient using adjacent face slopes.
    sx = 0.5 * (gx[:-1, :] + gx[1:, :])
    sy = 0.5 * (gy[:, :-1] + gy[:, 1:])

    magnitude = np.hypot(sx, sy)

    return float(np.rad2deg(np.arctan(magnitude.max())))


def _max_wheel_difference(h, size):
    """Find maximum four-wheel elevation spread over valid poses."""
    half_l = WHEELBASE / 2
    half_w = TRACK / 2

    # Test the complete height field at 20 mm increments.
    # Include both forward and reverse orientations.
    xs = np.arange(
        -size[0] / 2 + half_l,
        size[0] / 2 - half_l + RESOLUTION / 2,
        RESOLUTION,
    )

    ys = np.arange(
        -size[1] / 2 + half_w,
        size[1] / 2 - half_w + RESOLUTION / 2,
        RESOLUTION,
    )

    xx, yy = np.meshgrid(xs, ys)

    corners = (
        (half_l, half_w),
        (half_l, -half_w),
        (-half_l, half_w),
        (-half_l, -half_w),
    )

    heights = np.stack(
        [
            _sample_height(
                h,
                size,
                xx + dx,
                yy + dy,
            )
            for dx, dy in corners
        ],
        axis=0,
    )

    difference = (
        heights.max(axis=0)
        - heights.min(axis=0)
    )

    return float(difference.max())


if __name__ == "__main__":
    print(
        f"{'Terrain':<20}"
        f"{'Size (m)':<16}"
        f"{'Max slope':>12}"
        f"{'Wheel diff':>14}"
    )

    print("-" * 62)

    for terrain_name in TERRAINS:
        heights, terrain_size, start, goal, friction = make(
            terrain_name,
            seed=0,
        )

        slope = _max_slope(heights)
        wheel_difference = _max_wheel_difference(
            heights,
            terrain_size,
        )

        size_text = (
            f"{terrain_size[0]:.1f}"
            f" x {terrain_size[1]:.1f}"
        )

        print(
            f"{terrain_name:<20}"
            f"{size_text:<16}"
            f"{slope:>11.1f}°"
            f"{wheel_difference * 1000:>12.0f} mm"
        )
