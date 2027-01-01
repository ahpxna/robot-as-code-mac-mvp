"""Closed-loop four-wheel-leg body levelling controller.

Coordinates: x forward, y left, z up.
Roll > 0: left side up.
Pitch > 0: nose down.
Angles: degrees. Heights: mm.
Leg order: FL, FR, RL, RR.
"""

import warnings

import numpy as np


LEG_MIN_MM = -174.0
LEG_MAX_MM = 126.0
LEG_RATE_MM_S = 60.0

TRACK_MM = 680.0
WHEELBASE_MM = 880.0

LOAD_FREEZE_RATIO = 0.15
TILT_FILTER_TIME_S = 0.08
TILT_DEADBAND_DEG = 0.5

WARP_GAIN_MM_S = LEG_RATE_MM_S
WARP_PRIORITY_MM = 100.0

LEG_LEFT = np.array([1.0, -1.0, 1.0, -1.0])
LEG_REAR = np.array([-1.0, -1.0, 1.0, 1.0])
WARP_VECTOR = np.array([1.0, -1.0, -1.0, 1.0])

LEG_X_MM = np.array([440.0, 440.0, -440.0, -440.0])
LEG_Y_MM = np.array([340.0, -340.0, 340.0, -340.0])


def _vector(value, length):
    """Convert sensor data into a finite vector."""
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None

    if result.shape != (length,) or not np.all(np.isfinite(result)):
        return None

    return result.copy()


def _terrain_slopes(roll, pitch, heights):
    """Estimate ground-plane differences using measured leg positions."""
    left = float(np.mean(heights[[0, 2]]))
    right = float(np.mean(heights[[1, 3]]))
    front = float(np.mean(heights[[0, 1]]))
    rear = float(np.mean(heights[[2, 3]]))

    a = TRACK_MM * np.tan(np.deg2rad(roll)) + left - right
    p = WHEELBASE_MM * np.tan(np.deg2rad(pitch)) + rear - front

    return float(a), float(p)


def _fit_plane(a, p, available=300.0):
    """Preserve the A/P ratio while fitting the travel envelope."""
    span = abs(a) + abs(p)

    if span > available and span > 0.0:
        scale = available / span
        a *= scale
        p *= scale

    return float(a), float(p)


def _target_heights(a, p, warp=0.0):
    """Build a maximum-mean-height command inside the travel envelope."""
    combined = (
        0.5 * a * LEG_LEFT
        + 0.5 * p * LEG_REAR
        + 0.5 * warp * WARP_VECTOR
    )

    combined -= np.mean(combined)

    return LEG_MAX_MM - np.max(combined) + combined


def _plane_heights(roll_deg, pitch_deg):
    """Generate the four terrain heights of an inclined plane."""
    return (
        LEG_Y_MM * np.tan(np.deg2rad(roll_deg))
        + LEG_X_MM * np.tan(np.deg2rad(pitch_deg))
    )


def _plane_attitude(ground, heights):
    """Calculate the residual body attitude."""
    residual = np.asarray(ground, dtype=float) - np.asarray(
        heights, dtype=float
    )

    left = float(np.mean(residual[[0, 2]]))
    right = float(np.mean(residual[[1, 3]]))
    front = float(np.mean(residual[[0, 1]]))
    rear = float(np.mean(residual[[2, 3]]))

    roll = np.rad2deg(np.arctan((left - right) / TRACK_MM))
    pitch = np.rad2deg(np.arctan((rear - front) / WHEELBASE_MM))

    return float(roll), float(pitch)


class Leveler:
    """Four-wheel-leg levelling with independent plane and warp control."""

    def __init__(self):
        self._command = np.zeros(4, dtype=float)
        self._filtered_slopes = np.zeros(2, dtype=float)
        self._initialized = False
        self._warp_mm = 0.0
        self._warning = None

    @property
    def desired_heights(self):
        """Return the most recent commanded wheel heights."""
        return self._command.copy()

    @property
    def warning(self):
        """Return the current sensor or safety warning."""
        return self._warning

    def _hold(self, message):
        """Hold the last valid command."""
        if self._warning != message:
            warnings.warn(message, RuntimeWarning, stacklevel=3)

        self._warning = message
        return self._command.copy()

    def step(
        self,
        dt,
        roll,
        pitch,
        roll_rate,
        pitch_rate,
        leg_heights,
        wheel_loads,
        cog_offset_xy,
        driving: bool,
        *, clearance_rise_mm=None, stable_rise_mm=0.0,
    ):
        """Return rate-limited wheel-height commands in millimetres."""
        try:
            values = np.asarray(
                [dt, roll, pitch, roll_rate, pitch_rate],
                dtype=float,
            )
        except (TypeError, ValueError, OverflowError):
            return self._hold("Leveler: invalid attitude or timestep.")

        if not np.all(np.isfinite(values)) or dt <= 0.0:
            return self._hold("Leveler: invalid attitude or timestep.")

        dt, roll, pitch, roll_rate, pitch_rate = map(float, values)

        heights = _vector(leg_heights, 4)
        loads = _vector(wheel_loads, 4)
        cog = _vector(cog_offset_xy, 2)

        if heights is None or loads is None or cog is None:
            return self._hold("Leveler: invalid sensor vectors.")

        if np.any(
            (heights < LEG_MIN_MM - 1e-6)
            | (heights > LEG_MAX_MM + 1e-6)
        ):
            return self._hold("Leveler: measured leg position outside travel.")

        if np.any(loads < 0.0) or float(np.sum(loads)) <= 0.0:
            return self._hold("Leveler: invalid wheel loads.")

        mean_load = float(np.mean(loads))
        underloaded = loads < LOAD_FREEZE_RATIO * mean_load

        self._warning = None

        a, p = _terrain_slopes(roll, pitch, heights)

        measured = np.array([a, p])

        if not self._initialized:
            self._filtered_slopes = measured.copy()
            self._initialized = True
        else:
            alpha = 1.0 - np.exp(-dt / TILT_FILTER_TIME_S)
            self._filtered_slopes += alpha * (
                measured - self._filtered_slopes
            )

        a, p = map(float, self._filtered_slopes)

        if abs(a) <= TRACK_MM * np.tan(np.deg2rad(TILT_DEADBAND_DEG)):
            a = 0.0

        if abs(p) <= WHEELBASE_MM * np.tan(np.deg2rad(TILT_DEADBAND_DEG)):
            p = 0.0

        diagonal_fl_rr = float(loads[0] + loads[3])
        diagonal_fr_rl = float(loads[1] + loads[2])
        total_load = diagonal_fl_rr + diagonal_fr_rl

        # Positive D means FL/RR carry more load.
        # Positive W raises FL/RR relative to the body, unloading them.
        d = (diagonal_fl_rr - diagonal_fr_rl) / total_load
        proposed_warp = self._warp_mm + WARP_GAIN_MM_S * d * dt

        # Reserve travel for unload recovery, and let warp use any unused
        # plane travel. Keep the reservation until the correction unwinds.
        travel = LEG_MAX_MM - LEG_MIN_MM
        priority = min(abs(self._warp_mm), WARP_PRIORITY_MM)
        if np.any(underloaded):
            priority = WARP_PRIORITY_MM
        a, p = _fit_plane(a, p, travel - priority)
        warp_limit = max(0.0, travel - abs(a) - abs(p))

        # Anti-windup: reject integration farther into saturation.
        if not (
            proposed_warp > warp_limit and d > 0.0
        ) and not (
            proposed_warp < -warp_limit and d < 0.0
        ):
            self._warp_mm = float(
                np.clip(proposed_warp, -warp_limit, warp_limit)
            )
        else:
            self._warp_mm = float(
                np.clip(self._warp_mm, -warp_limit, warp_limit)
            )

        target = _target_heights(a, p, self._warp_mm)

        if clearance_rise_mm is not None:
            # A common shift preserves plane/warp; negative h raises the body.
            lowering = float(np.mean(target - heights))
            shift = max(0.0, min(
                lowering + clearance_rise_mm,
                lowering + stable_rise_mm,
                float(np.min(target)) - LEG_MIN_MM,
            ))
            target -= shift

        # Enforce active travel after the common-mode adjustment.
        target = np.clip(target, LEG_MIN_MM, LEG_MAX_MM)

        # Scale the whole move so intermediate commands preserve its geometry.
        maximum_change = LEG_RATE_MM_S * dt
        delta = target - heights
        peak_change = float(np.max(np.abs(delta)))
        if peak_change > maximum_change:
            delta *= maximum_change / peak_change
        desired = heights + delta
        desired = np.clip(desired, LEG_MIN_MM, LEG_MAX_MM)

        self._command = desired.copy()

        return desired.copy()


def _closed_loop_test(name, terrain_roll, terrain_pitch):
    """Test levelling against a four-post inclined-plane plant."""
    controller = Leveler()
    ground = _plane_heights(terrain_roll, terrain_pitch)
    heights = np.zeros(4)

    loads = np.full(4, 180.0 * 9.81 / 4.0)
    dt = 0.02

    for _ in range(30000):
        roll, pitch = _plane_attitude(ground, heights)

        if abs(roll) < 0.001 and abs(pitch) < 0.001:
            break

        desired = controller.step(
            dt, roll, pitch, 0.0, 0.0,
            heights, loads, (0.0, 0.0), False,
        )

        assert np.all(np.isfinite(desired))
        assert np.all(desired >= LEG_MIN_MM - 1e-9)
        assert np.all(desired <= LEG_MAX_MM + 1e-9)
        assert np.max(np.abs(desired - heights)) <= LEG_RATE_MM_S * dt + 1e-9

        heights = desired

    roll, pitch = _plane_attitude(ground, heights)

    print(
        f"{name}: roll={roll:.3f} deg, "
        f"pitch={pitch:.3f} deg, "
        f"heights={np.round(heights, 2).tolist()} mm"
    )

    if abs(terrain_roll) == 20.0:
        assert abs(roll) < 0.5

    if abs(terrain_roll) == 25.0:
        assert abs(roll - 1.44) < 0.1
        assert abs(np.max(heights) - 126.0) < 0.1
        assert abs(np.min(heights) + 174.0) < 0.1

    if terrain_pitch == 30.0:
        # The four-post fixture fixes the horizontal wheelbase at 880 mm.
        # The uncompensated height difference gives a nose-up pitch.
        assert abs(pitch + 13.3) < 0.3

    return roll, pitch, heights


def _test_first_step():
    """Verify plane correction signs and travel allocation."""
    a, p = _terrain_slopes(20.0, 0.0, np.zeros(4))

    assert a > 0.0
    assert abs(p) < 1e-9

    target = _target_heights(a, p)

    assert target[0] > target[1]
    assert target[2] > target[3]
    assert abs(np.max(target) - LEG_MAX_MM) < 1e-9

    a25 = TRACK_MM * np.tan(np.deg2rad(25.0))
    a25, _ = _fit_plane(a25, 0.0)

    target25 = _target_heights(a25, 0.0)

    assert abs(target25[0] - 126.0) < 1e-9
    assert abs(target25[1] + 174.0) < 1e-9

    print("Plane sign and range checks passed.")


def _test_warp_mode():
    """Verify diagonal correction, plane independence and anti-windup."""
    controller = Leveler()
    heights = np.full(4, LEG_MAX_MM)
    loads = np.array([100.0, 1000.0, 1000.0, 100.0])

    desired = controller.step(
        0.02, 0.0, 0.0, 0.0, 0.0,
        heights, loads, (0.0, 0.0), False,
    )

    assert desired[0] < desired[1]
    assert desired[3] < desired[2]

    assert abs(np.mean(desired[[0, 2]]) - np.mean(desired[[1, 3]])) < 1e-9
    assert abs(np.mean(desired[[0, 1]]) - np.mean(desired[[2, 3]])) < 1e-9

    assert np.max(np.abs(desired - heights)) <= LEG_RATE_MM_S * 0.02 + 1e-9

    controller._warp_mm = LEG_MIN_MM - LEG_MAX_MM
    before = controller._warp_mm

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        controller.step(
            0.02, 0.0, 0.0, 0.0, 0.0,
            desired, loads, (0.0, 0.0), False,
        )

    assert abs(controller._warp_mm - before) < 1e-9

    print("Warp direction and anti-windup checks passed.")


def _test_diagonal_humps():
    """Test diagonal terrain without allowing body tilt to masquerade as warp."""
    stiffness = 8.2
    weight = 180.0 * 9.81

    def wheel_loads(residual):
        # Solve vertical equilibrium with compression-only springs.
        contact = np.ones(4, dtype=bool)
        for _ in range(4):
            body_height = np.mean(residual[contact]) - weight / (
                stiffness * np.count_nonzero(contact)
            )
            loads = stiffness * np.maximum(residual - body_height, 0.0)
            contact = loads > 0.0
        return loads

    for hump in (150.0, 300.0):
        controller = Leveler()
        heights = np.zeros(4)
        ground = np.array([hump, 0.0, 0.0, hump])

        for _ in range(3000):
            roll, pitch = _plane_attitude(ground, heights)
            loads = wheel_loads(ground - heights)
            heights = controller.step(
                0.02, roll, pitch, 0.0, 0.0,
                heights, loads, (0.0, 0.0), False,
            )

        roll, pitch = _plane_attitude(ground, heights)
        loads = wheel_loads(ground - heights)
        print(
            f"Diagonal humps {hump:.0f} mm: roll={roll:.3f}, "
            f"pitch={pitch:.3f}, loads={np.round(loads, 1).tolist()}"
        )
        assert abs(roll) < 2.0
        assert abs(pitch) < 2.0
        assert np.all(loads > 0.5 * np.mean(loads))


def _test_sensor_failure():
    """Invalid sensor measurements must preserve the previous command."""
    controller = Leveler()
    heights = np.zeros(4)
    loads = np.full(4, 180.0 * 9.81 / 4.0)

    valid = controller.step(
        0.02, 0.0, 0.0, 0.0, 0.0,
        heights, loads, (0.0, 0.0), False,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for result in (
            controller.step(
                0.02, np.nan, 0.0, 0.0, 0.0,
                heights, loads, (0.0, 0.0), False,
            ),
            controller.step(
                0.02, 0.0, 0.0, 0.0, 0.0,
                None, loads, (0.0, 0.0), False,
            ),
            controller.step(
                0.02, 0.0, 0.0, 0.0, 0.0,
                heights, np.zeros(4), (0.0, 0.0), False,
            ),
        ):
            assert np.array_equal(result, valid)

    assert controller.warning is not None
    print("Sensor hold checks passed.")


if __name__ == "__main__":
    _test_first_step()

    _closed_loop_test("Side slope 20", 20.0, 0.0)
    _closed_loop_test("Side slope 25", 25.0, 0.0)
    _closed_loop_test("Climb 30", 0.0, 30.0)

    _test_warp_mode()
    _test_diagonal_humps()
    _test_sensor_failure()

    print("Leveling tests passed.")
