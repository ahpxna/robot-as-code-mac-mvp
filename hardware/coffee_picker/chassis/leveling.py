"""Quasi-static body levelling controller for a four-wheel-leg chassis."""

import warnings

import numpy as np


LEG_MIN_MM = -174.0
LEG_MAX_MM = 126.0
LEG_RATE_MM_S = 60.0

WHEELBASE_MM = 880.0
TRACK_MM = 680.0

LOAD_FREEZE_RATIO = 0.15
LOAD_BALANCE_GAIN = 0.10
LOAD_BALANCE_LIMIT_MM = 12.0

MAX_STANDING_TILT_DEG = 2.0
MAX_DRIVING_TILT_DEG = 5.0

ROLL_GAIN = 0.8
PITCH_GAIN = 0.8
ROLL_RATE_GAIN = 0.15
PITCH_RATE_GAIN = 0.15

COG_MARGIN_MIN_MM = 40.0
COG_MARGIN_TARGET_MM = 80.0
COG_MARGIN_GAIN = 0.5

TILT_FILTER_TIME_S = 0.15
COMMAND_DEADBAND_MM = 0.25
SENSOR_WARNING_INTERVAL = 1

LEG_X_MM = np.array(
    [440.0, 440.0, -440.0, -440.0],
    dtype=float,
)

LEG_Y_MM = np.array(
    [340.0, -340.0, 340.0, -340.0],
    dtype=float,
)

CORNER_SIGNS = np.column_stack(
    (
        LEG_Y_MM / (TRACK_MM / 2.0),
        LEG_X_MM / (WHEELBASE_MM / 2.0),
    )
)


def _finite_vector(value, length):
    """Return a finite vector or None."""
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None

    if array.shape != (length,) or not np.all(np.isfinite(array)):
        return None

    return array


def _support_margin(loads, cog_xy):
    """Estimate a conservative load-weighted support margin in millimetres."""
    total = float(np.sum(loads))

    if total <= 0.0:
        return -np.inf

    x, y = cog_xy

    front = float(loads[0] + loads[1]) / total
    rear = float(loads[2] + loads[3]) / total
    left = float(loads[0] + loads[2]) / total
    right = float(loads[1] + loads[3]) / total

    margins = (
        WHEELBASE_MM * front - x,
        WHEELBASE_MM * rear + x,
        TRACK_MM * left - y,
        TRACK_MM * right + y,
    )

    return float(min(margins))


def _load_balance_correction(loads):
    """Return bounded zero-mean corrections for uneven wheel loading."""
    mean_load = float(np.mean(loads))

    if mean_load <= 0.0:
        return np.zeros(4, dtype=float)

    error = (mean_load - loads) / mean_load
    correction = LOAD_BALANCE_GAIN * LOAD_BALANCE_LIMIT_MM * error

    correction -= np.mean(correction)

    return np.clip(
        correction,
        -LOAD_BALANCE_LIMIT_MM,
        LOAD_BALANCE_LIMIT_MM,
    )


def _lowest_feasible_mean(corrections):
    """Find the lowest body position compatible with all leg limits."""
    return float(LEG_MAX_MM - np.max(corrections))


def _fit_corrections(corrections):
    """Scale differential travel to fit the available static range."""
    correction = np.asarray(corrections, dtype=float).copy()
    correction -= np.mean(correction)

    span = float(np.ptp(correction))
    available = LEG_MAX_MM - LEG_MIN_MM

    if span > available:
        correction *= available / span

    return correction


def _terrain_heights(roll_deg, pitch_deg, stone_mm=0.0):
    """Generate wheel-ground heights for a quasi-static terrain plane."""
    roll = np.deg2rad(roll_deg)
    pitch = np.deg2rad(pitch_deg)

    ground = (
        LEG_Y_MM * np.tan(roll)
        - LEG_X_MM * np.tan(pitch)
    )

    ground = ground.astype(float, copy=True)
    ground[0] += stone_mm

    return ground


class Leveler:
    """Control static wheel heights while preserving support and traction."""

    def __init__(self):
        self._command = np.full(4, LEG_MAX_MM, dtype=float)
        self._filtered_tilt = np.zeros(2, dtype=float)
        self._initialized = False
        self._warning_active = False
        self._last_warning = None

    @property
    def desired_heights(self):
        """Return the latest commanded static wheel heights."""
        return self._command.copy()

    @property
    def warning(self):
        """Return the current safety warning, if any."""
        return self._last_warning

    def _warn(self, message):
        """Emit a warning once per continuous fault condition."""
        if not self._warning_active or message != self._last_warning:
            warnings.warn(message, RuntimeWarning, stacklevel=3)

        self._warning_active = True
        self._last_warning = message

    def _clear_warning(self):
        """Clear the active safety warning."""
        self._warning_active = False
        self._last_warning = None

    def _hold(self, message):
        """Hold the last valid command on unsafe input."""
        self._warn(message)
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
    ):
        """Return four rate-limited static wheel positions in millimetres."""
        try:
            dt = float(dt)
            roll = float(roll)
            pitch = float(pitch)
            roll_rate = float(roll_rate)
            pitch_rate = float(pitch_rate)
        except (TypeError, ValueError, OverflowError):
            return self._hold("Leveler: invalid attitude or timestep.")

        heights = _finite_vector(leg_heights, 4)
        loads = _finite_vector(wheel_loads, 4)
        cog = _finite_vector(cog_offset_xy, 2)

        if (
            not np.all(
                np.isfinite(
                    [dt, roll, pitch, roll_rate, pitch_rate]
                )
            )
            or dt <= 0.0
            or heights is None
            or loads is None
            or cog is None
        ):
            return self._hold("Leveler: sensor failure; holding position.")

        if (
            np.any(loads < 0.0)
            or np.mean(loads) <= 0.0
        ):
            return self._hold(
                "Leveler: invalid wheel loads; holding position."
            )

        if np.any(
            (heights < LEG_MIN_MM)
            | (heights > LEG_MAX_MM)
        ):
            return self._hold(
                "Leveler: leg position outside static limits."
            )

        mean_load = float(np.mean(loads))
        minimum_load = float(np.min(loads))

        if minimum_load < LOAD_FREEZE_RATIO * mean_load:
            return self._hold(
                "Leveler: wheel load below 15% of mean; "
                "levelling frozen to protect stability."
            )

        margin = _support_margin(loads, cog)

        if margin < COG_MARGIN_MIN_MM:
            return self._hold(
                "Leveler: insufficient support margin; "
                "holding position."
            )

        self._clear_warning()

        measured_tilt = np.array([roll, pitch], dtype=float)

        if not self._initialized:
            self._command = heights.copy()
            self._filtered_tilt = measured_tilt.copy()
            self._initialized = True
        else:
            alpha = dt / (TILT_FILTER_TIME_S + dt)
            self._filtered_tilt += alpha * (
                measured_tilt - self._filtered_tilt
            )

        filtered_roll, filtered_pitch = self._filtered_tilt

        predicted_roll = (
            ROLL_GAIN * filtered_roll
            + ROLL_RATE_GAIN * roll_rate
        )

        predicted_pitch = (
            PITCH_GAIN * filtered_pitch
            + PITCH_RATE_GAIN * pitch_rate
        )

        roll_limit = (
            MAX_DRIVING_TILT_DEG
            if driving
            else MAX_STANDING_TILT_DEG
        )

        predicted_roll = float(
            np.clip(predicted_roll, -roll_limit, roll_limit)
        )

        predicted_pitch = float(
            np.clip(predicted_pitch, -roll_limit, roll_limit)
        )

        roll_rad = np.deg2rad(predicted_roll)
        pitch_rad = np.deg2rad(predicted_pitch)

        corrections = (
            -LEG_Y_MM * np.tan(roll_rad)
            + LEG_X_MM * np.tan(pitch_rad)
        )

        if margin < COG_MARGIN_TARGET_MM:
            stability_factor = np.clip(
                (margin - COG_MARGIN_MIN_MM)
                / (COG_MARGIN_TARGET_MM - COG_MARGIN_MIN_MM),
                0.0,
                1.0,
            )

            corrections *= (
                COG_MARGIN_GAIN
                + (1.0 - COG_MARGIN_GAIN) * stability_factor
            )

        load_correction = _load_balance_correction(loads)

        if driving:
            load_correction *= 0.5

        corrections += load_correction
        corrections = _fit_corrections(corrections)

        mean_height = _lowest_feasible_mean(corrections)
        target = mean_height + corrections

        target = np.clip(
            target,
            LEG_MIN_MM,
            LEG_MAX_MM,
        )

        max_step = LEG_RATE_MM_S * dt

        delta = np.clip(
            target - heights,
            -max_step,
            max_step,
        )

        delta[np.abs(delta) < COMMAND_DEADBAND_MM] = 0.0

        desired = np.clip(
            heights + delta,
            LEG_MIN_MM,
            LEG_MAX_MM,
        )

        self._command = desired.copy()

        return desired


def _simulate_case(
    name,
    roll_deg,
    pitch_deg,
    stone_mm=0.0,
):
    """Exercise the controller on a simple quasi-static terrain case."""
    controller = Leveler()

    ground = _terrain_heights(
        roll_deg,
        pitch_deg,
        stone_mm,
    )

    heights = np.full(4, LEG_MAX_MM, dtype=float)
    loads = np.full(4, 230.0 * 9.81 / 4.0, dtype=float)

    dt = 0.05
    steps = 400

    for _ in range(steps):
        desired = controller.step(
            dt=dt,
            roll=roll_deg,
            pitch=pitch_deg,
            roll_rate=0.0,
            pitch_rate=0.0,
            leg_heights=heights,
            wheel_loads=loads,
            cog_offset_xy=(0.0, 0.0),
            driving=False,
        )

        assert desired.shape == (4,)
        assert np.all(np.isfinite(desired))
        assert np.all(desired >= LEG_MIN_MM - 1e-9)
        assert np.all(desired <= LEG_MAX_MM + 1e-9)

        assert np.max(np.abs(desired - heights)) <= (
            LEG_RATE_MM_S * dt + 1e-9
        )

        heights = desired

    residual = ground + heights
    residual -= np.mean(residual)

    print(
        f"{name}: "
        f"legs={np.round(heights, 1).tolist()} mm, "
        f"residual={np.round(residual, 1).tolist()} mm"
    )

    assert np.all(np.isfinite(residual))

    return controller, heights, residual


def _test_sensor_failure():
    """Verify that invalid sensor data holds the previous command."""
    controller = Leveler()

    loads = np.full(4, 500.0)
    heights = np.full(4, 126.0)

    valid = controller.step(
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        heights,
        loads,
        (0.0, 0.0),
        False,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        invalid = controller.step(
            0.1,
            np.nan,
            0.0,
            0.0,
            0.0,
            heights,
            loads,
            (0.0, 0.0),
            False,
        )

        unloaded = controller.step(
            0.1,
            0.0,
            0.0,
            0.0,
            0.0,
            heights,
            np.array([10.0, 500.0, 500.0, 500.0]),
            (0.0, 0.0),
            False,
        )

    assert np.array_equal(invalid, valid)
    assert np.array_equal(unloaded, valid)


if __name__ == "__main__":
    _simulate_case(
        "Side slope 25 deg",
        roll_deg=25.0,
        pitch_deg=0.0,
    )

    _simulate_case(
        "Climb 20 deg",
        roll_deg=0.0,
        pitch_deg=20.0,
    )

    _simulate_case(
        "150 mm stone at FL",
        roll_deg=0.0,
        pitch_deg=0.0,
        stone_mm=150.0,
    )

    _test_sensor_failure()

    print("Leveler quasi-static tests passed.")
