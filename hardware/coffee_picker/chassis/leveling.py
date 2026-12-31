"""Closed-loop four-wheel-leg body levelling controller.

Coordinate convention: x forward, y left, z up; right-handed.
Roll > 0 means the left side is up.
Pitch > 0 means the nose is down.
Attitude inputs and angular rates are in degrees and degrees/second.
Leg height > 0 means the wheel moves up relative to the body.
Therefore positive roll requires LEFT leg heights greater than RIGHT,
and positive pitch requires REAR leg heights greater than FRONT.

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
MIN_SUPPORT_MARGIN_MM = 40.0

TILT_DEADBAND_DEG = 0.5
MAX_STANDING_TILT_DEG = 2.0
MAX_DRIVING_TILT_DEG = 5.0

ROLL_RATE_GAIN = 0.0
PITCH_RATE_GAIN = 0.0

TILT_FILTER_TIME_S = 0.08

POSITION_GAIN = 1.0
COMMAND_DEADBAND_MM = 0.05

LOAD_BALANCE_GAIN = 0.0
LOAD_BALANCE_LIMIT_MM = 0.0

COG_MARGIN_TARGET_MM = 80.0

LEG_LEFT = np.array([1.0, -1.0, 1.0, -1.0])
LEG_REAR = np.array([-1.0, -1.0, 1.0, 1.0])

LEG_X_MM = np.array([440.0, 440.0, -440.0, -440.0])
LEG_Y_MM = np.array([340.0, -340.0, 340.0, -340.0])


def _vector(value, length):
    """Convert input to a finite vector."""
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None

    if result.shape != (length,) or not np.all(np.isfinite(result)):
        return None

    return result.copy()


def _support_margin(loads, cog):
    """Estimate conservative support margin from wheel reactions."""
    total = float(np.sum(loads))

    if total <= 0.0:
        return -np.inf

    x, y = cog

    front = (loads[0] + loads[1]) / total
    rear = (loads[2] + loads[3]) / total
    left = (loads[0] + loads[2]) / total
    right = (loads[1] + loads[3]) / total

    return float(
        min(
            WHEELBASE_MM * front - x,
            WHEELBASE_MM * rear + x,
            TRACK_MM * left - y,
            TRACK_MM * right + y,
        )
    )


def _fit_mean(command):
    """Move the body upward when differential travel reaches a limit."""
    command = np.asarray(command, dtype=float).copy()

    if np.max(command) > LEG_MAX_MM:
        command -= np.max(command) - LEG_MAX_MM

    if np.min(command) < LEG_MIN_MM:
        command += LEG_MIN_MM - np.min(command)

    return np.clip(command, LEG_MIN_MM, LEG_MAX_MM)


def _plane_heights(roll_deg, pitch_deg):
    """Calculate wheel-ground heights for an inclined plane."""
    roll = np.deg2rad(roll_deg)
    pitch = np.deg2rad(pitch_deg)

    return (
        LEG_Y_MM * np.tan(roll)
        - LEG_X_MM * np.tan(pitch)
    )


def _plane_attitude(ground, heights):
    """Calculate body attitude from four wheel-ground constraints."""
    ground = np.asarray(ground, dtype=float)
    heights = np.asarray(heights, dtype=float)

    residual = ground + heights

    roll_difference = (
        (residual[0] + residual[2])
        - (residual[1] + residual[3])
    ) / 2.0

    pitch_difference = (
        (residual[2] + residual[3])
        - (residual[0] + residual[1])
    ) / 2.0

    roll = np.rad2deg(
        np.arctan(roll_difference / TRACK_MM)
    )

    pitch = np.rad2deg(
        np.arctan(pitch_difference / WHEELBASE_MM)
    )

    return float(roll), float(pitch)


class Leveler:
    """Closed-loop suspension levelling with rate and travel limits."""

    def __init__(self):
        self._command = np.full(4, LEG_MAX_MM, dtype=float)
        self._filtered_tilt = np.zeros(2, dtype=float)
        self._initialized = False
        self._warning = None

    @property
    def desired_heights(self):
        """Return a copy of the latest commanded leg heights."""
        return self._command.copy()

    @property
    def warning(self):
        """Return the current safety warning."""
        return self._warning

    def _hold(self, message):
        """Hold the previous command after a sensor or safety fault."""
        if self._warning != message:
            warnings.warn(message, RuntimeWarning, stacklevel=3)

        self._warning = message
        return self._command.copy()

    def _clear_warning(self):
        self._warning = None

    def _rate_limit(self, target, measured, dt):
        """Limit commanded wheel-position changes."""
        maximum_change = LEG_RATE_MM_S * dt

        delta = np.clip(
            target - measured,
            -maximum_change,
            maximum_change,
        )

        delta[np.abs(delta) < COMMAND_DEADBAND_MM] = 0.0

        return measured + delta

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
        """Calculate closed-loop static wheel-position targets in mm."""
        try:
            dt = float(dt)
            roll = float(roll)
            pitch = float(pitch)
            roll_rate = float(roll_rate)
            pitch_rate = float(pitch_rate)
        except (TypeError, ValueError, OverflowError):
            return self._hold("Leveler: invalid timestep or attitude.")

        if not np.all(
            np.isfinite([dt, roll, pitch, roll_rate, pitch_rate])
        ) or dt <= 0.0:
            return self._hold(
                "Leveler: invalid sensor data; holding position."
            )

        heights = _vector(leg_heights, 4)
        loads = _vector(wheel_loads, 4)
        cog = _vector(cog_offset_xy, 2)

        if heights is None or loads is None or cog is None:
            return self._hold(
                "Leveler: invalid sensor vectors; holding position."
            )

        if np.any(
            (heights < LEG_MIN_MM - 1e-6)
            | (heights > LEG_MAX_MM + 1e-6)
        ):
            return self._hold(
                "Leveler: measured leg position outside active travel."
            )

        if np.any(loads < 0.0) or np.mean(loads) <= 0.0:
            return self._hold("Leveler: invalid wheel loads.")

        mean_load = float(np.mean(loads))

        if np.min(loads) < LOAD_FREEZE_RATIO * mean_load:
            return self._hold(
                "Leveler: wheel load below 15% of mean; "
                "levelling frozen."
            )

        margin = _support_margin(loads, cog)

        if margin < MIN_SUPPORT_MARGIN_MM:
            return self._hold(
                "Leveler: insufficient support margin; holding position."
            )

        self._clear_warning()

        if not self._initialized:
            self._command = heights.copy()
            self._filtered_tilt = np.array(
                [roll, pitch],
                dtype=float,
            )
            self._initialized = True

        alpha = dt / (TILT_FILTER_TIME_S + dt)

        measured_tilt = np.array(
            [roll, pitch],
            dtype=float,
        )

        self._filtered_tilt += alpha * (
            measured_tilt - self._filtered_tilt
        )

        filtered_roll, filtered_pitch = self._filtered_tilt

        roll_error = (
            filtered_roll + ROLL_RATE_GAIN * roll_rate
        )

        pitch_error = (
            filtered_pitch + PITCH_RATE_GAIN * pitch_rate
        )

        tilt_limit = (
            MAX_DRIVING_TILT_DEG
            if driving
            else MAX_STANDING_TILT_DEG
        )

        roll_error = float(
            np.clip(roll_error, -tilt_limit, tilt_limit)
        )

        pitch_error = float(
            np.clip(pitch_error, -tilt_limit, tilt_limit)
        )

        if abs(roll_error) < TILT_DEADBAND_DEG:
            roll_error = 0.0

        if abs(pitch_error) < TILT_DEADBAND_DEG:
            pitch_error = 0.0

        # Closed-loop correction.
        #
        # Positive roll: extend the left-side static positions.
        # Positive pitch: extend the rear static positions.
        #
        # The correction is incremental, so a persistent attitude
        # error continues to accumulate correction until the body
        # levels or the available suspension travel is exhausted.

        roll_velocity = (
            POSITION_GAIN
            * TRACK_MM
            * np.tan(np.deg2rad(roll_error))
            / 2.0
        )

        pitch_velocity = (
            POSITION_GAIN
            * WHEELBASE_MM
            * np.tan(np.deg2rad(pitch_error))
            / 2.0
        )

        if margin < COG_MARGIN_TARGET_MM:
            stability_factor = np.clip(
                margin / COG_MARGIN_TARGET_MM,
                0.0,
                1.0,
            )

            roll_velocity *= stability_factor
            pitch_velocity *= stability_factor

        differential_velocity = (
            roll_velocity * LEG_LEFT
            + pitch_velocity * LEG_REAR
        )

        differential_velocity = np.clip(
            differential_velocity,
            -LEG_RATE_MM_S,
            LEG_RATE_MM_S,
        )

        target = self._command + differential_velocity * dt

        # Keep the four-wheel mean as low as possible. If a high
        # corner reaches its upper limit, reduce all four static
        # leg positions together, raising the body to create room
        # for additional differential levelling travel.

        target = _fit_mean(target)

        target = self._rate_limit(
            target,
            heights,
            dt,
        )

        target = _fit_mean(target)

        self._command = target.copy()

        return target.copy()


def _closed_loop_test(name, terrain_roll, terrain_pitch):
    """Run a four-wheel plane simulation until level or travel-limited."""
    controller = Leveler()

    ground = _plane_heights(
        terrain_roll,
        terrain_pitch,
    )

    heights = np.zeros(4, dtype=float)
    loads = np.full(4, 261.0 * 9.81 / 4.0)

    dt = 0.02
    maximum_steps = 30000

    for _ in range(maximum_steps):
        roll, pitch = _plane_attitude(ground, heights)

        if (
            abs(roll) <= TILT_DEADBAND_DEG
            and abs(pitch) <= TILT_DEADBAND_DEG
        ):
            break

        desired = controller.step(
            dt,
            roll,
            pitch,
            0.0,
            0.0,
            heights,
            loads,
            (0.0, 0.0),
            False,
        )

        heights = desired.copy()

        if (
            np.all(heights <= LEG_MAX_MM + 1e-8)
            and np.all(heights >= LEG_MIN_MM - 1e-8)
        ):
            pass
        else:
            raise AssertionError(
                f"{name}: suspension travel exceeded"
            )

    final_roll, final_pitch = _plane_attitude(
        ground,
        heights,
    )

    roll_capacity = LEG_MAX_MM - LEG_MIN_MM

    required_roll_difference = (
        TRACK_MM * np.tan(np.deg2rad(abs(terrain_roll)))
    )

    required_pitch_difference = (
        WHEELBASE_MM * np.tan(np.deg2rad(abs(terrain_pitch)))
    )

    roll_limited = required_roll_difference > roll_capacity
    pitch_limited = required_pitch_difference > roll_capacity

    print(
        f"{name}: "
        f"roll={final_roll:.3f} deg, "
        f"pitch={final_pitch:.3f} deg, "
        f"heights={np.round(heights, 2).tolist()} mm"
    )

    if not roll_limited and not pitch_limited:
        assert abs(final_roll) <= TILT_DEADBAND_DEG + 0.05, (
            f"{name}: roll did not converge"
        )

        assert abs(final_pitch) <= TILT_DEADBAND_DEG + 0.05, (
            f"{name}: pitch did not converge"
        )
    else:
        assert (
            np.any(np.isclose(heights, LEG_MIN_MM, atol=0.1))
            or np.any(np.isclose(heights, LEG_MAX_MM, atol=0.1))
        ), f"{name}: expected suspension travel limit"

    return final_roll, final_pitch, heights


def _test_sensor_failure():
    """Verify that invalid sensors and low wheel loads freeze commands."""
    controller = Leveler()

    heights = np.zeros(4)
    loads = np.full(4, 500.0)

    valid = controller.step(
        0.02,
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
            0.02,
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
            0.02,
            10.0,
            0.0,
            0.0,
            0.0,
            heights,
            np.array([10.0, 500.0, 500.0, 500.0]),
            (0.0, 0.0),
            False,
        )

    assert np.array_equal(valid, invalid)
    assert np.array_equal(valid, unloaded)


if __name__ == "__main__":
    _closed_loop_test(
        "20 degree side slope",
        terrain_roll=20.0,
        terrain_pitch=0.0,
    )

    _closed_loop_test(
        "25 degree side slope",
        terrain_roll=25.0,
        terrain_pitch=0.0,
    )

    _closed_loop_test(
        "30 degree climb",
        terrain_roll=0.0,
        terrain_pitch=30.0,
    )

    _test_sensor_failure()

    print("Closed-loop levelling tests passed.")
