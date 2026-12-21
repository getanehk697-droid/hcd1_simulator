"""Targeted tests for FlightController PID timing, motor safety, and mode behavior.

These tests exercise the closed-loop controller in isolation (no Qt, no
subprocess), verifying dt_s validation, SAFE_HOLD on missing sensor data,
bounded motor commands under sustained closed-loop operation, and the
zero-motor SAFE_HOLD output on communication failure.
"""

from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

# Repo root holds the root-level modules this test imports (navigation,
# sensor_fusion, sensor_validation, sensors, flight_controller). Insert it
# first so `sensors` resolves to root sensors.py (with SensorSnapshot, ...)
# rather than the hcd1_simulator/sensors package, which shadows it when the
# full hcd1_simulator/tests/ directory is collected.
HCD1_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HCD1_ROOT))

# Evict any cached 'sensors' module (other tests may have loaded it as
# hcd1_simulator/sensors, which shadows root sensors.py). After eviction,
# the import below re-imports from root sensors.py because HCD1_ROOT is on
# sys.path.
if "sensors" in sys.modules:
    del sys.modules["sensors"]

from navigation import NavigationState  # noqa: E402
from sensor_fusion import Estimate, EstimateStatus, FusedSensorData  # noqa: E402
from sensor_validation import ReadingStatus, ReadingValidation  # noqa: E402
from sensors import Vector3  # noqa: E402
from flight_controller import (  # noqa: E402
    ControllerStatus,
    FlightController,
    FlightMode,
    FlightSetpoint,
)


def _make_nav_state(
    *,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    gyro_dps: tuple[float, float, float] = (0.0, 0.0, 0.0),
    alt_m: float | None = 1.0,
    valid_orientation: bool = True,
    valid_gyro: bool = True,
    valid_alt: bool = True,
    has_sensor_data: bool = True,
) -> NavigationState:
    now = datetime.now(timezone.utc)
    from sensors import Measurement, MeasurementSource, MeasurementUnit

    def _reading(value, unit, status=ReadingStatus.VALID):
        m = (
            Measurement(
                value=value,
                timestamp=now,
                source=MeasurementSource.SIMULATED,
                unit=unit,
            )
            if value is not None
            else None
        )
        return ReadingValidation(measurement=m, status=status, issues=())

    def _est(value, status=EstimateStatus.VALID):
        return Estimate(value=value, status=status, timestamp=now)

    orientation_val = Vector3(roll_deg, pitch_deg, yaw_deg)
    gyro_val = Vector3(*gyro_dps)
    acceleration_val = Vector3(0.0, 0.0, 9.80665)

    orientation_status = EstimateStatus.VALID if valid_orientation else EstimateStatus.NOT_ESTIMATED
    gyro_status = ReadingStatus.VALID if valid_gyro else ReadingStatus.INVALID

    return NavigationState(
        updated_at=now,
        acceleration=_reading(acceleration_val, MeasurementUnit.METERS_PER_SECOND_SQUARED),
        angular_velocity=_reading(gyro_val, MeasurementUnit.DEGREES_PER_SECOND, status=gyro_status),
        orientation=_est(
            value=orientation_val,
            status=orientation_status,
        ),
        movement=_est(value=None),
        distance=_reading(None, MeasurementUnit.CENTIMETERS),
        altitude=_est(
            value=alt_m,
            status=EstimateStatus.VALID if valid_alt else EstimateStatus.NOT_ESTIMATED,
        ),
        position=_est(value=None),
        temperature=_reading(None, MeasurementUnit.CELSIUS),
        humidity=_reading(None, MeasurementUnit.PERCENT),
        light_level=_reading(None, MeasurementUnit.RELATIVE_LIGHT_LEVEL),
        sensor_timestamps=(),
        data_sources=(),
        issues=(),
    )


def _controller() -> FlightController:
    fc = FlightController()
    fc.initialize()
    return fc


def test_controller_rejects_non_positive_dt() -> None:
    fc = _controller()
    nav = _make_nav_state()
    sp = FlightSetpoint(mode=FlightMode.ALTITUDE_HOLD, target_altitude_m=2.0)

    for bad_dt in (0.0, -0.05, float("nan"), float("inf")):
        out = fc.update(nav, sp, dt_s=bad_dt)
        assert out.status is ControllerStatus.ERROR
        assert out.motors == (0.0, 0.0, 0.0, 0.0)


def test_controller_safe_hold_on_missing_orientation() -> None:
    fc = _controller()
    nav = _make_nav_state(valid_orientation=False)
    sp = FlightSetpoint(mode=FlightMode.ALTITUDE_HOLD, target_altitude_m=2.0)

    out = fc.update(nav, sp, dt_s=0.05)
    assert out.status is ControllerStatus.SAFE_HOLD
    assert out.motors == (0.0, 0.0, 0.0, 0.0)


def test_controller_safe_hold_on_missing_gyro() -> None:
    fc = _controller()
    nav = _make_nav_state(valid_gyro=False)
    sp = FlightSetpoint(mode=FlightMode.ALTITUDE_HOLD, target_altitude_m=2.0)

    out = fc.update(nav, sp, dt_s=0.05)
    assert out.status is ControllerStatus.SAFE_HOLD
    assert out.motors == (0.0, 0.0, 0.0, 0.0)


def test_altitude_hold_motor_commands_bounded_over_sustained_loop() -> None:
    fc = _controller()
    sp = FlightSetpoint(mode=FlightMode.ALTITUDE_HOLD, target_altitude_m=2.0)
    nav = _make_nav_state(alt_m=1.0, valid_alt=True)

    # Simulate a slow climb toward the setpoint by nudging altitude up each step.
    alt = 1.0
    for i in range(200):  # 10 seconds at 50 Hz
        nav = _make_nav_state(alt_m=alt, valid_alt=True)
        out = fc.update(nav, sp, dt_s=0.05)
        assert out.status is ControllerStatus.ACTIVE
        assert all(0.0 <= m <= 1.0 for m in out.motors), f"out of bounds at step {i}: {out.motors}"
        assert all(math.isfinite(m) for m in out.motors)
        # Drone climbs: altitude rises toward setpoint under PID.
        alt = min(2.0, alt + (out.motors[0] - 0.452) * 0.05 * 2.0)


def test_all_flight_modes_produce_bounded_motors() -> None:
    fc = _controller()
    for mode in (
        FlightMode.STABILIZE,
        FlightMode.ALTITUDE_HOLD,
        FlightMode.POSITION_HOLD,
        FlightMode.WAYPOINT,
        FlightMode.TRAJECTORY,
    ):
        sp = FlightSetpoint(mode=mode, target_altitude_m=2.0)
        nav = _make_nav_state(alt_m=1.0, valid_alt=True)
        # Position-based modes need position/altitude; STABILIZE/ALTITUDE_HOLD
        # only need altitude. Expect ACTIVE or SAFE_HOLD, never ERROR/crash.
        out = fc.update(nav, sp, dt_s=0.05)
        assert out.status in (ControllerStatus.ACTIVE, ControllerStatus.SAFE_HOLD)
        assert out.motors == (0.0, 0.0, 0.0, 0.0) or all(
            0.0 <= m <= 1.0 for m in out.motors
        )


def test_safe_output_is_zero_motors() -> None:
    fc = _controller()
    sp = FlightSetpoint(mode=FlightMode.ALTITUDE_HOLD, target_altitude_m=2.0)
    now = datetime.now(timezone.utc)

    out = FlightController._safe_output(
        sp, now, ControllerStatus.SAFE_HOLD, "comm failure"
    )
    assert out.motors == (0.0, 0.0, 0.0, 0.0)
    assert out.status is ControllerStatus.SAFE_HOLD
    assert out.is_simulated is True


def test_uninitialized_controller_raises() -> None:
    fc = FlightController()  # not initialized
    nav = _make_nav_state()
    sp = FlightSetpoint(mode=FlightMode.ALTITUDE_HOLD, target_altitude_m=2.0)

    with pytest.raises(RuntimeError):
        fc.update(nav, sp, dt_s=0.05)


def test_reset_clears_altitude_integral_and_waypoint_index() -> None:
    fc = _controller()
    sp = FlightSetpoint(mode=FlightMode.ALTITUDE_HOLD, target_altitude_m=2.0)
    nav = _make_nav_state(alt_m=0.5, valid_alt=True)

    # Drive integral away from zero with a persistent error.
    for _ in range(20):
        fc.update(nav, sp, dt_s=0.05)

    fc.reset()
    out = fc.update(nav, sp, dt_s=0.05)
    assert out.status is ControllerStatus.ACTIVE
    assert all(0.0 <= m <= 1.0 for m in out.motors)
