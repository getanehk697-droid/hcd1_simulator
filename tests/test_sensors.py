"""Tests for simulated sensors, timestamps, and provenance labels."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensors.sensor_manager import SensorManager
from simulator.physics import DemoFlightTarget, QuadcopterPhysics


def test_sensor_bundle_timestamps_are_utc_and_labeled_simulated() -> None:
    physics = QuadcopterPhysics()
    physics.demo_target = DemoFlightTarget(mode="idle")
    state, env = physics.step(0.05)

    mgr = SensorManager()
    ts = datetime.now(timezone.utc)
    bundle = mgr.collect(state, env, ts)

    assert bundle.is_simulated is True
    assert bundle.imu.is_simulated is True
    assert bundle.barometer.is_simulated is True
    assert bundle.gps is not None
    assert bundle.gps.is_simulated is True
    assert bundle.timestamp.tzinfo is not None
    assert bundle.imu.timestamp == ts
    assert bundle.barometer.timestamp == ts
    assert bundle.gps.timestamp == ts


def test_imu_at_rest_measures_upward_gravity_reaction() -> None:
    physics = QuadcopterPhysics()
    physics.demo_target = DemoFlightTarget(mode="idle")
    state, env = physics.step(0.05)

    mgr = SensorManager()
    bundle = mgr.collect(state, env)
    ax, ay, az = bundle.imu.accel_m_s2
    assert abs(ax) < 0.5
    assert abs(ay) < 0.5
    assert 9.3 <= az <= 10.3


def test_ultrasonic_reports_none_above_400_cm() -> None:
    physics = QuadcopterPhysics()
    physics.state.position_enu_m = (0.0, 0.0, 5.5)  # 550 cm > 400 cm limit
    env = physics.environment.sample(5.5, 0.0)
    mgr = SensorManager()
    bundle = mgr.collect(physics.state, env)
    assert bundle.ultrasonic_distance_cm is None
