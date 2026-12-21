"""Tests for 6-DOF quadcopter physics and environment."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator.environment import Environment, EnvironmentConfig
from simulator.physics import DemoFlightTarget, QuadcopterPhysics


def test_gravity_at_rest_keeps_drone_on_ground() -> None:
    physics = QuadcopterPhysics()
    physics.demo_target = DemoFlightTarget(mode="idle")
    state, env = physics.step(0.05)
    assert state.on_ground is True
    assert state.position_enu_m[2] == 0.0
    assert env.gravity_m_s2 == 9.80665


def test_demo_hover_climbs_and_stabilizes_near_target_altitude() -> None:
    physics = QuadcopterPhysics()
    physics.demo_target = DemoFlightTarget(mode="hover", target_altitude_m=2.0)
    for _ in range(160):  # 8.0 seconds
        state, _ = physics.step(0.05)
    assert state.on_ground is False
    assert 1.5 <= state.position_enu_m[2] <= 2.5
    assert state.battery.remaining_percent < 100.0


def test_environment_pressure_decreases_with_altitude() -> None:
    env = Environment(EnvironmentConfig())
    low = env.sample(0.0, 0.0)
    high = env.sample(100.0, 0.0)
    assert high.pressure_hpa < low.pressure_hpa
    assert high.temperature_c < low.temperature_c


def test_physics_reset_restores_initial_state() -> None:
    physics = QuadcopterPhysics()
    physics.demo_target = DemoFlightTarget(mode="orbit", target_altitude_m=2.0)
    for _ in range(40):
        physics.step(0.05)
    state = physics.reset()
    assert state.sim_time_s == 0.0
    assert state.position_enu_m == (0.0, 0.0, 0.0)
    assert state.on_ground is True
    assert state.battery.remaining_percent == 100.0


def test_hover_and_patterns_can_be_anchored_to_a_displaced_position() -> None:
    hover = QuadcopterPhysics()
    hover.state.position_enu_m = (4.0, -2.0, 1.0)
    hover.demo_target = DemoFlightTarget(
        mode="hover",
        target_altitude_m=2.0,
        hover_position_enu_m=(4.0, -2.0),
    )
    for _ in range(200):
        state, _ = hover.step(0.05)
    assert abs(state.position_enu_m[0] - 4.0) < 0.75
    assert abs(state.position_enu_m[1] + 2.0) < 0.75
    assert 1.5 <= state.position_enu_m[2] <= 2.5

    figure8 = QuadcopterPhysics()
    figure8.demo_target = DemoFlightTarget(
        mode="figure8",
        target_altitude_m=2.0,
        pattern_center_enu_m=(4.0, -2.0),
    )
    for _ in range(40):
        state, _ = figure8.step(0.05)
    assert state.position_enu_m[0] > 2.0
    assert state.position_enu_m[1] > -5.0


def test_manual_motor_mixer_maps_flight_axes_and_clamps_outputs() -> None:
    physics = QuadcopterPhysics()
    assert physics.compute_manual_motor_commands(0.5, 0.0, 0.0, 0.0) == (
        0.5,
        0.5,
        0.5,
        0.5,
    )

    forward = physics.compute_manual_motor_commands(0.5, 0.0, 1.0, 0.0)
    assert forward[1] > forward[0]
    assert forward[3] > forward[2]
    assert all(0.0 <= command <= 1.0 for command in forward)

    saturated = physics.compute_manual_motor_commands(1.0, 1.0, 1.0, 1.0)
    assert saturated == pytest.approx((0.4, 1.0, 1.0, 1.0))


def test_manual_motor_mixer_rejects_invalid_inputs() -> None:
    physics = QuadcopterPhysics()
    for invalid in (float("nan"), float("inf"), -0.1, 1.1):
        with pytest.raises(ValueError):
            physics.compute_manual_motor_commands(invalid, 0.0, 0.0, 0.0)
