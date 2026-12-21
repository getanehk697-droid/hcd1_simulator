"""Automated tests for HCD1 Phase 3 closed-loop flight control."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from integration.hcd1_adapter import validate_motor_commands
from integration.project_loader import IntegrationConfig, inspect_project
from mission.arena import AwarenessArena
from simulator.simulation_engine import ControlMode, SimulationEngine

HCD1_PROJECT_DIR = Path(__file__).resolve().parents[2]


def test_validate_motor_commands_rejects_invalid_outputs() -> None:
    assert validate_motor_commands([0.1, 0.5, 0.5, 0.9]) == (0.1, 0.5, 0.5, 0.9)
    for bad in ([0.5, 0.5, 0.5], [0.5, 1.2, 0.5, 0.5], [-0.1, 0.5, 0.5, 0.5], [float("nan"), 0.5, 0.5, 0.5], ["0.5", 0.5, 0.5, 0.5]):
        with pytest.raises(ValueError):
            validate_motor_commands(bad)


def test_simulator_autonomous_mode_follows_a_created_mission() -> None:
    engine = SimulationEngine(base_dt_s=0.05)
    mission = AwarenessArena.create_mission("open", 1.0)
    engine.mission_manager.create_mission(mission)
    engine.mission_manager.start((0.0, 0.0, 1.0))

    ok, msg = engine.start(control_mode=ControlMode.SIM_AUTONOMOUS)
    assert ok is True, msg
    try:
        target_seen = False
        for _ in range(100):
            frame = engine.step()
            assert frame.control_mode is ControlMode.SIM_AUTONOMOUS
            assert frame.mission is not None
            if frame.mission.status.value in ("active", "completed"):
                target_seen = True
            assert engine.physics.demo_target.mode == "position"
        assert target_seen
    finally:
        engine.stop()


def test_closed_loop_autonomous_altitude_hold_climbs_and_stabilizes() -> None:
    report = inspect_project(HCD1_PROJECT_DIR)
    engine = SimulationEngine(base_dt_s=0.05)
    engine.set_project(report, IntegrationConfig(enable_csv_logging=False))
    engine.set_hcd1_flight_mode("altitude_hold", target_altitude_m=2.0)

    ok, msg = engine.start(control_mode=ControlMode.HCD1_AUTONOMOUS)
    assert ok is True, msg
    assert engine.control_mode is ControlMode.HCD1_AUTONOMOUS

    try:
        altitudes: list[float] = []
        ultrasonics: list[float] = []
        for _ in range(140):  # 7.0 seconds closed-loop
            frame = engine.step()
            assert frame.hcd1_result is not None
            assert frame.hcd1_result.error is None
            assert frame.hcd1_result.motor_commands is not None
            assert frame.hcd1_result.controller_status == "active"
            altitudes.append(frame.drone_state.position_enu_m[2])
            if frame.sensors.ultrasonic_distance_cm is not None:
                ultrasonics.append(frame.sensors.ultrasonic_distance_cm)

        # Verify physics responded, sensors changed, and HCD1 held near 2.0 m
        assert max(altitudes) > 1.2
        assert 1.3 <= altitudes[-1] <= 2.7
        assert ultrasonics[-1] > ultrasonics[0] + 50.0
    finally:
        engine.stop()


def test_autonomous_mode_never_falls_back_to_demo_on_comm_failure() -> None:
    report = inspect_project(HCD1_PROJECT_DIR)
    engine = SimulationEngine(base_dt_s=0.05)
    engine.set_project(report, IntegrationConfig(enable_csv_logging=False))
    engine.set_hcd1_flight_mode("altitude_hold", target_altitude_m=2.0)

    ok, _ = engine.start(control_mode=ControlMode.HCD1_AUTONOMOUS)
    assert ok is True

    try:
        # Step twice so HCD1's tick-1 motor commands are applied on tick 2
        engine.step()
        f2 = engine.step()
        assert any(m > 0.0 for m in f2.active_motor_commands)

        # Simulate sudden communication failure by killing the subprocess adapter
        engine.adapter.stop()

        # Next step must enter safe simulated state (0.0 motors), NOT demo autopilot
        f3 = engine.step()
        assert f3.hcd1_result is not None
        assert f3.hcd1_result.connected is False
        assert f3.hcd1_result.error is not None

        f4 = engine.step()
        assert f4.active_motor_commands == (0.0, 0.0, 0.0, 0.0)
        assert engine.control_mode is ControlMode.HCD1_AUTONOMOUS
    finally:
        engine.stop()


def test_hcd1_assisted_mode_runs_estimation_while_simulator_controls_motion() -> None:
    report = inspect_project(HCD1_PROJECT_DIR)
    engine = SimulationEngine(base_dt_s=0.05)
    engine.set_project(report, IntegrationConfig(enable_csv_logging=False))
    engine.set_demo_flight_mode("hover", target_altitude_m=2.0)

    ok, _ = engine.start(control_mode=ControlMode.HCD1_ASSISTED)
    assert ok is True
    try:
        for _ in range(10):
            frame = engine.step()
            assert frame.control_mode is ControlMode.HCD1_ASSISTED
            assert frame.hcd1_result is not None
            assert frame.hcd1_result.estimates["orientation"]["valid"] is True
            assert frame.hcd1_result.estimates["altitude"]["valid"] is True
    finally:
        engine.stop()


@pytest.mark.parametrize("mode", ["stabilize", "altitude_hold", "position_hold", "waypoint", "trajectory"])
def test_all_hcd1_flight_modes_execute_cleanly(mode: str) -> None:
    report = inspect_project(HCD1_PROJECT_DIR)
    engine = SimulationEngine(base_dt_s=0.05)
    engine.set_project(report, IntegrationConfig(enable_csv_logging=False))
    engine.set_hcd1_flight_mode(mode, target_altitude_m=2.0)

    ok, _ = engine.start(control_mode=ControlMode.HCD1_AUTONOMOUS)
    assert ok is True
    try:
        for _ in range(15):
            frame = engine.step()
            assert frame.hcd1_result is not None
            assert frame.hcd1_result.error is None
            assert frame.hcd1_result.flight_mode == mode
            assert frame.hcd1_result.motor_commands is not None
            assert all(math.isfinite(m) and 0.0 <= m <= 1.0 for m in frame.hcd1_result.motor_commands)
    finally:
        engine.stop()
