"""Tests for static project loading, HCD1 subprocess adapter, and simulation engine."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from integration.hcd1_adapter import Hcd1Adapter
from integration.project_loader import IntegrationConfig, inspect_project
from simulator.simulation_engine import ControlMode, SimulationEngine, SimulationStatus

HCD1_PROJECT_DIR = Path(__file__).resolve().parents[2]


def test_inspect_actual_hcd1_project_succeeds_without_execution() -> None:
    report = inspect_project(HCD1_PROJECT_DIR)
    assert report.exists is True
    assert report.hcd1_compatible is True
    assert report.integration_status == "READY"
    assert report.entry_point == "main.py"
    assert "sensors.py" in report.python_files
    assert "sensor_fusion.py" in report.python_files
    assert "navigation.py" in report.python_files


def test_inspect_nonexistent_directory_reports_error() -> None:
    report = inspect_project(HCD1_PROJECT_DIR / "does_not_exist_12345")
    assert report.exists is False
    assert report.hcd1_compatible is False
    assert report.integration_status == "INCOMPATIBLE"


def test_adapter_connects_to_real_hcd1_and_exchanges_sensor_data() -> None:
    report = inspect_project(HCD1_PROJECT_DIR)
    engine = SimulationEngine()
    engine.set_project(report, IntegrationConfig(enable_csv_logging=False))

    ok, msg = engine.start(connect_hcd1=True)
    assert ok is True, msg
    assert engine.status is SimulationStatus.RUNNING
    assert engine.adapter.is_connected is True

    try:
        frame = engine.step()
        assert frame.hcd1_result is not None
        assert frame.hcd1_result.connected is True
        assert frame.hcd1_result.error is None
        assert frame.hcd1_result.has_valid_sensor_data is True
        assert "simulated" in frame.hcd1_result.data_sources
        assert frame.hcd1_result.channel_statuses["acceleration"] == "valid"
        assert frame.hcd1_result.channel_statuses["angular_velocity"] == "valid"
        assert frame.hcd1_result.estimates["orientation"]["status"] == "valid"
    finally:
        engine.stop()

    assert engine.status is SimulationStatus.STOPPED
    assert engine.adapter.is_connected is False


def test_simulation_engine_demo_lifecycle_start_pause_resume_stop() -> None:
    engine = SimulationEngine()
    ok, _ = engine.start(connect_hcd1=False)
    assert ok is True
    assert engine.demo_mode is True
    assert engine.status is SimulationStatus.RUNNING

    f1 = engine.step()
    assert f1.step_count == 1
    assert f1.hcd1_result is None

    engine.pause()
    assert engine.status is SimulationStatus.PAUSED
    engine.resume()
    assert engine.status is SimulationStatus.RUNNING
    engine.stop()
    assert engine.status is SimulationStatus.STOPPED


def test_simulation_engine_free_flight_and_direct_motor_modes() -> None:
    engine = SimulationEngine()

    ok, _ = engine.start(control_mode=ControlMode.FREE_FLIGHT)
    assert ok is True
    engine.set_manual_throttle(0.5)
    frame = engine.step()
    assert frame.control_mode is ControlMode.FREE_FLIGHT
    assert frame.active_motor_commands == (0.5, 0.5, 0.5, 0.5)

    engine.set_free_flight_inputs(0.0, 1.0, 0.0, 0.0)
    frame = engine.step()
    assert frame.active_motor_commands[1] > frame.active_motor_commands[0]
    assert frame.active_motor_commands[3] > frame.active_motor_commands[2]

    engine.stop()
    commands = (0.2, 0.4, 0.6, 0.8)
    engine.set_direct_motor_commands(commands)
    ok, _ = engine.start(control_mode=ControlMode.DIRECT_MOTOR)
    assert ok is True
    frame = engine.step()
    assert frame.control_mode is ControlMode.DIRECT_MOTOR
    assert frame.active_motor_commands == commands
    engine.stop()


def test_direct_motor_mode_rejects_invalid_command_count_and_values() -> None:
    engine = SimulationEngine()
    for commands in (
        (0.1, 0.2, 0.3),
        (0.0, 0.0, float("nan"), 0.0),
        (0.0, 0.0, 0.0, 1.1),
    ):
        try:
            engine.set_direct_motor_commands(commands)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid motor command was accepted: {commands}")


def test_adapter_error_handling_when_not_connected() -> None:
    adapter = Hcd1Adapter()
    engine = SimulationEngine()
    frame = engine.reset()
    res = adapter.step(frame.sensors)
    assert res.connected is False
    assert res.error is not None
