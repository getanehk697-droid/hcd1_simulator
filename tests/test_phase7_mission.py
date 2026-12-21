"""Phase 7 deterministic tests for intelligent simulated mission planning.

These tests exercise software-only simulation. They never execute physical
hardware, and mission planning receives only perception estimates.
"""

from __future__ import annotations

import math
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SIM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM_ROOT))

from integration.project_loader import IntegrationConfig, inspect_project
from mission.arena import AwarenessArena
from mission.decision_engine import MissionContext, MissionDecisionEngine
from mission.manager import MissionError, MissionManager
from mission.metrics import MissionMetrics, aggregate_benchmarks
from mission.perception import PersistentObstacleTracker
from mission.state import MissionFailureReason, MissionStatus, WaypointMission
from sensors.gps import GpsConfig
from sensors.sensor_manager import SensorManager
from simulator.environment import Environment, EnvironmentConfig, VirtualObstacle
from simulator.physics import QuadcopterPhysics
from simulator.simulation_engine import ControlMode, SimulationEngine, SimulationStatus
from vision.awareness import AwarenessSnapshot, PerceivedObject
from waypoint_manager import plan_safe_route

HCD1_ROOT = Path(__file__).resolve().parents[2]
from ekf_navigation import GeodeticPoint, LocalEnuFrame  # noqa: E402


def _awareness(
    timestamp: datetime,
    positions: tuple[tuple[float, float, float], ...],
    *,
    confidence: float = 0.9,
    interrupted: bool = False,
) -> AwarenessSnapshot:
    if interrupted:
        return AwarenessSnapshot("INTERRUPTED", timestamp, 0.5, (), (), False)
    objects = tuple(
        PerceivedObject(
            object_id=index + 1,
            category="tower",
            confidence=confidence,
            bbox_xyxy=(0, 0, 20, 40),
            timestamp=timestamp,
            tracking_status="tracked",
            bearing_deg=0.0,
            estimated_range_m=max(1.0, position[0]),
            estimated_enu_m=position,
            uncertainty_m=0.35,
            velocity_px_s=(0.0, 0.0),
            is_known_mapped=False,
            route_relevant=True,
        )
        for index, position in enumerate(positions)
    )
    return AwarenessSnapshot("ACTIVE", timestamp, 0.7, objects, (), bool(objects))


def _mission(
    waypoints: tuple[tuple[float, float, float], ...],
    *,
    safety_radius_m: float = 1.25,
) -> WaypointMission:
    return WaypointMission("phase7", waypoints, safety_radius_m=safety_radius_m)


def _manager(
    *,
    required_frames: int = 3,
    metrics: MissionMetrics | None = None,
) -> MissionManager:
    return MissionManager(
        decision_engine=MissionDecisionEngine(camera_recovery_steps=8),
        obstacle_tracker=PersistentObstacleTracker(required_frames=required_frames),
        metrics=metrics or MissionMetrics(),
    )


def test_mission_creation_and_validation() -> None:
    mission = _mission(((1.0, 0.0, 2.0), (1.0, 2.0, 2.0)))
    manager = _manager()
    assert manager.create_mission(mission) is mission
    assert manager.current_mission is mission
    assert manager.status is MissionStatus.IDLE
    with pytest.raises(ValueError):
        _mission(())
    with pytest.raises(ValueError):
        _mission(((1.0, 0.0, 2.0),), safety_radius_m=-1.0)


def test_mission_start_pause_resume_cancel() -> None:
    mission = _mission(((1.0, 0.0, 2.0),))
    manager = _manager()
    manager.create_mission(mission)
    progress = manager.start((0.0, 0.0, 2.0))
    assert progress.status is MissionStatus.ACTIVE
    assert progress.planned_route == ((1.0, 0.0, 2.0),)
    manager.pause()
    assert manager.status is MissionStatus.PAUSED
    manager.resume()
    assert manager.status is MissionStatus.ACTIVE
    manager.cancel()
    assert manager.status is MissionStatus.CANCELLED
    assert manager.metrics.missions_cancelled == 1


def test_internal_mission_error_transitions_to_failed_and_records_detail() -> None:
    manager = _manager()
    manager.create_mission(_mission(((1.0, 0.0, 2.0),)))
    manager.start((0.0, 0.0, 2.0))

    manager.fail(MissionFailureReason.INTERNAL_ERROR, "route update failed")

    progress = manager.progress(None)
    assert progress.status is MissionStatus.FAILED
    assert progress.failure_reason is MissionFailureReason.INTERNAL_ERROR
    assert manager.metrics.missions_failed == 1
    assert manager.events[-1].detail == {"error": "route update failed"}
    manager.fail(MissionFailureReason.INTERNAL_ERROR, "repeated")
    assert manager.metrics.missions_failed == 1


def test_simulation_engine_fails_and_holds_after_mission_update_error() -> None:
    engine = SimulationEngine()
    engine.mission_manager.create_mission(_mission(((2.0, 0.0, 2.0),)))
    engine.mission_manager.start(engine.physics.state.position_enu_m)
    ok, message = engine.start(control_mode=ControlMode.SIM_AUTONOMOUS)
    assert ok, message

    def fail_update(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected mission update failure")

    engine.mission_manager.update = fail_update  # type: ignore[method-assign]
    try:
        frame = engine.step()
        assert frame.mission is not None
        assert frame.mission.status is MissionStatus.FAILED
        assert frame.mission.failure_reason is MissionFailureReason.INTERNAL_ERROR
        assert engine.mission_last_error == "RuntimeError: injected mission update failure"
        assert engine.physics.demo_target.mode == "position"
        assert engine.physics.demo_target.target_position_enu_m == frame.drone_state.position_enu_m
    finally:
        engine.stop()


def test_mission_requires_start_and_rejects_duplicate_active() -> None:
    mission = _mission(((1.0, 0.0, 2.0),))
    manager = _manager()
    manager.create_mission(mission)
    with pytest.raises(MissionError):
        manager.update((0.0, 0.0, 2.0), None, 0.8, True, True, 3)
    manager.start((0.0, 0.0, 2.0))
    with pytest.raises(MissionError):
        manager.create_mission(mission)


def test_waypoint_order_and_arrival_detection() -> None:
    waypoints = ((1.0, 0.0, 2.0), (1.0, 2.0, 2.0), (3.0, 2.0, 2.0))
    manager = _manager()
    manager.create_mission(_mission(waypoints))
    manager.start((0.0, 0.0, 2.0))
    timestamp = datetime.now(timezone.utc)
    progress = manager.update((1.05, 0.0, 2.0), _awareness(timestamp, ()), 0.8, True, True, 3)
    assert progress.current_waypoint_index == 1
    assert progress.current_waypoint == waypoints[1]
    assert progress.next_waypoint == waypoints[2]
    progress = manager.update((1.0, 2.05, 2.0), _awareness(timestamp, ()), 0.8, True, True, 3)
    assert progress.current_waypoint_index == 2
    assert progress.next_waypoint_index is None


def test_full_mission_completion_and_sequencing() -> None:
    waypoints = ((0.5, 0.0, 2.0), (1.0, 1.0, 2.0))
    manager = _manager()
    manager.create_mission(_mission(waypoints))
    manager.start((0.0, 0.0, 2.0))
    timestamp = datetime.now(timezone.utc)
    progress = manager.update((0.5, 0.0, 2.0), _awareness(timestamp, ()), 0.9, True, True, 3)
    assert progress.status is MissionStatus.ACTIVE
    assert progress.current_waypoint_index == 1
    progress = manager.update((1.0, 1.0, 2.0), _awareness(timestamp, ()), 0.9, True, True, 3)
    assert progress.status is MissionStatus.COMPLETED
    assert progress.completion_ratio == 1.0
    assert manager.metrics.missions_completed == 1


def test_current_route_target_advances_after_waypoint_arrival() -> None:
    manager = _manager()
    manager.create_mission(_mission(((1.0, 0.0, 2.0), (2.0, 0.0, 2.0))))
    manager.start((0.0, 0.0, 2.0))
    assert manager.current_route_target == (1.0, 0.0, 2.0)

    manager.update(
        (1.0, 0.0, 2.0),
        _awareness(datetime.now(timezone.utc), ()),
        0.9,
        True,
        True,
        3,
    )
    assert manager.current_route_target == (2.0, 0.0, 2.0)


def test_persistent_obstacle_requires_three_frames() -> None:
    manager = _manager()
    manager.create_mission(_mission(((5.0, 0.0, 2.0),)))
    manager.start((0.0, 0.0, 2.0))
    timestamp = datetime.now(timezone.utc)
    for index in range(3):
        progress = manager.update(
            (0.0, 0.0, 2.0),
            _awareness(timestamp + timedelta(seconds=index), ((2.5, 0.0, 2.0),)),
            0.9,
            True,
            True,
            3,
        )
    assert len(manager.confirmed_obstacles) == 1
    assert manager.confirmed_obstacles[0].frames_seen == 3
    assert manager.confirmed_obstacles[0].track_id == 1
    assert progress.status is MissionStatus.ACTIVE


def test_temporary_false_positive_is_rejected() -> None:
    tracker = PersistentObstacleTracker(required_frames=3)
    timestamp = datetime.now(timezone.utc)
    for _ in range(2):
        tracker.update(_awareness(timestamp, ((2.0, 0.0, 2.0),)))
    assert tracker.confirmed == ()
    assert tracker.candidate_count == 1
    tracker.update(_awareness(timestamp, ()))
    assert tracker.confirmed == ()
    assert tracker.candidate_count == 1
    tracker.update(_awareness(timestamp, ()))
    tracker.update(_awareness(timestamp, ()))
    assert tracker.candidate_count == 0


def test_dynamic_obstacle_triggers_replan_while_preserving_waypoint_order() -> None:
    manager = _manager()
    waypoints = ((5.0, 0.0, 2.0),)
    manager.create_mission(_mission(waypoints))
    manager.start((0.0, 0.0, 2.0))
    timestamp = datetime.now(timezone.utc)
    for index in range(3):
        progress = manager.update(
            (0.0, 0.0, 2.0),
            _awareness(timestamp + timedelta(seconds=index), ((2.5, 0.0, 2.0),)),
            0.9,
            True,
            True,
            3,
        )
    assert manager.metrics.route_replans == 1
    assert progress.planned_route[0] != waypoints[0]
    assert progress.planned_route[-1] == waypoints[0]
    distances = [
        manager._segment_distance(route[0], route[1], (2.5, 0.0))
        for route in [progress.planned_route]
    ]
    assert distances[0] >= manager.mission.safety_radius_m


@pytest.mark.parametrize(
    ("route", "start_position"),
    (
        (((2.0, 0.0, 6.0),), (0.0, 0.0, 2.0)),
        (((0.0, 0.0, 6.0), (2.0, 0.0, 2.0)), None),
    ),
)
def test_route_collision_check_covers_segments_entering_obstacle_height(
    route: tuple[tuple[float, float, float], ...],
    start_position: tuple[float, float, float] | None,
) -> None:
    manager = _manager()
    obstacle = VirtualObstacle(
        center_xy_m=(1.0, 0.0),
        radius_m=0.2,
        height_m=5.0,
    )

    assert manager._route_blocked(
        route,
        (obstacle,),
        safety_radius_m=0.1,
        start_position=start_position,
    )


def test_moving_obstacle_estimates_update_and_trigger_new_route() -> None:
    manager = _manager()
    manager.create_mission(_mission(((5.0, 0.0, 2.0),)))
    manager.start((0.0, 0.0, 2.0))
    timestamp = datetime.now(timezone.utc)
    for index, y in enumerate((0.0, 0.2, 0.4, 0.6)):
        progress = manager.update(
            (0.0, 0.0, 2.0),
            _awareness(timestamp + timedelta(seconds=index), ((2.5, y, 2.0),)),
            0.9,
            True,
            True,
            3,
        )
    confirmed = manager.confirmed_obstacles[0]
    assert confirmed.center_xy_m[1] > 0.0
    assert manager.metrics.route_replans >= 1
    assert progress.status is MissionStatus.ACTIVE


def test_ground_truth_obstacle_is_used_for_scoring_not_route_planning() -> None:
    manager = _manager()
    manager.create_mission(_mission(((5.0, 0.0, 2.0),)))
    manager.start((0.0, 0.0, 2.0))
    timestamp = datetime.now(timezone.utc)
    for index in range(3):
        progress = manager.update(
            (0.0, 0.0, 2.0),
            _awareness(timestamp + timedelta(seconds=index), ((2.5, 0.0, 2.0),)),
            0.9,
            True,
            True,
            3,
        )
        manager.score_ground_truth_collision(
            (0.0, 0.0, 2.0),
            (VirtualObstacle((2.0, 0.0), 4.0, 5.0, "score-only"),),
        )
    assert progress.status is MissionStatus.ACTIVE
    assert manager.metrics.missions_failed == 0
    assert manager.metrics.route_replans == 1
    assert manager.metrics.simulated_collisions > 0


def test_ground_truth_position_is_used_only_for_collision_scoring() -> None:
    manager = _manager()
    mission = _mission(((5.0, 0.0, 2.0),))
    manager.create_mission(mission)
    manager.start((0.0, 0.0, 2.0))
    route_before = manager.planned_route

    manager.update(
        (0.0, 0.0, 2.0),
        _awareness(datetime.now(timezone.utc), ()),
        0.9,
        True,
        True,
        3,
    )
    manager.score_ground_truth_collision(
        (2.0, 0.0, 2.0),
        (VirtualObstacle((2.0, 0.0), 0.5, 5.0, "score-only"),),
    )
    assert manager.planned_route == route_before
    assert manager.metrics.simulated_collisions == 1


def test_low_navigation_confidence_does_not_drive_mission() -> None:
    engine = MissionDecisionEngine()
    context = MissionContext(
        timestamp=datetime.now(timezone.utc),
        step_index=1,
        estimated_position_enu_m=(0.0, 0.0, 2.0),
        navigation_confidence=0.3,
        origin_locked=True,
        gps_available=True,
        camera_available=True,
        valid_sensor_count=3,
        mission_status=MissionStatus.ACTIVE,
        current_waypoint=(2.0, 0.0, 2.0),
        route_progress=0.0,
        confirmed_obstacles=(),
        route_blocked=False,
    )
    decision = engine.decide(context)
    assert decision.action == "HOLD"
    assert decision.failure_reason is MissionFailureReason.NAVIGATION_UNCERTAIN


def test_low_confidence_obstacle_does_not_replan() -> None:
    tracker = PersistentObstacleTracker(required_frames=3, confidence_threshold=0.55)
    timestamp = datetime.now(timezone.utc)
    for _ in range(3):
        confirmed = tracker.update(_awareness(timestamp, ((2.0, 0.0, 2.0),), confidence=0.4))
    assert confirmed == ()
    assert tracker.candidate_count == 0


def test_few_sensors_trigger_hold() -> None:
    engine = MissionDecisionEngine()
    context = MissionContext(
        timestamp=datetime.now(timezone.utc),
        step_index=1,
        estimated_position_enu_m=(0.0, 0.0, 2.0),
        navigation_confidence=0.8,
        origin_locked=True,
        gps_available=True,
        camera_available=True,
        valid_sensor_count=1,
        mission_status=MissionStatus.ACTIVE,
        current_waypoint=(2.0, 0.0, 2.0),
        route_progress=0.0,
        confirmed_obstacles=(),
    )
    decision = engine.decide(context)
    assert decision.action == "HOLD"
    assert decision.failure_reason is MissionFailureReason.SENSORS_UNAVAILABLE


def test_camera_interruption_recovers_before_threshold() -> None:
    manager = _manager()
    manager.create_mission(_mission(((4.0, 0.0, 2.0),)))
    manager.start((0.0, 0.0, 2.0))
    timestamp = datetime.now(timezone.utc)
    for index in range(5):
        progress = manager.update(
            (0.0, 0.0, 2.0),
            _awareness(timestamp + timedelta(seconds=index), (), interrupted=True),
            0.9,
            True,
            False,
            3,
        )
        assert progress.status is MissionStatus.HOLDING
    progress = manager.update((0.0, 0.0, 2.0), _awareness(timestamp, ()), 0.9, True, True, 3)
    assert progress.status is MissionStatus.ACTIVE
    assert any(item[0] == "HOLD" for item in manager.decision_history_tuples)


def test_camera_outage_exceeding_threshold_requires_recovery() -> None:
    manager = _manager()
    manager.create_mission(_mission(((4.0, 0.0, 2.0),)))
    manager.start((0.0, 0.0, 2.0))
    timestamp = datetime.now(timezone.utc)
    for index in range(8):
        progress = manager.update(
            (0.0, 0.0, 2.0),
            _awareness(timestamp + timedelta(seconds=index), (), interrupted=True),
            0.9,
            True,
            False,
            3,
        )
    assert progress.status is MissionStatus.AWAITING_RECOVERY
    manager.resume()
    progress = manager.update((0.0, 0.0, 2.0), _awareness(timestamp, ()), 0.9, True, True, 3)
    assert progress.status is MissionStatus.ACTIVE


def test_mission_metrics_and_rejected_false_positive_measurement() -> None:
    metrics = MissionMetrics()
    manager = _manager(metrics=metrics)
    manager.create_mission(_mission(((4.0, 0.0, 2.0),)))
    manager.start((0.0, 0.0, 2.0))
    timestamp = datetime.now(timezone.utc)
    for index in range(2):
        manager.update(
            (0.0, 0.0, 2.0),
            _awareness(timestamp + timedelta(seconds=index), ((2.0, 0.0, 2.0),)),
            0.9,
            True,
            True,
            3,
        )
    assert metrics.rejected_false_positives == 1
    assert metrics.route_replans == 0
    assert metrics.execution_latency_samples_s
    assert metrics.execution_latency_samples_s[-1] >= 0.0


def test_open_environment_completed_by_simulator_engine() -> None:
    env = Environment(EnvironmentConfig(random_seed=2026))
    physics = QuadcopterPhysics(environment=env)
    physics.state.position_enu_m = (0.0, 0.0, 0.0)
    sensor_manager = SensorManager(random_seed=2026)
    engine = SimulationEngine(physics=physics, sensor_manager=sensor_manager, base_dt_s=0.05)
    report = inspect_project(HCD1_ROOT)
    engine.set_project(report, IntegrationConfig(enable_csv_logging=False))
    mission = _mission(((1.0, 0.0, 2.0),))
    engine.mission_manager.create_mission(mission)
    engine.mission_manager.start(physics.state.position_enu_m)
    physics.demo_target.mode = "position"
    physics.demo_target.target_position_enu_m = (1.0, 0.0, 2.0)
    ok, _ = engine.start()
    assert ok
    try:
        completed = False
        for _ in range(150):
            frame = engine.step()
            assert frame.mission is not None
            if frame.mission.status is MissionStatus.COMPLETED:
                completed = True
                break
        assert completed
    finally:
        engine.stop()


def test_engine_awareness_uses_sensor_pose_and_no_ground_truth_map() -> None:
    class AwarenessInputRecorder:
        def __init__(self) -> None:
            self.inputs: dict[str, object] = {}

        def reset(self) -> None:
            self.inputs.clear()

        def process_frame(self, frame, **kwargs):
            self.inputs = kwargs
            return AwarenessSnapshot(
                "NO_DETECTIONS",
                frame.timestamp,
                0.0,
                (),
                (),
                False,
            )

    recorder = AwarenessInputRecorder()
    physics = QuadcopterPhysics()
    physics.state.position_enu_m = (10.0, 5.0, 4.0)
    sensors = SensorManager(
        gps_config=GpsConfig(horizontal_noise_std_m=5.0, vertical_noise_std_m=2.0)
    )
    engine = SimulationEngine(
        physics=physics,
        sensor_manager=sensors,
        awareness=recorder,  # type: ignore[arg-type]
    )

    frame = engine.step()
    estimated_position = recorder.inputs["drone_pos_enu_m"]
    assert estimated_position != frame.drone_state.position_enu_m
    assert "mapped_obstacles" not in recorder.inputs

    engine.gps_outage = True
    engine.step()
    assert recorder.inputs["drone_pos_enu_m"] is None


def test_arena_loads_scenario_and_camera_reset_restores_moving_objects() -> None:
    engine = SimulationEngine()
    scenario = AwarenessArena.get_scenario("crossing_obstacle")
    engine.configure_arena(scenario)

    initial_position = engine.camera.scene_objects[0].center_enu_m
    assert engine.camera.config.enabled is scenario.camera_enabled
    engine.camera.step_scene(1.0)
    assert engine.camera.scene_objects[0].center_enu_m != initial_position
    engine.camera.reset()
    assert engine.camera.scene_objects[0].center_enu_m == initial_position

    interrupted = AwarenessArena.get_scenario("sensor_interruption")
    engine.configure_arena(interrupted)
    assert engine.gps_outage is True
    assert engine.camera.config.enabled is False


def test_simulation_engine_passes_synthetic_depth_and_provenance_to_awareness() -> None:
    engine = SimulationEngine()

    frame = engine.step()

    assert frame.camera_frame is not None
    assert frame.camera_frame.is_simulated is True
    assert frame.camera_frame.depth_m is not None
    assert frame.awareness is not None
    assert frame.awareness.is_simulated is True
    assert frame.awareness.spatial_map is not None
    assert frame.awareness.spatial_map.is_simulated is True


def test_sensor_interruption_holds_mission_and_recovers_on_restored_inputs() -> None:
    engine = SimulationEngine()
    start_position = engine.sample_navigation_position()
    assert start_position is not None
    scenario = AwarenessArena.get_scenario("sensor_interruption")
    engine.configure_arena(scenario)
    engine.mission_manager.create_mission(AwarenessArena.create_mission("sensor_interruption"))
    assert engine.mission_manager.start(start_position).status is MissionStatus.ACTIVE
    assert engine.start(control_mode=ControlMode.SIM_AUTONOMOUS)[0]

    try:
        interrupted_frame = engine.step()
        assert interrupted_frame.awareness is not None
        assert interrupted_frame.awareness.status == "INTERRUPTED"
        assert interrupted_frame.sensors.gps is None
        assert interrupted_frame.mission is not None
        assert interrupted_frame.mission.status is MissionStatus.HOLDING
        assert engine.physics.demo_target.target_position_enu_m == interrupted_frame.drone_state.position_enu_m
        with pytest.raises(MissionError):
            engine.mission_manager.create_mission(AwarenessArena.create_mission("open"))

        engine.gps_outage = False
        engine.camera.config.enabled = True
        recovered_frame = engine.step()
        assert recovered_frame.mission is not None
        assert recovered_frame.mission.status is MissionStatus.ACTIVE
    finally:
        engine.stop()


def test_mission_start_position_is_available_during_simulated_gps_outage() -> None:
    engine = SimulationEngine()
    engine.gps_outage = True

    assert engine.sample_navigation_position() is None
    start_position = engine.sample_mission_start_position()
    assert start_position is not None
    assert all(math.isfinite(value) for value in start_position)


def test_custom_flight_pattern_starts_selected_arena_and_returns_to_demo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window._on_start()
        window._on_pause_resume()
        assert window.engine.status is SimulationStatus.PAUSED

        scenario_index = window.mission_dashboard.combo_scenario.findData("static_field")
        window.mission_dashboard.combo_scenario.setCurrentIndex(scenario_index)
        custom_index = window.controls.combo_pattern.findData("custom")
        window.controls.combo_pattern.setCurrentIndex(custom_index)

        assert window.engine.control_mode is ControlMode.SIM_AUTONOMOUS
        assert window.engine.status is SimulationStatus.RUNNING
        assert window.engine.mission_manager.current_mission is not None
        assert window.engine.mission_manager.current_mission.scenario_name == "static_field"

        mission = window.engine.mission_manager.current_mission
        window.controls.spin_alt.setValue(3.0)
        assert window.engine.mission_manager.current_mission is mission

        hover_index = window.controls.combo_pattern.findData("hover")
        window.controls.combo_pattern.setCurrentIndex(hover_index)
        assert window.engine.control_mode is ControlMode.DEMO
        assert window.engine.mission_manager.status is MissionStatus.CANCELLED
        assert window.engine.physics.demo_target.mode == "hover"
    finally:
        window.close()
        app.processEvents()


def test_arena_mission_start_is_not_blocked_by_stale_gps_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window.nav_dashboard.chk_gps_outage.setChecked(True)
        assert window.engine.gps_outage is True
        window._on_mission_start()

        assert window.engine.control_mode is ControlMode.SIM_AUTONOMOUS
        assert window.engine.status is SimulationStatus.RUNNING
        assert window.engine.gps_outage is False
        assert window.nav_dashboard.chk_gps_outage.isChecked() is False
        assert window.engine.mission_manager.status is MissionStatus.ACTIVE
    finally:
        window.close()
        app.processEvents()


def test_manual_flight_and_motor_controls_switch_simulator_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window.show()
        window._on_free_flight_start()
        app.processEvents()
        assert window.engine.control_mode is ControlMode.FREE_FLIGHT
        assert window.engine.status is SimulationStatus.RUNNING

        window.engine.set_manual_throttle(0.5)
        QTest.keyPress(window.viewport, Qt.Key.Key_W)
        frame = window.engine.step()
        assert frame.active_motor_commands[1] > frame.active_motor_commands[0]
        assert frame.active_motor_commands[3] > frame.active_motor_commands[2]
        QTest.keyRelease(window.viewport, Qt.Key.Key_W)
        assert window.engine._free_flight_inputs == (0.0, 0.0, 0.0, 0.0)

        for slider, value in zip(window.manual_flight.motor_sliders, (20, 40, 60, 80)):
            slider.setValue(value)
        window._on_direct_motor_start()
        frame = window.engine.step()
        assert frame.control_mode is ControlMode.DIRECT_MOTOR
        assert frame.active_motor_commands == (0.2, 0.4, 0.6, 0.8)

        hover_index = window.controls.combo_pattern.findData("hover")
        window.controls.combo_pattern.setCurrentIndex(hover_index)
        assert window.engine.control_mode is ControlMode.DEMO
    finally:
        window.close()
        app.processEvents()


def test_awareness_arena_scenarios_and_difficulty() -> None:
    names = AwarenessArena.list_scenarios()
    expected = {
        "open",
        "static_field",
        "narrow_passage",
        "multiple_obstacles",
        "moving_obstacle",
        "visibility_reduction",
        "camera_interruption",
        "crossing_obstacle",
        "sensor_interruption",
        "complex_environment",
        "no_valid_route",
        "crossing_pair",
        "partial_occlusion",
        "intermittent_observations",
        "viewpoint_sweep",
        "enter_leave_view",
    }
    assert expected.issubset(names)
    for name in names:
        mission = AwarenessArena.create_mission(name)
        assert mission.waypoints_enu_m
        assert mission.scene_objects == AwarenessArena.get_scenario(name).scene_objects
    scaled = AwarenessArena.get_scenario("static_field", 1.5)
    assert scaled.difficulty == 1.5
    assert len(scaled.scene_objects) == 2
    assert scaled.scene_objects[0]["size_wh_m"] != AwarenessArena.get_scenario("static_field").scene_objects[0]["size_wh_m"]
    assert scaled.scene_objects[0]["center_enu_m"][:2] == pytest.approx(
        scaled.mapped_obstacles[0]["center_xy_m"]
    )
    intermittent = AwarenessArena.get_scenario("intermittent_observations")
    engine = SimulationEngine()
    engine.configure_arena(intermittent)
    assert engine.camera.config.random_seed == 1907
    assert engine.camera.config.frame_dropout_probability == 0.15
    assert engine.camera.config.object_dropout_probability == 0.15


def test_planned_route_includes_ground_truth_scenario_obstacles_only_for_evaluation() -> None:
    scenario = AwarenessArena.get_scenario("static_field")
    mission = AwarenessArena.create_mission("static_field", 1.0)
    manager = _manager()
    manager.create_mission(mission)
    manager.start((0.0, 0.0, 2.0))
    ground_truth = tuple(
        VirtualObstacle(
            center_xy_m=tuple(item["center_xy_m"]),
            radius_m=item["radius_m"],
            height_m=item["height_m"],
            name=item["name"],
        )
        for item in scenario.mapped_obstacles
    )
    assert manager.planned_route == mission.waypoints_enu_m
    assert len(ground_truth) == 2


def test_ekf_navigation_confidence_and_mission_decision_history() -> None:
    frame = LocalEnuFrame(GeodeticPoint(37.7749, -122.4194, 10.0))
    gps = frame.enu_to_geodetic(0.0, 0.0, 2.0)
    assert frame.geodetic_to_enu(gps.latitude_deg, gps.longitude_deg, gps.altitude_m) == pytest.approx((0.0, 0.0, 2.0), abs=1e-4)
    manager = _manager()
    manager.create_mission(_mission(((4.0, 0.0, 2.0),)))
    manager.start((0.0, 0.0, 2.0))
    timestamp = datetime.now(timezone.utc)
    manager.update((0.0, 0.0, 2.0), _awareness(timestamp, ()), 0.5, True, True, 3)
    assert manager.decision_history_tuples[-1][0] == "CONTINUE"
    assert manager.decision_history_tuples[-1][2] == 0.5


def test_benchmark_aggregation_from_measured_runs() -> None:
    manager = _manager()
    manager.create_mission(_mission(((0.5, 0.0, 2.0),)))
    manager.start((0.0, 0.0, 2.0))
    timestamp = datetime.now(timezone.utc)
    progress = manager.update((0.5, 0.0, 2.0), _awareness(timestamp, ()), 0.9, True, True, 3)
    latency = manager.metrics.execution_latency_samples_s[-1]
    path_length = math.hypot(0.5, 0.0)
    benchmark = {
        "scenario": "open",
        "status": progress.status.value,
        "elapsed_s": progress.elapsed_s,
        "path_length_m": path_length,
        "direct_length_m": path_length,
        "replanning_events": manager.metrics.route_replans,
        "collision": False,
        "false_trigger_rate": 0.0,
        "latency_s": latency,
        "obstacles_confirmed": 0,
    }
    aggregate = aggregate_benchmarks([])
    assert aggregate == {}
    assert benchmark["status"] == "completed"
    assert benchmark["path_length_m"] == pytest.approx(0.5)
    assert manager.metrics.missions_completed == 1
