"""Phase 5 deterministic tests for ENU coordinates, EKF, waypoint routes, obstacles, and outages."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

HCD1_ROOT = Path(__file__).resolve().parents[2]
SIM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM_ROOT))
sys.path.insert(0, str(HCD1_ROOT))

from ekf_navigation import GeodeticPoint, HomeOriginInitializer, LocalEnuFrame, NavigationEkf
from waypoint_manager import RouteStatus, VirtualObstacle, WaypointManager, plan_safe_route

# Remove HCD1_ROOT from sys.path before importing simulator modules that share 'sensors' name
sys.path.remove(str(HCD1_ROOT))

from integration.project_loader import IntegrationConfig, inspect_project
from sensors.sensor_manager import SensorManager
from simulator.environment import Environment, EnvironmentConfig
from simulator.physics import QuadcopterPhysics
from simulator.simulation_engine import ControlMode, SimulationEngine


def _make_engine() -> SimulationEngine:
    env = Environment(EnvironmentConfig(random_seed=2026))
    physics = QuadcopterPhysics(environment=env)
    sensor_mgr = SensorManager(random_seed=2026)
    engine = SimulationEngine(physics=physics, sensor_manager=sensor_mgr, base_dt_s=0.05)
    report = inspect_project(HCD1_ROOT)
    engine.set_project(report, IntegrationConfig(enable_csv_logging=False))
    return engine


def test_enu_coordinate_conversion_round_trip() -> None:
    origin = GeodeticPoint(37.7749, -122.4194, 10.0)
    frame = LocalEnuFrame(origin)
    geo = frame.enu_to_geodetic(12.5, -8.3, 4.2)
    e, n, u = frame.geodetic_to_enu(geo.latitude_deg, geo.longitude_deg, geo.altitude_m)
    assert abs(e - 12.5) < 1e-4
    assert abs(n - (-8.3)) < 1e-4
    assert abs(u - 4.2) < 1e-4


def test_ekf_rejects_invalid_measurements_without_corrupting_state() -> None:
    ekf = NavigationEkf()
    before = ekf.estimate()

    with pytest.raises(ValueError, match="GPS coordinates"):
        ekf.update_gps_xy(float("nan"), 0.0)
    with pytest.raises(ValueError, match="Altitude"):
        ekf.update_altitude(float("inf"))
    with pytest.raises(ValueError, match="dt_s"):
        ekf.predict(0.0, (0.0, 0.0, 9.80665), (0.0, 0.0, 0.0))

    assert ekf.estimate() == before


def test_local_enu_and_home_origin_reject_invalid_geodetic_values() -> None:
    with pytest.raises(ValueError, match="Geodetic coordinates"):
        GeodeticPoint(91.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="Geodetic coordinates"):
        LocalEnuFrame(GeodeticPoint(0.0, 0.0, 0.0)).geodetic_to_enu(
            0.0,
            float("nan"),
            0.0,
        )
    with pytest.raises(ValueError, match="positive integer"):
        HomeOriginInitializer(required_samples=0)


def test_averaged_gps_origin_reduces_bias_over_single_fix() -> None:
    rng = random.Random(2026)
    true_origin = GeodeticPoint(37.7749, -122.4194, 10.0)
    frame_true = LocalEnuFrame(true_origin)
    init = HomeOriginInitializer(required_samples=10)

    for _ in range(10):
        noisy = frame_true.enu_to_geodetic(rng.gauss(0.0, 0.6), rng.gauss(0.0, 0.6), rng.gauss(0.0, 1.0))
        frame_est = init.update(noisy.latitude_deg, noisy.longitude_deg, noisy.altitude_m)

    assert init.is_locked is True
    err_e, err_n, _ = frame_true.geodetic_to_enu(
        frame_est.origin.latitude_deg, frame_est.origin.longitude_deg, frame_est.origin.altitude_m
    )
    assert math.hypot(err_e, err_n) < 0.45


def test_ekf_convergence_and_position_benchmark() -> None:
    engine = _make_engine()
    engine.physics.state.position_enu_m = (0.0, 0.0, 2.0)
    engine.set_hcd1_flight_mode("position_hold", target_altitude_m=2.0, target_position_enu_m=(1.5, 1.0, 2.0))
    ok, _ = engine.start(control_mode=ControlMode.HCD1_AUTONOMOUS)
    assert ok is True

    sq_pos_errs: list[float] = []
    sq_vel_errs: list[float] = []
    try:
        for t in range(120):
            frame = engine.step()
            res = frame.hcd1_result
            assert res is not None and res.ekf_position_enu_m is not None and res.ekf_velocity_enu_m_s is not None
            if t >= 20:  # After origin lock & initial convergence
                tx, ty, tz = frame.drone_state.position_enu_m
                ex, ey, ez = res.ekf_position_enu_m
                sq_pos_errs.append((ex - tx) ** 2 + (ey - ty) ** 2 + (ez - tz) ** 2)
                vx, vy, vz = frame.drone_state.velocity_enu_m_s
                evx, evy, evz = res.ekf_velocity_enu_m_s
                sq_vel_errs.append((evx - vx) ** 2 + (evy - vy) ** 2 + (evz - vz) ** 2)
    finally:
        engine.stop()

    pos_rmse = math.sqrt(sum(sq_pos_errs) / len(sq_pos_errs))
    vel_rmse = math.sqrt(sum(sq_vel_errs) / len(sq_vel_errs))
    print(f"\n[EKF BENCHMARK] 3D pos_rmse={pos_rmse:.3f}m vel_rmse={vel_rmse:.3f}m/s")
    assert pos_rmse < 1.2
    assert vel_rmse < 1.0


def test_waypoint_manager_sequencing_pause_resume_cancel() -> None:
    mgr = WaypointManager(arrival_radius_m=0.5)
    snap = mgr.set_route([(2.0, 0.0, 2.0), (2.0, 2.0, 2.0)], start_pos_enu=(0.0, 0.0, 2.0))
    assert snap.status is RouteStatus.ACTIVE
    assert snap.total_waypoints == 2

    # Pause & resume
    mgr.pause((0.5, 0.0, 2.0))
    assert mgr.status is RouteStatus.PAUSED
    tgt_p, _ = mgr.update((0.5, 0.0, 2.0))
    assert tgt_p == (0.5, 0.0, 2.0)

    mgr.resume()
    assert mgr.status is RouteStatus.ACTIVE

    # Arrive at WP0 -> advances to WP1
    tgt1, snap1 = mgr.update((1.9, 0.0, 2.0))
    assert snap1.current_index == 1
    assert tgt1 == (2.0, 2.0, 2.0)

    # Cancel
    mgr.cancel((2.0, 1.0, 2.0))
    assert mgr.status is RouteStatus.CANCELLED


def test_completed_waypoint_route_holds_at_arrival_position() -> None:
    manager = WaypointManager(arrival_radius_m=0.5)
    manager.set_route([(2.0, 0.0, 2.0)], start_pos_enu=(0.0, 0.0, 2.0))

    arrival_position = (1.7, 0.0, 2.0)
    target, snapshot = manager.update(arrival_position)
    assert snapshot.status is RouteStatus.COMPLETED
    assert target == arrival_position

    target, _ = manager.update((2.0, 0.0, 2.0))
    assert target == arrival_position


def test_obstacle_route_stays_clear_until_route_completion() -> None:
    obs = VirtualObstacle(center_xy_m=(1.5, 0.0), radius_m=0.6, height_m=5.0, name="tower")
    planned = plan_safe_route([(3.0, 0.0, 2.0)], [obs], clearance_m=0.8, start_pos_enu=(0.0, 0.0, 2.0))
    assert len(planned) >= 2  # Detour waypoint inserted

    engine = _make_engine()
    engine.physics.state.position_enu_m = (0.0, 0.0, 2.0)
    ok, _ = engine.start(control_mode=ControlMode.HCD1_AUTONOMOUS)
    assert ok is True
    try:
        engine.adapter.set_route(
            [(3.0, 0.0, 2.0)],
            obstacles=[{"center_xy_m": [1.5, 0.0], "radius_m": 0.6, "height_m": 5.0, "name": "tower"}],
            start_pos_enu=(0.0, 0.0, 2.0),
        )
        engine.set_hcd1_flight_mode("waypoint", target_altitude_m=2.0)

        min_clearance = float("inf")
        for _ in range(180):
            frame = engine.step()
            px, py, _ = frame.drone_state.position_enu_m
            dist_to_center = math.hypot(px - 1.5, py - 0.0)
            min_clearance = min(min_clearance, dist_to_center)
            if (
                frame.hcd1_result is not None
                and frame.hcd1_result.route_state is not None
                and frame.hcd1_result.route_state["status"] == "completed"
            ):
                break
        assert frame.hcd1_result is not None
        assert frame.hcd1_result.route_state is not None
        assert frame.hcd1_result.route_state["status"] == "completed"
        assert min_clearance > 0.6, f"Drone collided with obstacle: min_dist={min_clearance:.2f} m"
    finally:
        engine.stop()


def test_route_planner_rejects_invalid_positions_and_clearance() -> None:
    with pytest.raises(ValueError, match="waypoint 0"):
        plan_safe_route([(float("nan"), 0.0, 2.0)], [])
    with pytest.raises(ValueError, match="start_pos_enu"):
        plan_safe_route([(1.0, 0.0, 2.0)], [], start_pos_enu=(0.0, 0.0, float("inf")))
    with pytest.raises(ValueError, match="clearance_m"):
        plan_safe_route([], [], clearance_m=-0.1)


def test_gps_outage_grows_uncertainty_and_recovers_on_return() -> None:
    engine = _make_engine()
    engine.physics.state.position_enu_m = (0.0, 0.0, 2.0)
    engine.set_hcd1_flight_mode("altitude_hold", target_altitude_m=2.0)
    ok, _ = engine.start(control_mode=ControlMode.HCD1_AUTONOMOUS)
    assert ok is True

    try:
        # Normal GPS warmup
        for _ in range(15):
            f_ok = engine.step()
        std_before = f_ok.hcd1_result.position_std_m  # type: ignore[union-attr]
        conf_before = f_ok.hcd1_result.navigation_confidence  # type: ignore[union-attr]

        # Trigger GPS outage for 25 steps
        engine.gps_outage = True
        for _ in range(25):
            f_out = engine.step()
        assert f_out.sensors.gps is None
        assert f_out.sensors.to_dict()["gps"] is None
        std_outage = f_out.hcd1_result.position_std_m  # type: ignore[union-attr]
        conf_outage = f_out.hcd1_result.navigation_confidence  # type: ignore[union-attr]
        assert std_outage > std_before
        assert conf_outage <= conf_before

        # Restore GPS -> EKF recovers
        engine.gps_outage = False
        for _ in range(15):
            f_rec = engine.step()
        assert f_rec.sensors.gps is not None
        std_recovered = f_rec.hcd1_result.position_std_m  # type: ignore[union-attr]
        assert std_recovered < std_outage
    finally:
        engine.stop()


def test_comm_interruption_during_route_triggers_safe_zero_motors() -> None:
    engine = _make_engine()
    ok, _ = engine.start(control_mode=ControlMode.HCD1_AUTONOMOUS)
    assert ok is True
    try:
        engine.adapter.set_route([(2.0, 0.0, 2.0)], start_pos_enu=(0.0, 0.0, 2.0))
        engine.set_hcd1_flight_mode("waypoint", target_altitude_m=2.0)
        engine.step()
        engine.step()

        engine.adapter.stop()
        f_err = engine.step()
        assert f_err.hcd1_result is not None and f_err.hcd1_result.connected is False
        f_safe = engine.step()
        assert f_safe.active_motor_commands == (0.0, 0.0, 0.0, 0.0)
    finally:
        engine.stop()
