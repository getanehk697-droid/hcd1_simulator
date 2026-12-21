"""Phase 4 Advanced Digital Validation tests for HCD1 closed-loop simulation."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from integration.project_loader import IntegrationConfig, inspect_project
from sensors.gps import GpsConfig
from sensors.imu import ImuConfig
from sensors.sensor_manager import SensorManager
from simulator.environment import Environment, EnvironmentConfig
from simulator.physics import QuadcopterPhysics
from simulator.simulation_engine import ControlMode, SimulationEngine

HCD1_PROJECT_DIR = Path(__file__).resolve().parents[2]


def _make_engine(
    wind_enu: tuple[float, float, float] = (0.0, 0.0, 0.0),
    turbulence: float = 0.0,
    imu_cfg: ImuConfig | None = None,
    gps_cfg: GpsConfig | None = None,
) -> SimulationEngine:
    env = Environment(
        EnvironmentConfig(
            wind_velocity_enu=wind_enu,
            turbulence_intensity=turbulence,
            random_seed=2026,
        )
    )
    physics = QuadcopterPhysics(environment=env)
    sensor_mgr = SensorManager(imu_config=imu_cfg, gps_config=gps_cfg, random_seed=2026)
    engine = SimulationEngine(physics=physics, sensor_manager=sensor_mgr, base_dt_s=0.05)
    report = inspect_project(HCD1_PROJECT_DIR)
    engine.set_project(report, IntegrationConfig(enable_csv_logging=False))
    return engine


def test_phase4_stabilization_from_tilted_initial_orientation() -> None:
    """1. Stabilization: recover from initial 15 deg roll / -12 deg pitch under turbulence."""
    engine = _make_engine(turbulence=0.6)
    engine.physics.state.position_enu_m = (0.0, 0.0, 3.0)
    engine.physics.state.orientation_rpy_rad = (math.radians(15.0), math.radians(-12.0), 0.0)
    engine.set_hcd1_flight_mode("stabilize", target_altitude_m=3.0)

    ok, msg = engine.start(control_mode=ControlMode.HCD1_AUTONOMOUS)
    assert ok is True, msg
    try:
        for _ in range(80):  # 4.0 s
            frame = engine.step()
            assert frame.hcd1_result is not None
            assert frame.hcd1_result.error is None
        roll_deg = math.degrees(frame.drone_state.orientation_rpy_rad[0])
        pitch_deg = math.degrees(frame.drone_state.orientation_rpy_rad[1])
        assert abs(roll_deg) < 4.0
        assert abs(pitch_deg) < 4.0
    finally:
        engine.stop()


def test_phase4_position_hold_tracks_target_enu() -> None:
    """2. Position Hold: hold (1.5, -1.0, 2.0) m using HCD1's own navigation estimates."""
    engine = _make_engine()
    engine.physics.state.position_enu_m = (0.0, 0.0, 2.0)
    engine.set_hcd1_flight_mode(
        "position_hold",
        target_altitude_m=2.0,
        target_position_enu_m=(1.5, -1.0, 2.0),
    )

    ok, msg = engine.start(control_mode=ControlMode.HCD1_AUTONOMOUS)
    assert ok is True, msg
    try:
        for _ in range(180):  # 9.0 s
            frame = engine.step()
            assert frame.hcd1_result is not None
            assert frame.hcd1_result.error is None
        px, py, pz = frame.drone_state.position_enu_m
        horiz_err = math.hypot(px - 1.5, py - (-1.0))
        # Accounts for 0.6 m GPS noise + single-sample initial GPS origin offset
        assert horiz_err < 2.8, f"Horizontal error too large: {horiz_err:.2f} m"
        assert abs(pz - 2.0) < 0.6, f"Altitude error too large: {pz:.2f} m"
    finally:
        engine.stop()


def test_phase4_waypoint_navigation_progresses_toward_waypoints() -> None:
    """3. Waypoint Navigation: fly toward first waypoint (2.0, 0.0, 2.0) m."""
    engine = _make_engine()
    engine.physics.state.position_enu_m = (0.0, 0.0, 2.0)
    engine.set_hcd1_flight_mode("waypoint", target_altitude_m=2.0)

    ok, msg = engine.start(control_mode=ControlMode.HCD1_AUTONOMOUS)
    assert ok is True, msg
    try:
        min_dist_to_wp0 = float("inf")
        for _ in range(180):  # 9.0 s
            frame = engine.step()
            assert frame.hcd1_result is not None
            assert frame.hcd1_result.error is None
            px, py, pz = frame.drone_state.position_enu_m
            d = math.sqrt((px - 2.0) ** 2 + py ** 2 + (pz - 2.0) ** 2)
            min_dist_to_wp0 = min(min_dist_to_wp0, d)
        assert min_dist_to_wp0 < 1.2, f"Never approached WP0 (2,0,2): min_dist={min_dist_to_wp0:.2f} m"
    finally:
        engine.stop()


def test_phase4_environmental_wind_noise_and_comm_interruption() -> None:
    """4. Environmental Testing: wind, turbulence, elevated sensor noise, and comm loss."""
    engine = _make_engine(
        wind_enu=(1.2, -0.6, 0.0),
        turbulence=0.8,
        imu_cfg=ImuConfig(accel_noise_std_m_s2=0.08, gyro_noise_std_dps=0.9),
        gps_cfg=GpsConfig(horizontal_noise_std_m=1.2, vertical_noise_std_m=1.5),
    )
    engine.set_hcd1_flight_mode("altitude_hold", target_altitude_m=2.0)
    ok, _ = engine.start(control_mode=ControlMode.HCD1_AUTONOMOUS)
    assert ok is True

    try:
        for _ in range(100):  # 5.0 s in wind & noise
            frame = engine.step()
            assert frame.hcd1_result is not None
            assert frame.hcd1_result.error is None
        assert 1.0 <= frame.drone_state.position_enu_m[2] <= 3.2

        # Interrupt communication mid-flight
        engine.adapter.stop()
        err_frame = engine.step()
        assert err_frame.hcd1_result is not None
        assert err_frame.hcd1_result.connected is False
        safe_frame = engine.step()
        assert safe_frame.active_motor_commands == (0.0, 0.0, 0.0, 0.0)
    finally:
        engine.stop()


def test_phase4_performance_benchmark_metrics() -> None:
    """5. Performance Benchmarking: latency, loop rate, estimation RMSE, comm reliability."""
    engine = _make_engine()
    engine.set_hcd1_flight_mode("altitude_hold", target_altitude_m=2.0)
    ok, _ = engine.start(control_mode=ControlMode.HCD1_AUTONOMOUS)
    assert ok is True

    latencies_ms: list[float] = []
    alt_sq_errs: list[float] = []
    ori_sq_errs: list[float] = []
    pos_sq_errs: list[float] = []
    success_count = 0
    total_steps = 150

    try:
        for _ in range(total_steps):
            t0 = time.perf_counter()
            frame = engine.step()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            res = frame.hcd1_result
            if res is not None and res.connected and res.error is None:
                success_count += 1
                if res.actual_altitude_m is not None:
                    alt_sq_errs.append((res.actual_altitude_m - frame.drone_state.position_enu_m[2]) ** 2)
                if res.actual_orientation_deg is not None:
                    r_t, p_t, _ = (math.degrees(v) for v in frame.drone_state.orientation_rpy_rad)
                    r_e, p_e, _ = res.actual_orientation_deg
                    ori_sq_errs.append(((r_e - r_t) ** 2 + (p_e - p_t) ** 2) * 0.5)
                if res.actual_position_enu_m is not None:
                    tx, ty, _ = frame.drone_state.position_enu_m
                    ex, ey, _ = res.actual_position_enu_m
                    pos_sq_errs.append((ex - tx) ** 2 + (ey - ty) ** 2)
    finally:
        engine.stop()

    mean_ms = sum(latencies_ms) / len(latencies_ms)
    max_hz = 1000.0 / mean_ms
    alt_rmse = math.sqrt(sum(alt_sq_errs) / len(alt_sq_errs))
    ori_rmse = math.sqrt(sum(ori_sq_errs) / len(ori_sq_errs))
    pos_rmse = math.sqrt(sum(pos_sq_errs) / len(pos_sq_errs))
    reliability = 100.0 * success_count / total_steps

    print(
        f"\n[BENCHMARK] steps={total_steps} mean_step={mean_ms:.2f}ms max_hz={max_hz:.1f}Hz "
        f"alt_rmse={alt_rmse:.3f}m ori_rmse={ori_rmse:.2f}deg pos_rmse={pos_rmse:.3f}m "
        f"comm_reliability={reliability:.1f}%"
    )
    assert reliability == 100.0
    assert mean_ms < 25.0
    assert alt_rmse < 0.35
    assert ori_rmse < 5.0
