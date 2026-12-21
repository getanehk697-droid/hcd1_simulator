"""Isolated subprocess worker that loads and runs the user's HCD1 project.

Launched ONLY after explicit user confirmation. Injects a SensorProvider into
HCD1's SensorSystem(provider=...) and runs the closed-loop pipeline:
  SensorSystem -> SensorFusion -> NavigationEstimator -> EKF -> WaypointManager -> FlightController
"""

from __future__ import annotations

import json
import math
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def main() -> int:
    sensor_system = None
    fusion = None
    navigation = None
    logger = None
    provider = None
    flight_controller = None
    fc_module = None
    ekf_module = None
    origin_init = None
    ekf = None
    wp_module = None
    waypoint_mgr = None

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")

            if cmd == "shutdown":
                sys.stdout.write(json.dumps({"ok": True, "status": "shutdown"}) + "\n")
                sys.stdout.flush()
                return 0

            if cmd == "init":
                project_dir = str(Path(req["project_dir"]).resolve())
                if project_dir not in sys.path:
                    sys.path.insert(0, project_dir)

                import config as hcd1_config
                import navigation as hcd1_navigation
                import sensor_fusion as hcd1_fusion
                import sensor_logging as hcd1_logging
                import sensors as hcd1_sensors

                try:
                    import flight_controller as hcd1_fc
                    fc_module = hcd1_fc
                except ImportError:
                    fc_module = None

                try:
                    import ekf_navigation as hcd1_ekf
                    ekf_module = hcd1_ekf
                except ImportError:
                    ekf_module = None

                try:
                    import waypoint_manager as hcd1_wp
                    wp_module = hcd1_wp
                except ImportError:
                    wp_module = None

                class SimulatorSensorProvider:
                    """Bridges simulator JSON sensor bundles into HCD1 SensorSnapshot."""

                    source = hcd1_sensors.MeasurementSource.SIMULATED

                    def __init__(self) -> None:
                        self._bundle: dict[str, Any] | None = None

                    def initialize(self) -> None:
                        self._bundle = None

                    def set_bundle(self, bundle: dict[str, Any]) -> None:
                        self._bundle = bundle

                    def collect_readings(self) -> Any:
                        if self._bundle is None:
                            return hcd1_sensors.SensorSnapshot(
                                source=hcd1_sensors.MeasurementSource.SIMULATED,
                                collected_at=datetime.now(timezone.utc),
                            )
                        b = self._bundle
                        ts = _parse_iso(b["timestamp"])
                        imu = b["imu"]
                        baro = b["barometer"]
                        ax, ay, az = imu["accel_m_s2"]
                        gx, gy, gz = imu["gyro_dps"]
                        dist_cm = b.get("ultrasonic_distance_cm")

                        return hcd1_sensors.SensorSnapshot(
                            acceleration=hcd1_sensors.Measurement(
                                value=hcd1_sensors.Vector3(float(ax), float(ay), float(az)),
                                timestamp=_parse_iso(imu["timestamp"]),
                                source=hcd1_sensors.MeasurementSource.SIMULATED,
                                unit=hcd1_sensors.MeasurementUnit.METERS_PER_SECOND_SQUARED,
                            ),
                            angular_velocity=hcd1_sensors.Measurement(
                                value=hcd1_sensors.Vector3(float(gx), float(gy), float(gz)),
                                timestamp=_parse_iso(imu["timestamp"]),
                                source=hcd1_sensors.MeasurementSource.SIMULATED,
                                unit=hcd1_sensors.MeasurementUnit.DEGREES_PER_SECOND,
                            ),
                            distance=(
                                hcd1_sensors.Measurement(
                                    value=float(dist_cm),
                                    timestamp=ts,
                                    source=hcd1_sensors.MeasurementSource.SIMULATED,
                                    unit=hcd1_sensors.MeasurementUnit.CENTIMETERS,
                                )
                                if dist_cm is not None
                                else None
                            ),
                            temperature=hcd1_sensors.Measurement(
                                value=float(baro["temperature_c"]),
                                timestamp=_parse_iso(baro["timestamp"]),
                                source=hcd1_sensors.MeasurementSource.SIMULATED,
                                unit=hcd1_sensors.MeasurementUnit.CELSIUS,
                            ),
                            humidity=hcd1_sensors.Measurement(
                                value=float(b["humidity_percent"]),
                                timestamp=ts,
                                source=hcd1_sensors.MeasurementSource.SIMULATED,
                                unit=hcd1_sensors.MeasurementUnit.PERCENT,
                            ),
                            light_level=hcd1_sensors.Measurement(
                                value=float(b["light_level"]),
                                timestamp=ts,
                                source=hcd1_sensors.MeasurementSource.SIMULATED,
                                unit=hcd1_sensors.MeasurementUnit.RELATIVE_LIGHT_LEVEL,
                            ),
                            source=hcd1_sensors.MeasurementSource.SIMULATED,
                            collected_at=ts,
                        )

                provider = SimulatorSensorProvider()
                sensor_system = hcd1_sensors.SensorSystem(provider=provider)
                sensor_system.initialize()

                enable_est = bool(req.get("enable_estimation", True))
                try:
                    fusion = hcd1_fusion.SensorFusion(enable_estimation=enable_est)
                except TypeError:
                    fusion = hcd1_fusion.SensorFusion()
                fusion.initialize()

                navigation = hcd1_navigation.NavigationEstimator()
                navigation.initialize()

                loaded_modules = [
                    "config",
                    "sensors",
                    "sensor_fusion",
                    "navigation",
                    "sensor_logging",
                ]
                if fc_module is not None:
                    flight_controller = fc_module.FlightController()
                    flight_controller.initialize()
                    loaded_modules.append("flight_controller")

                if ekf_module is not None:
                    home_dict = req.get("home_origin")
                    fixed = (
                        ekf_module.GeodeticPoint(
                            float(home_dict["latitude_deg"]),
                            float(home_dict["longitude_deg"]),
                            float(home_dict["altitude_m"]),
                        )
                        if home_dict
                        else None
                    )
                    origin_init = ekf_module.HomeOriginInitializer(
                        required_samples=int(req.get("origin_samples", 10)),
                        fixed_origin=fixed,
                    )
                    ekf = ekf_module.NavigationEkf()
                    ekf.reset()
                    loaded_modules.append("ekf_navigation")

                if wp_module is not None:
                    waypoint_mgr = wp_module.WaypointManager()
                    loaded_modules.append("waypoint_manager")

                if req.get("enable_csv_logging", False):
                    log_path = Path(project_dir) / hcd1_config.SENSOR_LOG_PATH
                    sink = hcd1_logging.CsvSensorLogSink(log_path)
                else:
                    sink = hcd1_logging.InMemorySensorLogSink()
                logger = hcd1_logging.SensorDataLogger(sink)

                resp = {
                    "ok": True,
                    "drone_name": getattr(hcd1_config, "DRONE_NAME", "HCD1"),
                    "software_version": getattr(hcd1_config, "SOFTWARE_VERSION", "unknown"),
                    "loaded_modules": loaded_modules,
                    "has_flight_controller": flight_controller is not None,
                }
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
                continue

            if cmd == "reset":
                if fusion is not None:
                    fusion.initialize()
                if flight_controller is not None:
                    flight_controller.reset()
                if origin_init is not None:
                    origin_init.reset()
                if ekf is not None:
                    ekf.reset()
                if waypoint_mgr is not None:
                    waypoint_mgr.reset()
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
                continue

            if cmd == "set_route":
                if waypoint_mgr is None or wp_module is None:
                    raise RuntimeError("waypoint_manager module not loaded.")
                wps = [tuple(float(c) for c in w) for w in req.get("waypoints", [])]
                obs = [
                    wp_module.VirtualObstacle(
                        center_xy_m=(float(o["center_xy_m"][0]), float(o["center_xy_m"][1])),
                        radius_m=float(o["radius_m"]),
                        height_m=float(o.get("height_m", 10.0)),
                        name=str(o.get("name", "obstacle")),
                    )
                    for o in req.get("obstacles", [])
                ]
                start_pos = tuple(float(c) for c in req.get("start_pos_enu", (0.0, 0.0, 2.0)))
                snap = waypoint_mgr.set_route(wps, obs, start_pos_enu=start_pos)  # type: ignore[arg-type]
                sys.stdout.write(
                    json.dumps({
                        "ok": True,
                        "route": {
                            "status": snap.status.value,
                            "current_index": snap.current_index,
                            "total_waypoints": snap.total_waypoints,
                            "planned_waypoints": [list(p) for p in snap.planned_waypoints],
                        },
                    })
                    + "\n"
                )
                sys.stdout.flush()
                continue

            if cmd == "pause_route":
                if waypoint_mgr is not None and ekf is not None:
                    waypoint_mgr.pause(ekf.estimate().position_enu_m)
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
                continue

            if cmd == "resume_route":
                if waypoint_mgr is not None:
                    waypoint_mgr.resume()
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
                continue

            if cmd == "cancel_route":
                if waypoint_mgr is not None and ekf is not None:
                    waypoint_mgr.cancel(ekf.estimate().position_enu_m)
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
                continue

            if cmd == "step":
                if provider is None or sensor_system is None or fusion is None or navigation is None:
                    raise RuntimeError("Worker not initialized before step.")
                bundle = req["sensors"]
                dt_s = float(req.get("dt_s", 0.05))
                provider.set_bundle(bundle)
                snapshot = sensor_system.collect_readings()

                gps = bundle.get("gps")
                gps_lat_lon = None
                local_enu = None
                if gps is not None and gps.get("latitude_deg") is not None and gps.get("longitude_deg") is not None:
                    lat = float(gps["latitude_deg"])
                    lon = float(gps["longitude_deg"])
                    gps_alt = float(gps["altitude_m"])
                    gps_lat_lon = (lat, lon)
                    if origin_init is not None:
                        enu_frame = origin_init.update(lat, lon, gps_alt)
                        local_enu = enu_frame.geodetic_to_enu(lat, lon, gps_alt)

                baro_alt = bundle.get("barometer", {}).get("altitude_m")
                mag_ut = bundle.get("imu", {}).get("mag_ut")
                try:
                    fused = fusion.process(
                        snapshot,
                        baro_altitude_m=baro_alt,
                        gps_lat_lon=gps_lat_lon,
                        local_enu_m=local_enu,
                        mag_ut=tuple(mag_ut) if mag_ut is not None else None,
                        dt_s=dt_s,
                    )
                except TypeError:
                    fused = fusion.process(snapshot)

                nav_state = navigation.update(fused)
                log_records = logger.record_snapshot(snapshot, fused) if logger is not None else []

                # Phase 5 EKF prediction & measurement updates
                ekf_est = None
                if ekf is not None:
                    if nav_state.acceleration.valid and nav_state.acceleration.value is not None and nav_state.orientation.valid and nav_state.orientation.value is not None:
                        acc = nav_state.acceleration.value
                        ori = nav_state.orientation.value
                        ekf.predict(
                            dt_s,
                            (acc.x, acc.y, acc.z),
                            (math.radians(ori.x), math.radians(ori.y), math.radians(ori.z)),
                        )
                    if local_enu is not None:
                        ekf.update_gps_xy(local_enu[0], local_enu[1], r_std_m=0.6)
                    else:
                        ekf.mark_gps_outage()
                    if nav_state.altitude.valid and nav_state.altitude.value is not None:
                        ekf.update_altitude(float(nav_state.altitude.value), r_std_m=0.15)
                    ekf_est = ekf.estimate()

                # Waypoint manager update
                route_snap = None
                route_target = None
                if waypoint_mgr is not None and ekf_est is not None:
                    if waypoint_mgr.status.value in ("active", "paused", "completed", "cancelled"):
                        route_target, route_snap = waypoint_mgr.update(ekf_est.position_enu_m)

                # Run HCD1 FlightController if enabled
                ctrl_payload: dict[str, Any] = {}
                if flight_controller is not None and fc_module is not None and req.get("flight_control_enabled", False):
                    sp_dict = req.get("setpoint", {})
                    mode_str = sp_dict.get("mode", "altitude_hold")
                    try:
                        mode = fc_module.FlightMode(mode_str)
                    except ValueError:
                        mode = fc_module.FlightMode.ALTITUDE_HOLD

                    target_pos = tuple(sp_dict.get("target_position_enu_m", (0.0, 0.0, 2.0)))
                    target_alt = float(sp_dict.get("target_altitude_m", 2.0))
                    if mode_str == "waypoint" and route_target is not None:
                        # Drive toward active planned waypoint via position_hold outer loop
                        mode = fc_module.FlightMode.POSITION_HOLD
                        target_pos = route_target
                        target_alt = route_target[2]

                    sp = fc_module.FlightSetpoint(
                        mode=mode,
                        target_altitude_m=target_alt,
                        target_position_enu_m=target_pos,  # type: ignore[arg-type]
                        target_yaw_deg=float(sp_dict.get("target_yaw_deg", 0.0)),
                        sim_time_s=float(bundle.get("sim_time_s", 0.0)),
                    )
                    est_enu = ekf_est.position_enu_m if ekf_est is not None else local_enu
                    est_vel = ekf_est.velocity_enu_m_s if ekf_est is not None else None
                    cmd_out = flight_controller.update(
                        nav_state,
                        sp,
                        dt_s=dt_s,
                        estimated_enu_m=est_enu,
                        estimated_vel_enu_m_s=est_vel,
                    )
                    ctrl_payload = {
                        "motor_commands": list(cmd_out.motors),
                        "controller_status": cmd_out.status.value,
                        "flight_mode": mode_str,
                        "command_timestamp": cmd_out.timestamp.isoformat(),
                        "desired_orientation_deg": list(cmd_out.desired_orientation_deg),
                        "desired_altitude_m": cmd_out.desired_altitude_m,
                        "desired_position_enu_m": list(cmd_out.desired_position_enu_m),
                        "actual_orientation_deg": list(cmd_out.actual_orientation_deg) if cmd_out.actual_orientation_deg else None,
                        "actual_altitude_m": cmd_out.actual_altitude_m,
                        "actual_position_enu_m": list(cmd_out.actual_position_enu_m) if cmd_out.actual_position_enu_m else None,
                        "controller_reason": cmd_out.reason,
                        "commands_simulated": cmd_out.is_simulated,
                    }

                channel_statuses = {
                    name: reading.status.value for name, reading in nav_state.readings()
                }
                resp: dict[str, Any] = {
                    "ok": True,
                    "has_valid_sensor_data": nav_state.has_valid_sensor_data,
                    "distance_cm": nav_state.distance_cm,
                    "data_sources": [s.value for s in nav_state.data_sources],
                    "issues": list(nav_state.issues),
                    "missing_inputs": list(fused.missing_inputs),
                    "invalid_inputs": list(fused.invalid_inputs),
                    "stale_inputs": list(fused.stale_inputs),
                    "channel_statuses": channel_statuses,
                    "estimates": {
                        "orientation": {
                            "valid": nav_state.orientation.valid,
                            "status": nav_state.orientation.status.value,
                            "value": (
                                [nav_state.orientation.value.x, nav_state.orientation.value.y, nav_state.orientation.value.z]
                                if nav_state.orientation.valid and nav_state.orientation.value is not None
                                else None
                            ),
                            "reason": nav_state.orientation.reason,
                        },
                        "movement": {
                            "valid": nav_state.movement.valid,
                            "status": nav_state.movement.status.value,
                            "reason": nav_state.movement.reason,
                        },
                        "altitude": {
                            "valid": nav_state.altitude.valid,
                            "status": nav_state.altitude.status.value,
                            "value": nav_state.altitude.value if nav_state.altitude.valid else None,
                            "reason": nav_state.altitude.reason,
                        },
                        "position": {
                            "valid": nav_state.position.valid,
                            "status": nav_state.position.status.value,
                            "reason": nav_state.position.reason,
                        },
                    },
                    "log_records_written": len(log_records),
                    **ctrl_payload,
                }
                if ekf_est is not None:
                    resp["ekf"] = {
                        "position_enu_m": list(ekf_est.position_enu_m),
                        "velocity_enu_m_s": list(ekf_est.velocity_enu_m_s),
                        "position_std_m": ekf_est.position_std_m,
                        "altitude_std_m": ekf_est.altitude_std_m,
                        "confidence": ekf_est.confidence,
                        "gps_available": ekf_est.gps_available,
                        "origin_locked": origin_init.is_locked if origin_init is not None else False,
                    }
                if route_snap is not None:
                    resp["route"] = {
                        "status": route_snap.status.value,
                        "current_index": route_snap.current_index,
                        "total_waypoints": route_snap.total_waypoints,
                        "current_waypoint": list(route_snap.current_waypoint) if route_snap.current_waypoint else None,
                        "next_waypoint": list(route_snap.next_waypoint) if route_snap.next_waypoint else None,
                        "distance_to_current_m": route_snap.distance_to_current_m,
                        "progress": route_snap.progress,
                        "planned_waypoints": [list(p) for p in route_snap.planned_waypoints],
                    }

                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
                continue

            sys.stdout.write(json.dumps({"ok": False, "error": f"Unknown command: {cmd}"}) + "\n")
            sys.stdout.flush()

        except Exception as exc:
            err_payload = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            sys.stdout.write(json.dumps(err_payload) + "\n")
            sys.stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
