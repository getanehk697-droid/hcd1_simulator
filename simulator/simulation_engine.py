"""Simulation engine coordinating physics, sensors, and HCD1 closed-loop control."""

from __future__ import annotations

import copy
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from integration.hcd1_adapter import Hcd1Adapter, Hcd1StepResult
from integration.project_loader import IntegrationConfig, ProjectInspectionReport
from mission.arena import ArenaScenario
from mission.decision_engine import MissionDecisionEngine
from mission.manager import MissionManager
from mission.state import (
    MissionEvent,
    MissionFailureReason,
    MissionProgress,
    MissionStatus,
)
from sensors.camera import CameraFrame, SceneObject, SimulatedCamera
from sensors.gps import GpsReading
from sensors.sensor_manager import SensorBundle, SensorManager
from simulator.drone_model import DroneState
from simulator.environment import EnvironmentSample
from simulator.physics import DemoFlightTarget, QuadcopterPhysics

_HCD1_ROOT = Path(__file__).resolve().parents[2]
if str(_HCD1_ROOT) not in sys.path:
    sys.path.append(str(_HCD1_ROOT))

from vision.awareness import AwarenessSnapshot, EnvironmentalAwareness  # noqa: E402
from vision.camera_input import CameraFrameInput  # noqa: E402


class SimulationStatus(str, Enum):
    """Lifecycle states of the flight simulator."""

    STOPPED = "stopped"
    RUNNING = "running"
    PAUSED = "paused"


class ControlMode(str, Enum):
    """Control architectures available in the desktop simulator."""

    DEMO = "demo"
    SIM_AUTONOMOUS = "sim_autonomous"
    HCD1_ASSISTED = "hcd1_assisted"
    HCD1_AUTONOMOUS = "hcd1_autonomous"
    FREE_FLIGHT = "free_flight"
    DIRECT_MOTOR = "direct_motor"


@dataclass(frozen=True)
class SimulationFrame:
    """Complete immutable snapshot of one simulation tick for UI and tests."""

    status: SimulationStatus
    control_mode: ControlMode
    step_count: int
    drone_state: DroneState
    environment: EnvironmentSample
    sensors: SensorBundle
    hcd1_result: Hcd1StepResult | None
    active_motor_commands: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    camera_frame: CameraFrame | None = None
    awareness: AwarenessSnapshot | None = None
    mission: MissionProgress | None = None
    mission_events: tuple[MissionEvent, ...] = ()
    mission_decision_history: tuple[dict[str, Any], ...] = ()
    estimated_position_enu_m: tuple[float, float, float] | None = None
    estimated_orientation_rpy_rad: tuple[float, float, float] | None = None
    estimated_position_uncertainty_m: float | None = None


@dataclass
class Hcd1SetpointConfig:
    """Setpoint configuration passed to HCD1's flight controller."""

    mode: str = "altitude_hold"  # stabilize, altitude_hold, position_hold, waypoint, trajectory
    target_altitude_m: float = 2.0
    target_position_enu_m: tuple[float, float, float] = (0.0, 0.0, 2.0)
    target_yaw_deg: float = 0.0


class SimulationEngine:
    """Coordinates physics, simulated sensors, and closed-loop HCD1 integration."""

    _EARTH_RADIUS_M = 6378137.0

    def __init__(
        self,
        physics: QuadcopterPhysics | None = None,
        sensor_manager: SensorManager | None = None,
        adapter: Hcd1Adapter | None = None,
        base_dt_s: float = 0.05,
        camera: SimulatedCamera | None = None,
        awareness: EnvironmentalAwareness | None = None,
    ) -> None:
        self.physics = physics or QuadcopterPhysics()
        self.sensor_manager = sensor_manager or SensorManager()
        self.adapter = adapter or Hcd1Adapter()
        self.camera = camera or SimulatedCamera()
        self.awareness = awareness or EnvironmentalAwareness()
        self.base_dt_s = base_dt_s
        self.speed_multiplier: float = 1.0
        self.status: SimulationStatus = SimulationStatus.STOPPED
        self.control_mode: ControlMode = ControlMode.DEMO
        self.step_count: int = 0
        self.hcd1_setpoint: Hcd1SetpointConfig = Hcd1SetpointConfig()
        self.gps_outage: bool = False
        self._last_hcd1_motors: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._project_report: ProjectInspectionReport | None = None
        self._integration_config: IntegrationConfig = IntegrationConfig()
        self.mission_manager = MissionManager(decision_engine=MissionDecisionEngine(camera_recovery_steps=8))
        self.mission_last_error: str | None = None
        self._manual_throttle = 0.0
        self._free_flight_inputs = (0.0, 0.0, 0.0, 0.0)
        self._direct_motor_commands = (0.0, 0.0, 0.0, 0.0)

    @property
    def demo_mode(self) -> bool:
        return self.control_mode is ControlMode.DEMO

    @property
    def project_report(self) -> ProjectInspectionReport | None:
        return self._project_report

    @property
    def manual_throttle(self) -> float:
        """Current collective throttle input used by Free Flight mode."""
        return self._manual_throttle

    @property
    def direct_motor_commands(self) -> tuple[float, float, float, float]:
        """Current normalized motor setpoints used by Direct Motor mode."""
        return self._direct_motor_commands

    def set_manual_throttle(self, throttle: float) -> None:
        """Set the Free Flight collective throttle in the normalized [0, 1] range."""
        if not math.isfinite(throttle) or not 0.0 <= throttle <= 1.0:
            raise ValueError("Manual throttle must be finite and in [0.0, 1.0].")
        self._manual_throttle = throttle

    def set_free_flight_inputs(
        self,
        roll: float,
        pitch: float,
        yaw: float,
        throttle_direction: float,
    ) -> None:
        """Set momentary keyboard axes; throttle direction is -1, 0, or +1."""
        inputs = (roll, pitch, yaw, throttle_direction)
        if any(not math.isfinite(value) for value in inputs):
            raise ValueError("Free Flight inputs must be finite.")
        if any(not -1.0 <= value <= 1.0 for value in inputs):
            raise ValueError("Free Flight inputs must be in [-1.0, 1.0].")
        self._free_flight_inputs = inputs

    def set_direct_motor_commands(
        self,
        commands: Sequence[float],
    ) -> None:
        """Set four normalized simulated motor commands in [0, 1]."""
        if len(commands) != 4:
            raise ValueError("Direct Motor mode requires exactly four motor commands.")
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in commands):
            raise ValueError("Direct motor commands must be finite and in [0.0, 1.0].")
        self._direct_motor_commands = (commands[0], commands[1], commands[2], commands[3])

    def set_project(
        self,
        report: ProjectInspectionReport,
        config: IntegrationConfig | None = None,
    ) -> None:
        """Attach an inspected HCD1 project (does not execute it until start)."""
        self._project_report = report
        self._integration_config = config or IntegrationConfig()

    def configure_arena(self, scenario: ArenaScenario) -> None:
        """Load a simulated course; ground truth stays outside the awareness input."""
        if self.status is SimulationStatus.RUNNING:
            raise RuntimeError("Stop the simulation before configuring an Awareness Arena.")

        from waypoint_manager import VirtualObstacle

        scene_objects = [
            SceneObject(
                object_id=str(item["object_id"]),
                category=str(item["category"]),
                center_enu_m=tuple(float(value) for value in item["center_enu_m"]),
                size_wh_m=tuple(float(value) for value in item["size_wh_m"]),
                color_rgb=tuple(int(value) for value in item["color_rgb"]),
                velocity_enu_m_s=tuple(
                    float(value)
                    for value in item.get("velocity_enu_m_s", (0.0, 0.0, 0.0))
                ),
                shape=str(item.get("shape", "box")),
                orientation_yaw_rad=float(item.get("orientation_yaw_rad", 0.0)),
            )
            for item in scenario.scene_objects
        ]
        self.camera.config.random_seed = scenario.camera_random_seed
        self.camera.set_scene_objects(scene_objects)
        self.camera.config.visibility = scenario.camera_visibility
        self.camera.config.enabled = scenario.camera_enabled
        self.camera.config.noise_std = scenario.camera_noise_std
        self.camera.config.depth_noise_std_m = scenario.camera_depth_noise_std_m
        self.camera.config.depth_dropout_probability = (
            scenario.camera_depth_dropout_probability
        )
        self.camera.config.object_dropout_probability = (
            scenario.camera_object_dropout_probability
        )
        self.camera.config.frame_dropout_probability = (
            scenario.camera_frame_dropout_probability
        )
        self.physics.environment.reset()
        self.physics.environment.config.wind_velocity_enu = scenario.wind_velocity_enu
        self.physics.environment.config.turbulence_intensity = scenario.turbulence_intensity
        self.physics.environment.config.obstacles = [
            VirtualObstacle(
                center_xy_m=tuple(float(value) for value in item["center_xy_m"]),
                radius_m=float(item["radius_m"]),
                height_m=float(item["height_m"]),
                name=str(item["name"]),
            )
            for item in scenario.mapped_obstacles
        ]
        self.sensor_manager.reset()
        self.gps_outage = scenario.gps_outage
        self.awareness.reset()

    def _estimated_position_from_sensors(
        self,
        bundle: SensorBundle,
        hcd1_result: Hcd1StepResult | None,
    ) -> tuple[float, float, float] | None:
        """Return a position estimate from GPS output, not physics ground truth."""
        if (
            hcd1_result is not None
            and hcd1_result.ekf_position_enu_m is not None
            and all(math.isfinite(value) for value in hcd1_result.ekf_position_enu_m)
        ):
            return hcd1_result.ekf_position_enu_m

        if self.gps_outage or bundle.gps is None or bundle.gps.fix_type != "3D_FIX":
            return None
        return self._gps_position_to_enu(bundle.gps)

    def _gps_position_to_enu(
        self,
        reading: GpsReading,
    ) -> tuple[float, float, float] | None:
        if (
            not all(
                math.isfinite(value)
                for value in (
                    reading.latitude_deg,
                    reading.longitude_deg,
                    reading.altitude_m,
                )
            )
            or not -90.0 <= reading.latitude_deg <= 90.0
            or not -180.0 <= reading.longitude_deg <= 180.0
        ):
            return None
        gps_config = self.sensor_manager.gps.config
        latitude_origin_rad = math.radians(gps_config.origin_latitude_deg)
        latitude_delta_rad = (
            reading.latitude_deg - gps_config.origin_latitude_deg
        ) * math.pi / 180.0
        longitude_delta_rad = (
            reading.longitude_deg - gps_config.origin_longitude_deg
        ) * math.pi / 180.0
        return (
            longitude_delta_rad
            * self._EARTH_RADIUS_M
            * max(0.1, math.cos(latitude_origin_rad)),
            latitude_delta_rad * self._EARTH_RADIUS_M,
            reading.altitude_m - gps_config.origin_altitude_m,
        )

    def sample_navigation_position(self) -> tuple[float, float, float] | None:
        """Take a simulated GPS sample for mission initialization."""
        env = self.physics.environment.sample(
            self.physics.state.position_enu_m[2],
            self.physics.state.sim_time_s,
        )
        sensors = self.sensor_manager.collect(
            self.physics.state,
            env,
            datetime.now(timezone.utc),
        )
        return self._estimated_position_from_sensors(sensors, None)

    def sample_mission_start_position(self) -> tuple[float, float, float] | None:
        """Sample simulator-local coordinates for mission startup, bypassing outage gating."""
        env = self.physics.environment.sample(
            self.physics.state.position_enu_m[2],
            self.physics.state.sim_time_s,
        )
        sensors = self.sensor_manager.collect(
            self.physics.state,
            env,
            datetime.now(timezone.utc),
        )
        if sensors.gps is None:
            return None
        return self._gps_position_to_enu(sensors.gps)

    @staticmethod
    def _estimated_orientation_from_imu(
        bundle: SensorBundle,
    ) -> tuple[float, float, float] | None:
        """Estimate tilt from gravity and heading from a tilt-compensated magnetometer."""
        if bundle.imu is None:
            return None
        accel_x, accel_y, accel_z = bundle.imu.accel_m_s2
        accel_norm = math.sqrt(accel_x**2 + accel_y**2 + accel_z**2)
        if (
            not all(math.isfinite(value) for value in (*bundle.imu.accel_m_s2, *bundle.imu.mag_ut))
            or not 0.85 * 9.80665 <= accel_norm <= 1.15 * 9.80665
        ):
            return None
        roll = math.atan2(accel_y, accel_z)
        pitch = math.atan2(-accel_x, math.hypot(accel_y, accel_z))
        mag_x, mag_y, mag_z = bundle.imu.mag_ut
        corrected_x = mag_x * math.cos(pitch) + mag_z * math.sin(pitch)
        corrected_y = (
            mag_x * math.sin(roll) * math.sin(pitch)
            + mag_y * math.cos(roll)
            - mag_z * math.sin(roll) * math.cos(pitch)
        )
        if math.hypot(corrected_x, corrected_y) <= 1e-6:
            return None
        yaw = math.atan2(corrected_x, corrected_y)
        return roll, pitch, yaw

    def _estimated_orientation_uncertainty_rad(
        self,
        bundle: SensorBundle,
    ) -> float | None:
        """Return a rough tilt/magnetic heading uncertainty from simulator noise settings."""
        orientation = self._estimated_orientation_from_imu(bundle)
        if orientation is None or bundle.imu is None:
            return None
        accel_norm = math.sqrt(sum(value**2 for value in bundle.imu.accel_m_s2))
        imu_config = self.sensor_manager.imu.config
        gravity_residual = abs(accel_norm - 9.80665) / 9.80665
        tilt_sigma = (
            imu_config.accel_noise_std_m_s2 / 9.80665 + gravity_residual
        )
        horizontal_magnetic_field = math.hypot(
            bundle.imu.mag_ut[0],
            bundle.imu.mag_ut[1],
        )
        heading_sigma = (
            imu_config.mag_noise_std_ut / horizontal_magnetic_field
            if horizontal_magnetic_field > 1e-6
            else math.inf
        )
        uncertainty = math.sqrt(2.0 * tilt_sigma**2 + heading_sigma**2)
        return uncertainty if math.isfinite(uncertainty) else None

    def set_demo_flight_mode(self, mode: str, target_altitude_m: float = 2.0) -> None:
        """Update built-in demonstration flight pattern."""
        previous = self.physics.demo_target
        anchor_x, anchor_y = previous.hover_position_enu_m or previous.pattern_center_enu_m or (
            self.physics.state.position_enu_m[0],
            self.physics.state.position_enu_m[1],
        )
        if mode != previous.mode:
            anchor_x = self.physics.state.position_enu_m[0]
            anchor_y = self.physics.state.position_enu_m[1]
        self.physics.demo_target = DemoFlightTarget(
            mode=mode,
            target_altitude_m=target_altitude_m,
            hover_position_enu_m=(anchor_x, anchor_y) if mode == "hover" else None,
            pattern_center_enu_m=(anchor_x, anchor_y) if mode in ("orbit", "figure8") else None,
        )

    def set_hcd1_flight_mode(
        self,
        mode: str,
        target_altitude_m: float = 2.0,
        target_position_enu_m: tuple[float, float, float] | None = None,
    ) -> None:
        """Update desired setpoint sent to HCD1's FlightController."""
        pos = target_position_enu_m or (0.0, 0.0, target_altitude_m)
        self.hcd1_setpoint = Hcd1SetpointConfig(
            mode=mode,
            target_altitude_m=target_altitude_m,
            target_position_enu_m=pos,
        )

    def start(
        self,
        connect_hcd1: bool = False,
        control_mode: ControlMode | None = None,
    ) -> tuple[bool, str]:
        """Start the simulator in a selected demo, manual, or HCD1 control mode."""
        if control_mode is not None:
            requested_mode = control_mode
        elif connect_hcd1:
            requested_mode = ControlMode.HCD1_AUTONOMOUS
        else:
            requested_mode = ControlMode.DEMO

        if requested_mode is ControlMode.SIM_AUTONOMOUS:
            self.control_mode = ControlMode.SIM_AUTONOMOUS
            self.status = SimulationStatus.RUNNING
            return True, "Simulation started in Simulator Autonomous Mode (built-in mission decisions)."

        if requested_mode in (ControlMode.FREE_FLIGHT, ControlMode.DIRECT_MOTOR):
            self.control_mode = requested_mode
            self.status = SimulationStatus.RUNNING
            if requested_mode is ControlMode.FREE_FLIGHT:
                return True, "Free Flight started (keyboard inputs drive simulated motors)."
            return True, "Direct Motor mode started (sliders drive simulated motors)."

        if requested_mode in (ControlMode.HCD1_ASSISTED, ControlMode.HCD1_AUTONOMOUS):
            if self._project_report is None:
                return False, "Cannot start HCD1 mode: no HCD1 project loaded."
            try:
                info = self.adapter.start(
                    self._project_report,
                    self._integration_config,
                    enable_estimation=True,
                )
                if (
                    requested_mode is ControlMode.HCD1_AUTONOMOUS
                    and not self.adapter.has_flight_controller
                ):
                    self.adapter.stop()
                    return (
                        False,
                        "HCD1 Autonomous Mode requires flight_controller.py in the loaded project.",
                    )
                self.control_mode = requested_mode
                self._last_hcd1_motors = (0.0, 0.0, 0.0, 0.0)
                self.status = SimulationStatus.RUNNING
                return (
                    True,
                    f"{requested_mode.value} started: {info.get('drone_name', 'HCD1')} "
                    f"v{info.get('software_version', '?')} "
                    f"(modules: {', '.join(info.get('loaded_modules', []))})",
                )
            except Exception as exc:
                self.status = SimulationStatus.STOPPED
                return False, f"HCD1 connection failed: {exc}"

        self.control_mode = ControlMode.DEMO
        self.status = SimulationStatus.RUNNING
        return True, "Simulation started in Demo Mode (simulator autopilot)."

    def pause(self) -> None:
        if self.status is SimulationStatus.RUNNING:
            self.status = SimulationStatus.PAUSED

    def resume(self) -> None:
        if self.status is SimulationStatus.PAUSED:
            self.status = SimulationStatus.RUNNING

    def stop(self) -> None:
        self.adapter.stop()
        self._last_hcd1_motors = (0.0, 0.0, 0.0, 0.0)
        self._free_flight_inputs = (0.0, 0.0, 0.0, 0.0)
        self.status = SimulationStatus.STOPPED

    def emergency_stop(self) -> None:
        """Immediately zero simulated motors and halt the simulation."""
        self._last_hcd1_motors = (0.0, 0.0, 0.0, 0.0)
        self._manual_throttle = 0.0
        self._free_flight_inputs = (0.0, 0.0, 0.0, 0.0)
        self._direct_motor_commands = (0.0, 0.0, 0.0, 0.0)
        self.physics.state.motor_commands_normalized = (0.0, 0.0, 0.0, 0.0)
        self.stop()

    def reset(self) -> SimulationFrame:
        """Reset physics, sensors, HCD1 worker, and step counter."""
        was_running = self.status is SimulationStatus.RUNNING
        self.physics.reset()
        self.sensor_manager.reset()
        self.camera.reset()
        self.awareness.reset()
        self.adapter.reset_worker()
        self.mission_manager.reset()
        self.mission_last_error = None
        self._last_hcd1_motors = (0.0, 0.0, 0.0, 0.0)
        self._manual_throttle = 0.0
        self._free_flight_inputs = (0.0, 0.0, 0.0, 0.0)
        self._direct_motor_commands = (0.0, 0.0, 0.0, 0.0)
        self.step_count = 0
        env = self.physics.environment.sample(0.0, 0.0)
        bundle = self.sensor_manager.collect(self.physics.state, env, datetime.now(timezone.utc))
        if self.gps_outage:
            bundle = replace(bundle, gps=None)
        if not was_running:
            self.status = SimulationStatus.STOPPED
        return SimulationFrame(
            status=self.status,
            control_mode=self.control_mode,
            step_count=0,
            drone_state=copy.deepcopy(self.physics.state),
            environment=env,
            sensors=bundle,
            hcd1_result=None,
            active_motor_commands=(0.0, 0.0, 0.0, 0.0),
        )

    def step(self) -> SimulationFrame:
        """Advance one simulation tick.

        In HCD1_AUTONOMOUS mode, only HCD1 motor commands drive physics—there is
        never a silent fallback to the demo autopilot.
        """
        dt = self.base_dt_s * self.speed_multiplier
        if self.control_mode is ControlMode.FREE_FLIGHT:
            roll, pitch, yaw, throttle_direction = self._free_flight_inputs
            self._manual_throttle = max(
                0.0,
                min(1.0, self._manual_throttle + throttle_direction * 0.5 * dt),
            )
            motor_override: tuple[float, float, float, float] | None = (
                self.physics.compute_manual_motor_commands(
                    self._manual_throttle,
                    roll,
                    pitch,
                    yaw,
                )
            )
        elif self.control_mode is ControlMode.DIRECT_MOTOR:
            motor_override = self._direct_motor_commands
        elif self.control_mode is ControlMode.HCD1_AUTONOMOUS:
            motor_override = self._last_hcd1_motors
        else:
            motor_override = None  # Demo autopilot drives physics in DEMO & HCD1_ASSISTED

        state, env = self.physics.step(dt_s=dt, motor_commands=motor_override)
        now_utc = datetime.now(timezone.utc)
        bundle = self.sensor_manager.collect(state, env, now_utc)
        if self.gps_outage:
            bundle = replace(bundle, gps=None)
        self.camera.step_scene(dt)
        cam_frame = self.camera.capture(state, now_utc)
        cam_input = CameraFrameInput(
            frame_id=cam_frame.frame_id,
            timestamp=cam_frame.timestamp,
            image_rgb=cam_frame.image_rgb,
            fov_deg=cam_frame.fov_deg,
            is_simulated=True,
            valid=cam_frame.valid,
            depth_m=cam_frame.depth_m,
            depth_noise_std_m=cam_frame.depth_noise_std_m,
        )

        hcd1_result: Hcd1StepResult | None = None
        if self.control_mode in (ControlMode.HCD1_ASSISTED, ControlMode.HCD1_AUTONOMOUS):
            sp_dict = {
                "mode": self.hcd1_setpoint.mode,
                "target_altitude_m": self.hcd1_setpoint.target_altitude_m,
                "target_position_enu_m": list(self.hcd1_setpoint.target_position_enu_m),
                "target_yaw_deg": self.hcd1_setpoint.target_yaw_deg,
            }
            hcd1_result = self.adapter.step(
                bundle,
                flight_control_enabled=True,
                setpoint=sp_dict,
                dt_s=dt,
                gps_outage=self.gps_outage,
            )
            if self.control_mode is ControlMode.HCD1_AUTONOMOUS:
                if hcd1_result.error or not hcd1_result.connected or hcd1_result.motor_commands is None:
                    # Safe simulated behavior: zero motors, never fall back to demo autopilot
                    self._last_hcd1_motors = (0.0, 0.0, 0.0, 0.0)
                else:
                    self._last_hcd1_motors = hcd1_result.motor_commands

        planned_route: tuple[tuple[float, float, float], ...] = ()
        if hcd1_result and hcd1_result.route_state:
            planned_route = tuple(
                tuple(float(c) for c in wp)
                for wp in hcd1_result.route_state.get("planned_waypoints", [])
            )
        elif self.mission_manager.status is MissionStatus.ACTIVE:
            planned_route = self.mission_manager.planned_route

        estimated_position = self._estimated_position_from_sensors(bundle, hcd1_result)
        estimated_orientation = self._estimated_orientation_from_imu(bundle)
        orientation_uncertainty_rad = self._estimated_orientation_uncertainty_rad(bundle)
        estimated_yaw = (
            estimated_orientation[2] if estimated_orientation is not None else None
        )
        position_uncertainty_m = None
        if (
            hcd1_result is not None
            and hcd1_result.position_std_m is not None
            and math.isfinite(hcd1_result.position_std_m)
            and hcd1_result.position_std_m >= 0.0
        ):
            position_uncertainty_m = hcd1_result.position_std_m
        elif bundle.gps is not None and not self.gps_outage:
            gps_config = self.sensor_manager.gps.config
            position_uncertainty_m = math.sqrt(
                2.0 * gps_config.horizontal_noise_std_m**2
                + gps_config.vertical_noise_std_m**2
            )
        gps_available = bundle.gps is not None and not self.gps_outage
        awareness_snap = self.awareness.process_frame(
            cam_input,
            drone_pos_enu_m=estimated_position,
            drone_yaw_rad=estimated_yaw,
            planned_route=planned_route,
            drone_orientation_rpy_rad=estimated_orientation,
            position_uncertainty_m=position_uncertainty_m,
            orientation_uncertainty_rad=orientation_uncertainty_rad,
        )

        mission_progress: MissionProgress | None = None
        self.mission_last_error = None
        if self.mission_manager.current_mission is not None and self.mission_manager.status is not MissionStatus.IDLE:
            try:
                if hcd1_result is not None:
                    ekf_position = estimated_position
                    navigation_confidence = hcd1_result.navigation_confidence
                elif self.control_mode in (ControlMode.SIM_AUTONOMOUS, ControlMode.DEMO):
                    ekf_position = estimated_position
                    navigation_confidence = 0.6 if gps_available else None
                else:
                    ekf_position = None
                    navigation_confidence = None
                self.mission_manager.score_ground_truth_collision(
                    state.position_enu_m,
                    self.physics.environment.config.obstacles,
                )
                mission_progress = self.mission_manager.update(
                    ekf_position,
                    awareness_snap,
                    navigation_confidence,
                    gps_available,
                    cam_frame.valid,
                    sum(
                        1
                        for reading in (
                            bundle.imu,
                            bundle.barometer,
                            bundle.gps if not self.gps_outage else None,
                            bundle.ultrasonic_distance_cm,
                        )
                        if reading is not None
                    ),
                )
            except Exception as exc:
                self.mission_last_error = f"{type(exc).__name__}: {exc}"
                self.mission_manager.fail(
                    MissionFailureReason.INTERNAL_ERROR,
                    self.mission_last_error,
                )

        if mission_progress is None and self.mission_manager.current_mission is not None:
            mission_progress = self.mission_manager.progress(None)

        if (
            self.control_mode is ControlMode.SIM_AUTONOMOUS
            and mission_progress is not None
        ):
            if mission_progress.status is MissionStatus.ACTIVE:
                target = self.mission_manager.current_route_target
                if target is not None:
                    self.physics.demo_target = DemoFlightTarget(
                        mode="position",
                        target_altitude_m=target[2],
                        target_position_enu_m=target,
                    )
                else:
                    hold = mission_progress.current_waypoint or state.position_enu_m
                    self.physics.demo_target = DemoFlightTarget(
                        mode="position",
                        target_altitude_m=hold[2],
                        target_position_enu_m=hold,
                    )
            elif mission_progress.status in (
                MissionStatus.HOLDING,
                MissionStatus.PAUSED,
                MissionStatus.AWAITING_RECOVERY,
                MissionStatus.CANCELLED,
                MissionStatus.COMPLETED,
                MissionStatus.FAILED,
            ):
                hold = state.position_enu_m
                self.physics.demo_target = DemoFlightTarget(
                    mode="position",
                    target_altitude_m=hold[2],
                    target_position_enu_m=hold,
                )

        decision_history = tuple(
            {
                "step": self.step_count,
                "action": item[0],
                "reason": item[1],
                "confidence": item[2],
            }
            for item in self.mission_manager.decision_history[-20:]
        )

        self.step_count += 1
        return SimulationFrame(
            status=self.status,
            control_mode=self.control_mode,
            step_count=self.step_count,
            drone_state=copy.deepcopy(state),
            environment=env,
            sensors=bundle,
            hcd1_result=hcd1_result,
            active_motor_commands=state.motor_commands_normalized,
            camera_frame=cam_frame,
            awareness=awareness_snap,
            mission=mission_progress,
            mission_events=tuple(self.mission_manager.events[-40:]),
            mission_decision_history=decision_history,
            estimated_position_enu_m=estimated_position,
            estimated_orientation_rpy_rad=estimated_orientation,
            estimated_position_uncertainty_m=position_uncertainty_m,
        )
