"""HCD1 integration adapter connecting simulator sensors and motor actuators to HCD1."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from integration.communication import JsonSubprocessChannel, SubprocessIpcError
from integration.project_loader import IntegrationConfig, ProjectInspectionReport
from sensors.sensor_manager import SensorBundle


@dataclass(frozen=True)
class Hcd1StepResult:
    """Structured output returned from one HCD1 software execution step."""

    connected: bool
    has_valid_sensor_data: bool = False
    distance_cm: float | None = None
    data_sources: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()
    missing_inputs: tuple[str, ...] = ()
    invalid_inputs: tuple[str, ...] = ()
    stale_inputs: tuple[str, ...] = ()
    channel_statuses: dict[str, str] = field(default_factory=dict)
    estimates: dict[str, dict[str, Any]] = field(default_factory=dict)
    log_records_written: int = 0
    # Phase 3: Closed-loop flight controller outputs
    motor_commands: tuple[float, float, float, float] | None = None
    controller_status: str = "idle"
    flight_mode: str = "none"
    command_timestamp: str | None = None
    desired_orientation_deg: tuple[float, float, float] | None = None
    desired_altitude_m: float | None = None
    desired_position_enu_m: tuple[float, float, float] | None = None
    actual_orientation_deg: tuple[float, float, float] | None = None
    actual_altitude_m: float | None = None
    actual_position_enu_m: tuple[float, float, float] | None = None
    controller_reason: str = ""
    # Phase 5: EKF & Route state
    ekf_position_enu_m: tuple[float, float, float] | None = None
    ekf_velocity_enu_m_s: tuple[float, float, float] | None = None
    position_std_m: float | None = None
    navigation_confidence: float | None = None
    origin_locked: bool = False
    route_state: dict[str, Any] | None = None
    error: str | None = None


def validate_motor_commands(raw: Any) -> tuple[float, float, float, float]:
    """Validate that HCD1 returned 4 finite motor commands in [0.0, 1.0]."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"Expected 4 motor commands, got {raw!r}")
    validated: list[float] = []
    for idx, val in enumerate(raw):
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise ValueError(f"Motor {idx} command is not numeric: {val!r}")
        fval = float(val)
        if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
            raise ValueError(f"Motor {idx} command out of [0.0, 1.0] bounds: {fval!r}")
        validated.append(fval)
    return (validated[0], validated[1], validated[2], validated[3])


class Hcd1Adapter:
    """Manages isolated HCD1 execution and translates sensor/actuator data."""

    def __init__(self) -> None:
        self._channel: JsonSubprocessChannel | None = None
        self._connected: bool = False
        self._drone_name: str = ""
        self._software_version: str = ""
        self._loaded_modules: tuple[str, ...] = ()
        self._has_flight_controller: bool = False

    @property
    def is_connected(self) -> bool:
        return self._connected and self._channel is not None and self._channel.is_running

    @property
    def has_flight_controller(self) -> bool:
        return self._has_flight_controller

    @property
    def software_info(self) -> str:
        if not self._connected:
            return "Disconnected (Demo Mode)"
        return f"{self._drone_name} v{self._software_version}"

    @property
    def loaded_modules(self) -> tuple[str, ...]:
        return self._loaded_modules

    def start(
        self,
        report: ProjectInspectionReport,
        config: IntegrationConfig | None = None,
        enable_estimation: bool = True,
    ) -> dict[str, Any]:
        """Launch the isolated HCD1 worker and initialize HCD1 modules."""
        self.stop()
        if not report.exists or not report.hcd1_compatible:
            raise RuntimeError(
                "Project is not HCD1-compatible: "
                + ("; ".join(report.missing_interfaces or report.errors) or "unknown error")
            )

        cfg = config or IntegrationConfig()
        worker_path = Path(__file__).resolve().parent / "hcd1_worker.py"
        py_exe = cfg.python_executable or sys.executable
        channel = JsonSubprocessChannel(
            [py_exe, "-u", str(worker_path)],
            cwd=report.project_dir,
        )
        channel.start()

        try:
            resp = channel.send_request(
                {
                    "cmd": "init",
                    "project_dir": str(report.project_dir),
                    "enable_csv_logging": cfg.enable_csv_logging,
                    "enable_estimation": enable_estimation,
                },
                timeout_s=8.0,
            )
        except SubprocessIpcError:
            channel.stop()
            raise

        if not resp.get("ok"):
            err = resp.get("error", "Unknown HCD1 initialization error")
            channel.stop()
            raise RuntimeError(err)

        self._channel = channel
        self._connected = True
        self._drone_name = str(resp.get("drone_name", "HCD1"))
        self._software_version = str(resp.get("software_version", "unknown"))
        self._loaded_modules = tuple(resp.get("loaded_modules", ()))
        self._has_flight_controller = bool(resp.get("has_flight_controller", False))
        return resp

    def reset_worker(self) -> None:
        """Reset HCD1 estimator and flight controller state inside the subprocess."""
        if self.is_connected and self._channel is not None:
            self._channel.send_request({"cmd": "reset"}, timeout_s=3.0)

    def set_route(
        self,
        waypoints: list[tuple[float, float, float]],
        obstacles: list[dict[str, Any]] | None = None,
        start_pos_enu: tuple[float, float, float] = (0.0, 0.0, 2.0),
    ) -> dict[str, Any]:
        """Send ordered waypoints and virtual obstacles to HCD1's WaypointManager."""
        if not self.is_connected or self._channel is None:
            raise RuntimeError("HCD1 adapter is not connected.")
        return self._channel.send_request(
            {
                "cmd": "set_route",
                "waypoints": [list(w) for w in waypoints],
                "obstacles": obstacles or [],
                "start_pos_enu": list(start_pos_enu),
            },
            timeout_s=3.0,
        )

    def pause_route(self) -> None:
        if self.is_connected and self._channel is not None:
            self._channel.send_request({"cmd": "pause_route"}, timeout_s=3.0)

    def resume_route(self) -> None:
        if self.is_connected and self._channel is not None:
            self._channel.send_request({"cmd": "resume_route"}, timeout_s=3.0)

    def cancel_route(self) -> None:
        if self.is_connected and self._channel is not None:
            self._channel.send_request({"cmd": "cancel_route"}, timeout_s=3.0)

    def step(
        self,
        bundle: SensorBundle,
        flight_control_enabled: bool = False,
        setpoint: dict[str, Any] | None = None,
        dt_s: float = 0.05,
        gps_outage: bool = False,
    ) -> Hcd1StepResult:
        """Send simulated sensor readings to HCD1 and return Navigation + Motor outputs."""
        if not self.is_connected or self._channel is None:
            return Hcd1StepResult(connected=False, error="HCD1 adapter is not connected.")

        sensors_dict = bundle.to_dict()
        if gps_outage:
            sensors_dict["gps"] = None

        try:
            resp = self._channel.send_request(
                {
                    "cmd": "step",
                    "sensors": sensors_dict,
                    "flight_control_enabled": flight_control_enabled,
                    "setpoint": setpoint or {},
                    "dt_s": dt_s,
                },
                timeout_s=5.0,
            )
        except SubprocessIpcError as exc:
            self._connected = False
            return Hcd1StepResult(connected=False, error=str(exc))

        if not resp.get("ok"):
            return Hcd1StepResult(
                connected=True,
                error=str(resp.get("error", "HCD1 step failed")),
            )

        motors: tuple[float, float, float, float] | None = None
        if "motor_commands" in resp and resp["motor_commands"] is not None:
            try:
                motors = validate_motor_commands(resp["motor_commands"])
            except ValueError as exc:
                return Hcd1StepResult(
                    connected=True,
                    error=f"Invalid HCD1 motor command output rejected: {exc}",
                )

        def _vec3_or_none(val: Any) -> tuple[float, float, float] | None:
            if isinstance(val, (list, tuple)) and len(val) == 3:
                return (float(val[0]), float(val[1]), float(val[2]))
            return None

        ekf_dict = resp.get("ekf") or {}
        return Hcd1StepResult(
            connected=True,
            has_valid_sensor_data=bool(resp.get("has_valid_sensor_data", False)),
            distance_cm=resp.get("distance_cm"),
            data_sources=tuple(resp.get("data_sources", ())),
            issues=tuple(resp.get("issues", ())),
            missing_inputs=tuple(resp.get("missing_inputs", ())),
            invalid_inputs=tuple(resp.get("invalid_inputs", ())),
            stale_inputs=tuple(resp.get("stale_inputs", ())),
            channel_statuses=dict(resp.get("channel_statuses", {})),
            estimates=dict(resp.get("estimates", {})),
            log_records_written=int(resp.get("log_records_written", 0)),
            motor_commands=motors,
            controller_status=str(resp.get("controller_status", "idle")),
            flight_mode=str(resp.get("flight_mode", "none")),
            command_timestamp=resp.get("command_timestamp"),
            desired_orientation_deg=_vec3_or_none(resp.get("desired_orientation_deg")),
            desired_altitude_m=resp.get("desired_altitude_m"),
            desired_position_enu_m=_vec3_or_none(resp.get("desired_position_enu_m")),
            actual_orientation_deg=_vec3_or_none(resp.get("actual_orientation_deg")),
            actual_altitude_m=resp.get("actual_altitude_m"),
            actual_position_enu_m=_vec3_or_none(resp.get("actual_position_enu_m")),
            controller_reason=str(resp.get("controller_reason", "")),
            ekf_position_enu_m=_vec3_or_none(ekf_dict.get("position_enu_m")),
            ekf_velocity_enu_m_s=_vec3_or_none(ekf_dict.get("velocity_enu_m_s")),
            position_std_m=ekf_dict.get("position_std_m"),
            navigation_confidence=ekf_dict.get("confidence"),
            origin_locked=bool(ekf_dict.get("origin_locked", False)),
            route_state=resp.get("route"),
        )

    def stop(self) -> None:
        """Cleanly shut down the isolated HCD1 subprocess."""
        if self._channel is not None:
            self._channel.stop()
            self._channel = None
        self._connected = False
        self._loaded_modules = ()
        self._has_flight_controller = False
