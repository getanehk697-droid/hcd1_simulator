"""Main desktop window for the HCD1 Flight Simulator."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QImage, QKeyEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QSplitter, QTabWidget, QVBoxLayout, QWidget

from integration.project_loader import inspect_project
from gcs.camera import LocalWebcamCapture
from gcs.controller import (
    ControllerSnapshot,
    PygameControllerBackend,
    map_controller_inputs,
)
from gcs.mission_file import (
    MissionDocument,
    MissionFileError,
    load_mission_file,
    save_mission_file,
)
from simulator.simulation_engine import ControlMode, SimulationEngine, SimulationFrame, SimulationStatus
# Assignment 5 wiring: root-level modules live at the project root, two levels
# above this ui package. Append the project root so those imports resolve,
# mirroring the sys.path precedent used by hcd1_simulator/simulation_engine.py.
_HCD1_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_HCD1_PROJECT_ROOT) not in sys.path:
    sys.path.append(str(_HCD1_PROJECT_ROOT))
from esp32_link import Esp32Link  # Assignment 5 wiring
from mpu6050_provider import Mpu6050Provider  # Assignment 5 wiring
from camera_adapter import CameraBackend, CameraInputAdapter, CameraStatus  # Assignment 5 wiring
from data_sources import DataSourceManager  # Assignment 5 wiring
from ui.console import SystemConsole
from ui.controls import SimulationControlsPanel
from ui.flight_control_panel import FlightControlPanel
from ui.manual_flight_panel import ManualFlightPanel
from ui.navigation_dashboard import NavigationDashboard
from ui.project_dialog import ProjectInspectionDialog
from ui.telemetry import TelemetryPanel
from ui.viewport import DroneViewport3D
from ui.mission_dashboard import MissionDashboard
from ui.vision_dashboard import VisionDashboard
from mission.arena import AwarenessArena
from mission.state import MissionStatus
from benchmarks.awareness_benchmark import run_scenario_validation


class MainWindow(QMainWindow):
    """Top-level PySide6 window uniting 3D view, telemetry, controls, and console."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("HCD1 Flight Simulator — Hypercon Drone 1")
        self.resize(1320, 840)

        self.engine = SimulationEngine(base_dt_s=0.05)
        self._desired_control_mode = ControlMode.DEMO
        self._operating_mode = "manual"
        self._last_tick_wall = time.perf_counter()
        self._loop_hz = 0.0
        self._controller_devices = ()
        self._controller_offsets: tuple[float, ...] = ()
        self._controller_snapshot = ControllerSnapshot(
            False,
            None,
            (),
            (),
            datetime.now(timezone.utc),
        )

        def _utc_clock() -> datetime:
            return datetime.now(timezone.utc)

        self._clock = _utc_clock

        # Assignment 5: hardware providers
        self._esp32_link: Esp32Link | None = None
        self._mpu6050_provider: Mpu6050Provider | None = None
        self._camera_adapter: CameraInputAdapter | None = None
        self._data_source_manager = DataSourceManager(clock=self._clock)
        try:
            self._controller_backend: PygameControllerBackend | None = (
                PygameControllerBackend()
            )
            self._controller_error: str | None = None
        except RuntimeError as error:
            self._controller_backend = None
            self._controller_error = str(error)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        self.controls = SimulationControlsPanel()
        self.viewport = DroneViewport3D()
        self.telemetry = TelemetryPanel()
        self.flight_control = FlightControlPanel()
        self.manual_flight = ManualFlightPanel()
        self.nav_dashboard = NavigationDashboard()
        self.vision_dashboard = VisionDashboard()
        self.mission_dashboard = MissionDashboard(AwarenessArena.list_scenarios())
        self.console = SystemConsole()
        self._mission_scenario_name = "open"
        self._mission_difficulty = 1.0
        self._last_mission_error_logged: str | None = None
        open_scenario_index = self.mission_dashboard.combo_scenario.findData("open")
        if open_scenario_index >= 0:
            self.mission_dashboard.combo_scenario.setCurrentIndex(open_scenario_index)

        self.right_tabs = QTabWidget()
        self.right_tabs.addTab(self.flight_control, "Flight Control")
        self.right_tabs.addTab(self.manual_flight, "Manual Flight")
        self.right_tabs.addTab(self.nav_dashboard, "Navigation")
        self.right_tabs.addTab(self.vision_dashboard, "Vision / Awareness")
        self.right_tabs.addTab(self.mission_dashboard, "Mission")
        self.right_tabs.addTab(self.telemetry, "Telemetry")

        top_split = QSplitter(Qt.Orientation.Horizontal)
        top_split.addWidget(self.viewport)
        top_split.addWidget(self.right_tabs)
        top_split.setStretchFactor(0, 3)
        top_split.setStretchFactor(1, 1)

        main_split = QSplitter(Qt.Orientation.Vertical)
        main_split.addWidget(top_split)
        main_split.addWidget(self.console)
        main_split.setStretchFactor(0, 4)
        main_split.setStretchFactor(1, 1)

        root.addWidget(self.controls)
        root.addWidget(main_split, stretch=1)

        # Timer for 20 Hz simulation loop
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._on_tick)
        self._controller_timer = QTimer(self)
        self._controller_timer.setInterval(100)
        self._controller_timer.timeout.connect(self._poll_controller)
        self._controller_timer.start()

        # Connect UI signals
        self.controls.load_project_clicked.connect(self._on_load_project)
        self.controls.start_clicked.connect(self._on_start)
        self.controls.pause_resume_clicked.connect(self._on_pause_resume)
        self.controls.stop_clicked.connect(self._on_stop)
        self.controls.reset_clicked.connect(self._on_reset)
        self.controls.speed_changed.connect(self._on_speed_changed)
        self.controls.demo_mode_changed.connect(self._on_demo_mode_changed)
        self.controls.custom_arena_selected.connect(self._on_custom_arena_selected)
        self.controls.wind_changed.connect(self._on_wind_changed)
        self.controls.operating_mode_changed.connect(self._on_operating_mode_changed)
        self.manual_flight.free_flight_clicked.connect(self._on_free_flight_start)
        self.manual_flight.direct_motor_clicked.connect(self._on_direct_motor_start)
        self.manual_flight.throttle_changed.connect(self.engine.set_manual_throttle)
        self.manual_flight.motor_commands_changed.connect(self._set_direct_motor_commands)
        self.manual_flight.controller_device_selected.connect(
            self._on_controller_device_selected
        )
        self.manual_flight.controller_connect_requested.connect(
            self._on_controller_device_selected
        )
        self.manual_flight.controller_calibration_requested.connect(
            self._calibrate_controller
        )

        self.flight_control.enable_hcd1_autonomous_clicked.connect(
            lambda: self._switch_control_mode(ControlMode.HCD1_AUTONOMOUS)
        )
        self.flight_control.enable_sim_autonomous_clicked.connect(
            lambda: self._switch_control_mode(ControlMode.SIM_AUTONOMOUS)
        )
        self.flight_control.enable_hcd1_assisted_clicked.connect(
            lambda: self._switch_control_mode(ControlMode.HCD1_ASSISTED)
        )
        self.flight_control.disable_hcd1_clicked.connect(
            lambda: self._switch_control_mode(ControlMode.DEMO)
        )
        self.flight_control.emergency_stop_clicked.connect(self._on_emergency_stop)
        self.flight_control.reset_sim_clicked.connect(self._on_reset)
        self.flight_control.hcd1_mode_changed.connect(self._on_hcd1_mode_changed)

        self.nav_dashboard.start_demo_route_clicked.connect(self._on_start_obstacle_route)
        self.nav_dashboard.pause_route_clicked.connect(lambda: self.engine.adapter.pause_route())
        self.nav_dashboard.resume_route_clicked.connect(lambda: self.engine.adapter.resume_route())
        self.nav_dashboard.cancel_route_clicked.connect(lambda: self.engine.adapter.cancel_route())
        self.nav_dashboard.gps_outage_toggled.connect(self._on_gps_outage_toggled)

        self.vision_dashboard.lighting_changed.connect(self._on_lighting_changed)
        self.vision_dashboard.visibility_changed.connect(self._on_visibility_changed)
        self.vision_dashboard.camera_interrupted_toggled.connect(self._on_camera_interrupted)
        self.vision_dashboard.camera_source_apply_clicked.connect(
            self._on_camera_source_selected
        )
        self.mission_dashboard.scenario_selected.connect(self._on_mission_scenario_selected)
        self.mission_dashboard.mission_start_clicked.connect(self._on_mission_start)
        self.mission_dashboard.mission_pause_clicked.connect(self._on_mission_pause)
        self.mission_dashboard.mission_resume_clicked.connect(self._on_mission_resume)
        self.mission_dashboard.mission_cancel_clicked.connect(self._on_mission_cancel)
        self.mission_dashboard.arena_reset_clicked.connect(self._on_mission_reset)
        self.mission_dashboard.scenario_validation_clicked.connect(
            self._on_validate_scenario
        )
        self.mission_dashboard.save_mission_clicked.connect(self._on_save_mission)
        self.mission_dashboard.load_mission_clicked.connect(self._on_load_mission)

        self.local_camera = LocalWebcamCapture(self)
        self.local_camera.frame_ready.connect(self.vision_dashboard.set_local_camera_frame)
        self.local_camera.status_changed.connect(self._on_local_camera_status)
        try:
            camera_devices = tuple(
                (bytes(device.id()).hex(), device.description())
                for device in self.local_camera.available_devices()
            )
            self.vision_dashboard.set_local_camera_devices(camera_devices)
        except RuntimeError as error:
            self.vision_dashboard.set_camera_status(
                f"ERROR: camera discovery failed: {error}"
            )
            self.console.log("ERROR", f"Camera discovery failed: {error}")
        else:
            self.vision_dashboard.set_camera_status("SIMULATED FORWARD CAMERA [SIM]")
        self._initialize_hardware_providers()
        if self._controller_error is not None:
            self.manual_flight.set_controller_snapshot(
                ControllerSnapshot(
                    False,
                    None,
                    (),
                    (),
                    datetime.now(timezone.utc),
                    error=self._controller_error,
                )
            )
        self.manual_flight.set_operating_enabled(True)
        self.flight_control.set_operating_enabled(True)
        self.mission_dashboard.set_planning_enabled(False)

        self._apply_dark_theme()
        self._manual_pressed_keys: set[int] = set()
        self._application = QApplication.instance()
        if self._application is not None:
            self._application.installEventFilter(self)
        self.console.log("INFO", "HCD1 Flight Simulator initialized in Demonstration Mode.")
        self.console.log("INFO", "Click 'Load HCD1 Project...' to inspect and connect your HCD1 software, or press Start for Demo Mode.")
        initial_frame = self.engine.reset()
        try:
            initial_scenario = AwarenessArena.get_scenario(self._mission_scenario_name)
            self.mission_dashboard.update_scenario_description(initial_scenario.description)
            initial_mission = AwarenessArena.create_mission(self._mission_scenario_name)
            self.mission_dashboard.set_waypoints(initial_mission.waypoints_enu_m)
            self.mission_dashboard.edit_mission_name.setText(initial_mission.name)
        except (KeyError, ValueError) as exc:
            self.console.log("ERROR", f"Could not initialize mission scenario: {exc}")
        self._render_frame(initial_frame)

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #111827; color: #e2e8f0; font-family: "Segoe UI"; }
            QGroupBox { border: 1px solid #334155; border-radius: 4px; margin-top: 8px; padding-top: 8px; font-weight: bold; color: #38bdf8; }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
            QPushButton { background-color: #1e293b; border: 1px solid #334155; border-radius: 4px; padding: 5px 10px; }
            QPushButton:hover { background-color: #334155; }
            QPushButton:disabled { color: #64748b; background-color: #0f172a; }
            QComboBox, QDoubleSpinBox { background-color: #1e293b; border: 1px solid #334155; padding: 3px 6px; border-radius: 3px; }
            """
        )

    def _on_load_project(self) -> None:
        default_dir = str(Path(__file__).resolve().parents[2])
        folder = QFileDialog.getExistingDirectory(self, "Select HCD1 Python Project Folder", default_dir)
        if not folder:
            return

        self.console.log("MODULE", f"Inspecting project folder (static AST, no execution): {folder}")
        report = inspect_project(folder)
        dialog = ProjectInspectionDialog(report, self)
        if dialog.exec():
            cfg = dialog.integration_config()
            self.engine.set_project(report, cfg)
            self._desired_control_mode = (
                ControlMode.HCD1_AUTONOMOUS if report.hcd1_compatible else ControlMode.DEMO
            )
            self.controls.set_project_label(
                f"Loaded: {report.project_dir.name} ({report.integration_status})",
                ready=report.hcd1_compatible,
            )
            self.console.log("MODULE", f"Project confirmed: {report.project_dir} [{report.integration_status}]")
            for lim in report.limitations:
                self.console.log("WARN", lim)
        else:
            self.console.log("INFO", "Project loading cancelled by user.")

    def _switch_control_mode(self, mode: ControlMode) -> None:
        self._clear_free_flight_keys()
        self._desired_control_mode = mode
        if self.engine.status in (SimulationStatus.RUNNING, SimulationStatus.PAUSED):
            self._on_stop()
            self._on_start()
        else:
            self.console.log("HCD1", f"Control mode set to {mode.value}. Press Start to run.")

    def _on_free_flight_start(self) -> None:
        if self._operating_mode != "manual":
            return
        self._start_manual_mode(ControlMode.FREE_FLIGHT)

    def _on_direct_motor_start(self) -> None:
        if self._operating_mode != "manual":
            return
        self.engine.set_direct_motor_commands(self.manual_flight.motor_command_values())
        self._start_manual_mode(ControlMode.DIRECT_MOTOR)

    def _start_manual_mode(self, mode: ControlMode) -> None:
        if self.engine.mission_manager.status in (
            MissionStatus.ACTIVE,
            MissionStatus.HOLDING,
            MissionStatus.PAUSED,
            MissionStatus.AWAITING_RECOVERY,
        ):
            self.engine.mission_manager.cancel()
            self.mission_dashboard.set_enabled_state(False, False)
            self.viewport.set_navigation_overlays([], [])

        self._clear_free_flight_keys()
        if mode is ControlMode.FREE_FLIGHT:
            self.engine.set_manual_throttle(self.manual_flight.throttle_slider.value() / 100.0)
        self._desired_control_mode = mode
        self._switch_control_mode(mode)
        if self.engine.status is SimulationStatus.STOPPED:
            self._on_start()
        if mode is ControlMode.FREE_FLIGHT and self.engine.status is SimulationStatus.RUNNING:
            self.viewport.setFocus()

    def _set_direct_motor_commands(
        self,
        motor_0: float,
        motor_1: float,
        motor_2: float,
        motor_3: float,
    ) -> None:
        self.engine.set_direct_motor_commands((motor_0, motor_1, motor_2, motor_3))

    def _clear_free_flight_keys(self) -> None:
        self._manual_pressed_keys.clear()
        self.engine.set_free_flight_inputs(0.0, 0.0, 0.0, 0.0)

    def _update_free_flight_inputs(self) -> None:
        if (
            self._operating_mode != "manual"
            or self.engine.control_mode is not ControlMode.FREE_FLIGHT
            or (
                self._application is not None
                and self._application.applicationState()
                is not Qt.ApplicationState.ApplicationActive
            )
        ):
            self.engine.set_free_flight_inputs(0.0, 0.0, 0.0, 0.0)
            return
        try:
            mapping = self.manual_flight.keyboard_mapping()
            controller_mapping = self.manual_flight.controller_mapping()
            controller = map_controller_inputs(
                self._controller_snapshot,
                controller_mapping,
                self._controller_offsets,
            )
        except ValueError as error:
            message = f"Invalid manual input mapping: {error}"
            if getattr(self, "_last_input_error", None) != message:
                self.console.log("ERROR", message)
                self._last_input_error = message
            self.engine.set_free_flight_inputs(0.0, 0.0, 0.0, 0.0)
            return
        self._last_input_error = None
        keys = self._manual_pressed_keys
        key_value = lambda action: int(mapping[action]) in keys
        roll = (
            float(key_value("Roll left"))
            - float(key_value("Roll right"))
            + controller[0]
        )
        pitch = (
            float(key_value("Pitch forward"))
            - float(key_value("Pitch backward"))
            + controller[1]
        )
        yaw = (
            float(key_value("Yaw left"))
            - float(key_value("Yaw right"))
            + controller[2]
        )
        throttle = (
            float(key_value("Throttle up"))
            - float(key_value("Throttle down"))
            + controller[3]
        )
        roll, pitch, yaw, throttle = (
            max(-1.0, min(1.0, value))
            for value in (roll, pitch, yaw, throttle)
        )
        self.engine.set_free_flight_inputs(roll, pitch, yaw, throttle)

    def eventFilter(self, watched: object, event: QEvent) -> bool:
        key_events = (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)

        if event.type() == QEvent.Type.ApplicationDeactivate:
            self._clear_free_flight_keys()
        elif (
            event.type() == QEvent.Type.FocusOut
            and watched is self.viewport
            and self.engine.control_mode is ControlMode.FREE_FLIGHT
        ):
            self._clear_free_flight_keys()

        if (
            self.engine.control_mode is not ControlMode.FREE_FLIGHT
            or self._operating_mode != "manual"
            or event.type() not in key_events
            or not isinstance(event, QKeyEvent)
        ):
            return super().eventFilter(watched, event)

        key = event.key()
        try:
            manual_keys = set(self.manual_flight.keyboard_mapping().values())
        except ValueError:
            return super().eventFilter(watched, event)
        if key not in manual_keys:
            return super().eventFilter(watched, event)
        if event.isAutoRepeat():
            return True

        if event.type() == QEvent.Type.KeyPress:
            if QApplication.focusWidget() is not self.viewport:
                return super().eventFilter(watched, event)
            self._manual_pressed_keys.add(key)
        else:
            if key not in self._manual_pressed_keys:
                return super().eventFilter(watched, event)
            self._manual_pressed_keys.discard(key)

        self._update_free_flight_inputs()
        return True

    def _on_hcd1_mode_changed(self, mode: str, alt: float) -> None:
        self.engine.set_hcd1_flight_mode(mode, target_altitude_m=alt)
        self.console.log("HCD1", f"HCD1 flight mode set to '{mode}' (target Z={alt:.1f} m).")

    def _on_lighting_changed(self, brightness: float) -> None:
        self.engine.camera.config.brightness = brightness

    def _on_visibility_changed(self, visibility: float) -> None:
        self.engine.camera.config.visibility = visibility

    def _on_camera_interrupted(self, interrupted: bool) -> None:
        self.engine.camera.config.enabled = not interrupted
        self.console.log("WARN" if interrupted else "SENSOR", f"Simulated camera: {'INTERRUPTED' if interrupted else 'RESTORED'}.")

    def _on_mission_scenario_selected(self, scenario_name: str) -> None:
        self._mission_scenario_name = scenario_name
        try:
            scenario = AwarenessArena.get_scenario(scenario_name)
            self._mission_difficulty = scenario.difficulty
            self.mission_dashboard.spin_difficulty.setValue(scenario.difficulty)
            self.mission_dashboard.update_scenario_description(scenario.description)
            mission = AwarenessArena.create_mission(scenario_name)
            self.mission_dashboard.edit_mission_name.setText(mission.name)
            self.mission_dashboard.set_waypoints(mission.waypoints_enu_m)
        except (KeyError, ValueError) as exc:
            self.console.log("ERROR", f"Mission scenario unavailable: {exc}")

    def _on_validate_scenario(self) -> None:
        scenario_name = self._mission_scenario_name
        self.mission_dashboard.set_validation_result("Running synthetic validation...")
        try:
            result = run_scenario_validation(scenario_name)
        except (KeyError, ValueError, RuntimeError) as exc:
            self.mission_dashboard.set_validation_result("Validation failed")
            self.console.log("ERROR", f"Scenario validation failed: {exc}")
            return

        position = result["position_error_m"]["mean"]
        dimension = result["projected_dimension_error_m"]["width_mean_absolute"]
        f1 = result["detection"]["f1"]
        coverage = result["mapping"]["known_space_coverage"]
        position_text = f"{position:.2f} m" if position is not None else "n/a"
        dimension_text = f"{dimension:.2f} m" if dimension is not None else "n/a"
        f1_text = f"{f1:.2f}" if f1 is not None else "n/a"
        coverage_text = f"{coverage:.0%}" if coverage is not None else "n/a"
        self.mission_dashboard.set_validation_result(
            f"Synthetic | position {position_text}; projected-width MAE "
            f"{dimension_text}; F1 {f1_text}; map coverage {coverage_text}"
        )
        self.console.log(
            "BENCHMARK",
            f"{scenario_name}: {result['valid_frames']}/{result['frames']} valid frames; "
            f"synthetic position error {position_text}; projected-width MAE {dimension_text}.",
        )

    def _on_mission_start(self) -> None:
        try:
            if self._operating_mode != "mission_planning":
                self.controls.combo_operating_mode.setCurrentIndex(
                    self.controls.combo_operating_mode.findData("mission_planning")
                )
            difficulty = float(self.mission_dashboard.spin_difficulty.value())
            scenario = AwarenessArena.get_scenario(
                self._mission_scenario_name,
                difficulty,
            )
            if self.engine.status in (SimulationStatus.RUNNING, SimulationStatus.PAUSED):
                self._on_stop()
            start_position = self.engine.sample_mission_start_position()
            if start_position is None:
                raise RuntimeError("No simulated mission start coordinate is available.")
            self.engine.configure_arena(scenario)
            self.nav_dashboard.set_gps_outage_state(scenario.gps_outage)
            mission = AwarenessArena.create_mission(
                self._mission_scenario_name,
                difficulty,
            )
            mission = replace(
                mission,
                name=self.mission_dashboard.edit_mission_name.text().strip(),
                waypoints_enu_m=self.mission_dashboard.edited_waypoints(),
            )
            self.engine.mission_manager.create_mission(mission)
            progress = self.engine.mission_manager.start(start_position)
            if progress.status is not MissionStatus.ACTIVE:
                self.console.log(
                    "ERROR",
                    f"Mission could not start: {progress.failure_reason.value}.",
                )
                return
            route = [tuple(point) for point in progress.planned_route]
            self.viewport.set_navigation_overlays(route, [])
            self.mission_dashboard.set_enabled_state(True, False)
            self._desired_control_mode = ControlMode.SIM_AUTONOMOUS
            self._on_start()
            self.console.log(
                "MISSION",
                f"Started simulated scenario '{scenario.name}' at difficulty {difficulty:.1f}.",
            )
        except (KeyError, ValueError, RuntimeError) as exc:
            self.console.log("ERROR", f"Could not start mission: {exc}")

    def _on_save_mission(self) -> None:
        default_name = self.mission_dashboard.edit_mission_name.text().strip()
        path_text, _ = QFileDialog.getSaveFileName(
            self,
            "Save Simulated Mission",
            str(Path.cwd() / f"{default_name or 'hcd1-mission'}.json"),
            "HCD1 mission (*.json)",
        )
        if not path_text:
            return
        try:
            document = MissionDocument(
                name=default_name,
                scenario_name=self._mission_scenario_name,
                difficulty=float(self.mission_dashboard.spin_difficulty.value()),
                waypoints_enu_m=self.mission_dashboard.edited_waypoints(),
            )
            save_mission_file(Path(path_text), document)
        except (MissionFileError, ValueError, OSError) as error:
            self.mission_dashboard.set_validation_result("Mission save failed")
            self.console.log("ERROR", f"Could not save mission: {error}")
            return
        self.console.log("INFO", f"Saved simulated mission to {path_text}.")

    def _on_load_mission(self) -> None:
        path_text, _ = QFileDialog.getOpenFileName(
            self,
            "Load Simulated Mission",
            str(Path.cwd()),
            "HCD1 mission (*.json)",
        )
        if not path_text:
            return
        try:
            document = load_mission_file(Path(path_text))
            scenario = AwarenessArena.get_scenario(
                document.scenario_name,
                document.difficulty,
            )
        except (MissionFileError, KeyError, ValueError) as error:
            self.mission_dashboard.set_validation_result("Mission load failed")
            self.console.log("ERROR", f"Could not load mission: {error}")
            return

        scenario_index = self.mission_dashboard.combo_scenario.findData(
            document.scenario_name
        )
        if scenario_index < 0:
            self.console.log(
                "ERROR",
                f"Mission references unavailable Arena scenario '{document.scenario_name}'.",
            )
            return
        self.mission_dashboard.combo_scenario.setCurrentIndex(scenario_index)
        self._mission_difficulty = scenario.difficulty
        self.mission_dashboard.spin_difficulty.setValue(scenario.difficulty)
        self.mission_dashboard.edit_mission_name.setText(document.name)
        self.mission_dashboard.set_waypoints(document.waypoints_enu_m)
        self.console.log("INFO", f"Loaded simulated mission from {path_text}.")

    def _on_mission_pause(self) -> None:
        self.engine.mission_manager.pause()
        self.mission_dashboard.set_enabled_state(True, True)
        self.console.log("MISSION", "Mission paused.")

    def _on_mission_resume(self) -> None:
        self.engine.mission_manager.resume()
        self.mission_dashboard.set_enabled_state(True, False)
        self.console.log("MISSION", "Mission resumed.")

    def _on_mission_cancel(self) -> None:
        try:
            self.engine.mission_manager.cancel()
            self.viewport.set_navigation_overlays([], [])
            self.mission_dashboard.set_enabled_state(False, False)
            self.console.log("MISSION", "Mission cancelled.")
        except RuntimeError as exc:
            self.console.log("ERROR", f"Could not cancel mission: {exc}")

    def _on_mission_reset(self) -> None:
        self.engine.mission_manager.reset()
        self.viewport.set_navigation_overlays([], [])
        self.mission_dashboard.set_enabled_state(False, False)
        if self.engine.status is SimulationStatus.RUNNING and self.engine.control_mode is ControlMode.SIM_AUTONOMOUS:
            self._switch_control_mode(ControlMode.DEMO)
        self.console.log("MISSION", "Mission arena reset.")

    def _on_gps_outage_toggled(self, active: bool) -> None:
        self.engine.gps_outage = active
        self.console.log("WARN" if active else "SENSOR", f"Simulated GPS outage: {'ACTIVE' if active else 'CLEARED'}.")

    def _on_start_obstacle_route(self) -> None:
        if not self.engine.adapter.is_connected:
            self.console.log("WARN", "Load and start HCD1 Autonomous Mode before running an obstacle route.")
            return
        waypoints = [(3.5, 0.0, 2.0), (3.5, 3.5, 2.5), (0.0, 3.5, 2.0)]
        obstacles = [{"center_xy_m": [1.8, 0.0], "radius_m": 0.7, "height_m": 5.0, "name": "tower-1"}]
        resp = self.engine.adapter.set_route(waypoints, obstacles, start_pos_enu=self.engine.physics.state.position_enu_m)
        planned = [tuple(p) for p in resp.get("route", {}).get("planned_waypoints", waypoints)]
        self.engine.set_hcd1_flight_mode("waypoint", target_altitude_m=2.0)
        self.viewport.set_navigation_overlays(planned, [(1.8, 0.0, 0.7, 5.0)])
        self.console.log("HCD1", f"Obstacle-aware route planned with {len(planned)} waypoints.")

    def _on_emergency_stop(self) -> None:
        self._timer.stop()
        self._clear_free_flight_keys()
        self.engine.emergency_stop()
        self.manual_flight.reset_manual_commands()
        self.controls.set_running_state(False, False)
        self.console.log("ERROR", "EMERGENCY SIMULATION STOP triggered: simulated motors zeroed.")

    def _on_start(self) -> None:
        ok, msg = self.engine.start(control_mode=self._desired_control_mode)
        if not ok:
            self.console.log("ERROR", msg)
            self.controls.set_running_state(False, False)
            return
        self._last_tick_wall = time.perf_counter()
        channel = (
            "HCD1"
            if self.engine.control_mode in (ControlMode.HCD1_ASSISTED, ControlMode.HCD1_AUTONOMOUS)
            else "INFO"
        )
        self.console.log(channel, msg)
        self.controls.set_running_state(True, False)
        self._timer.start()
        if self.engine.control_mode is ControlMode.FREE_FLIGHT:
            self.viewport.setFocus()

    def _on_pause_resume(self) -> None:
        if self.engine.status is SimulationStatus.RUNNING:
            self.engine.pause()
            self._timer.stop()
            self.controls.set_running_state(False, True)
            self.console.log("INFO", "Simulation paused.")
        elif self.engine.status is SimulationStatus.PAUSED:
            self.engine.resume()
            self._timer.start()
            self.controls.set_running_state(True, False)
            self.console.log("INFO", "Simulation resumed.")

    def _on_stop(self) -> None:
        self._timer.stop()
        self._clear_free_flight_keys()
        self.engine.stop()
        self.controls.set_running_state(False, False)
        self.console.log("INFO", "Simulation stopped.")

    def _on_reset(self) -> None:
        self.viewport.clear_trail()
        frame = self.engine.reset()
        self._render_frame(frame)
        self.console.log("INFO", "Simulation reset to origin.")

    def _on_speed_changed(self, speed: float) -> None:
        self.engine.speed_multiplier = speed
        self.console.log("INFO", f"Simulation speed set to {speed:.2f}x.")

    def _on_demo_mode_changed(self, mode: str, alt: float) -> None:
        if self.engine.control_mode in (
            ControlMode.SIM_AUTONOMOUS,
            ControlMode.FREE_FLIGHT,
            ControlMode.DIRECT_MOTOR,
        ):
            if self.engine.mission_manager.status in (
                MissionStatus.ACTIVE,
                MissionStatus.HOLDING,
                MissionStatus.PAUSED,
                MissionStatus.AWAITING_RECOVERY,
            ):
                self.engine.mission_manager.cancel()
                self.mission_dashboard.set_enabled_state(False, False)
                self.viewport.set_navigation_overlays([], [])
            self._switch_control_mode(ControlMode.DEMO)
        self.engine.set_demo_flight_mode(mode, alt)
        self.console.log("INFO", f"Flight pattern set to '{mode}' (target alt {alt:.1f} m).")

    def _on_custom_arena_selected(self) -> None:
        if self._operating_mode != "mission_planning":
            self.controls.combo_operating_mode.setCurrentIndex(
                self.controls.combo_operating_mode.findData("mission_planning")
            )
        if self.engine.mission_manager.status in (
            MissionStatus.ACTIVE,
            MissionStatus.HOLDING,
            MissionStatus.PAUSED,
            MissionStatus.AWAITING_RECOVERY,
        ):
            self.console.log("WARN", "Cancel or finish the current mission before launching another Arena course.")
            return
        self._on_mission_start()

    def _on_wind_changed(self, turbulence: float) -> None:
        self.engine.physics.environment.config.turbulence_intensity = turbulence
        self.console.log("SENSOR", f"Environment turbulence set to {turbulence:.2f} m/s.")

    def _on_operating_mode_changed(self, mode: str) -> None:
        if mode not in {"manual", "monitoring", "mission_planning"}:
            self.console.log("ERROR", f"Unknown Ground Control mode: {mode}")
            return
        if mode != "manual":
            self._clear_free_flight_keys()
            if self.engine.control_mode in (
                ControlMode.FREE_FLIGHT,
                ControlMode.DIRECT_MOTOR,
            ):
                self._switch_control_mode(ControlMode.DEMO)
        self._operating_mode = mode
        self.manual_flight.set_operating_enabled(mode == "manual")
        self.flight_control.set_operating_enabled(mode == "manual")
        self.mission_dashboard.set_planning_enabled(mode == "mission_planning")
        self.controls.combo_pattern.setEnabled(mode != "monitoring")
        self.controls.spin_alt.setEnabled(mode != "monitoring")
        if mode == "monitoring" and self.engine.status is SimulationStatus.STOPPED:
            self._desired_control_mode = ControlMode.DEMO
        target_tab = {
            "manual": self.manual_flight,
            "monitoring": self.vision_dashboard,
            "mission_planning": self.mission_dashboard,
        }[mode]
        self.right_tabs.setCurrentWidget(target_tab)
        self.console.log("INFO", f"Ground Control mode set to {mode.replace('_', ' ').title()}.")

    def _poll_controller(self) -> None:
        backend = self._controller_backend
        if backend is None:
            return
        try:
            devices = backend.list_devices()
        except RuntimeError as error:
            self._controller_error = str(error)
            self.manual_flight.set_controller_snapshot(
                ControllerSnapshot(
                    False,
                    None,
                    (),
                    (),
                    datetime.now(timezone.utc),
                    error=self._controller_error,
                )
            )
            if self._controller_error != getattr(self, "_last_controller_error_logged", None):
                self.console.log("ERROR", self._controller_error)
                self._last_controller_error_logged = self._controller_error
            return
        if devices != self._controller_devices:
            self._controller_devices = devices
            self.manual_flight.set_controller_devices(devices)
        snapshot = backend.poll()
        self._controller_snapshot = snapshot
        self.manual_flight.set_controller_snapshot(snapshot)
        if snapshot.error and snapshot.error != self._controller_error:
            self._controller_error = snapshot.error
            self.console.log("WARN", snapshot.error)
        elif snapshot.connected:
            self._controller_error = None
            self._last_controller_error_logged = None
        if self.engine.control_mode is ControlMode.FREE_FLIGHT:
            self._update_free_flight_inputs()

    def _on_controller_device_selected(self, instance_id: object) -> None:
        backend = self._controller_backend
        if backend is None:
            self.console.log(
                "ERROR",
                self._controller_error or "Controller backend is unavailable.",
            )
            return
        selected_id = int(instance_id) if instance_id is not None else None
        backend.select_device(selected_id)
        self._controller_offsets = ()
        self.manual_flight.set_controller_devices(self._controller_devices)
        self._controller_snapshot = backend.poll()
        self.manual_flight.set_controller_snapshot(self._controller_snapshot)

    def _calibrate_controller(self) -> None:
        snapshot = self._controller_snapshot
        if not snapshot.connected:
            self.console.log(
                "WARN",
                "Cannot calibrate: select and connect a controller first.",
            )
            return
        self._controller_offsets = snapshot.axes
        self.console.log(
            "INFO",
            "Captured current controller axes as neutral offsets; recalibrate after reconnecting.",
        )

    def _on_camera_source_selected(self, source_id: str) -> None:
        if source_id == "simulation":
            self.local_camera.stop()
            self.vision_dashboard.clear_local_camera()
            self.console.log("INFO", "Camera display set to simulated feed [SIM].")
            return
        self.vision_dashboard.begin_local_camera_preview()
        self.local_camera.start(source_id)

    def _on_local_camera_status(self, status: str) -> None:
        self.vision_dashboard.set_camera_status(status)
        if status.startswith("ERROR:"):
            self.console.log("ERROR", status)

    def _initialize_hardware_providers(self) -> None:
        """Assignment 5: set up Esp32Link/Mpu6050Provider/CameraAdapter wiring.

        Hardware providers are intentionally left ``None`` until a serial port
        is configured: with nothing to connect to, Esp32Link is never
        constructed and the dashboard honestly shows "not configured" instead
        of fabricating a connection.  Mpu6050Provider wraps Esp32Link
        (satisfying MessageSource via poll()) only when a link exists.  The
        camera adapter wraps LocalWebcamCapture via a small shim that bridges
        Qt's signal-driven QImage frames into CameraFrameInput pull frames.
        """
        # ESP32 link: not constructed at startup without a configured port.
        # The dashboard reports "not configured" until one is provided.
        self._esp32_link = None
        self.console.log("MODULE", "ESP32 link not configured (no serial port).")

        # MPU-6050 provider: requires a MessageSource; Esp32Link satisfies it
        # via poll(), but only when a link exists. Leave None until then.
        self._mpu6050_provider = None
        self.console.log("MODULE", "MPU-6050 provider not configured (no ESP32 link).")

        # Camera adapter wrapping LocalWebcamCapture through a Qt→adapter shim.
        # LocalWebcamCapture is signal-driven (no frame buffer), so the shim
        # buffers the latest QImage frame_ready emission and poll_frame pulls
        # it into a real (non-simulated) CameraFrameInput.
        class LocalWebcamCaptureBackend(CameraBackend):
            """Shim exposing LocalWebcamCapture as a CameraBackend.

            Buffers the most recent frame_ready QImage emission and converts
            it to a numpy RGB HxWx3 uint8 CameraFrameInput on each poll_frame
            call.  Never blocks, never fabricates frames.
            """

            def __init__(self, capture: LocalWebcamCapture) -> None:
                self._capture = capture
                self._started = False
                self._buffered_frame: CameraFrameInput | None = None
                capture.frame_ready.connect(self._on_frame_ready)

            def _on_frame_ready(
                self,
                image: QImage,
                timestamp: str,
                width: int,
                height: int,
                fps: float,
            ) -> None:
                """Convert a Qt RGB888 QImage into a CameraFrameInput buffer."""
                try:
                    image = image.convertToFormat(QImage.Format.Format_RGB888)
                    ptr = image.constBits()
                    ptr.setsize(image.sizeInBytes())
                    import numpy as np

                    arr = np.frombuffer(ptr, dtype=np.uint8).reshape(
                        height, width, 3
                    )
                    self._buffered_frame = CameraFrameInput(
                        frame_id=f"local-webcam-{width}x{height}",
                        timestamp=datetime.fromisoformat(timestamp),
                        image_rgb=arr.copy(),
                        fov_deg=70.0,
                        is_simulated=False,
                        valid=True,
                    )
                except Exception as error:  # noqa: BLE001
                    self.console.log("ERROR", f"Camera frame bridge failed: {error}")
                    self._buffered_frame = None

            def start(self, device_id: str | None) -> None:
                self._capture.start(device_id)
                self._started = True

            def stop(self) -> None:
                self._capture.stop()
                self._started = False

            def poll_frame(self) -> CameraFrameInput | None:
                frame = self._buffered_frame
                self._buffered_frame = None
                return frame

        self._camera_adapter = CameraInputAdapter(
            backend=LocalWebcamCaptureBackend(self.local_camera),
            clock=self._clock,
            stale_after_s=2.0,
            disconnect_after_s=10.0,
        )
        # Do not auto-start the camera here: hardware capture is user-initiated
        # (via the vision dashboard camera source) so we never open a webcam
        # the operator did not ask for.
        self.console.log("MODULE", "Camera adapter initialized (user-started).")

        # Initial camera availability: not available until frames arrive.
        self._data_source_manager.set_camera_available(False)

        # Update telemetry with initial hardware state ("not configured").
        self._update_hardware_health_display()

    def _update_hardware_health_display(self) -> None:
        """Assignment 5: poll hardware providers and update TelemetryPanel."""
        now = self._clock()

        # ESP32 link
        esp32_state = "not configured"
        esp32_last_seen = None
        esp32_note = None
        mode = "simulation"
        if self._esp32_link is not None:
            diag = self._esp32_link.diagnostics()
            esp32_state = diag.connection_status.value
            esp32_last_seen = diag.last_message_at
            mode = "hardware" if self._esp32_link.connected else "simulation"
            esp32_note = (
                None
                if esp32_last_seen is not None
                else "No messages received yet."
            )
        else:
            esp32_note = "No serial port configured."

        # MPU-6050 (wraps Esp32Link; only present when a link exists)
        mpu_channels = None
        if self._mpu6050_provider is not None:
            mpu_channels = self._mpu6050_provider.health()

        # Camera
        cam_status = "--"
        cam_frames = 0
        cam_age_s = None
        if self._camera_adapter is not None:
            cam = self._camera_adapter.status()
            cam_status = cam.describe()
            cam_frames = cam.frame_count
            cam_age_s = cam.seconds_since_last_frame

        self.telemetry.update_hardware_health(
            mode=mode,
            esp32_state=esp32_state,
            esp32_last_seen=esp32_last_seen,
            now=now,
            mpu_channels=mpu_channels,
            cam_status=cam_status,
            cam_frames=cam_frames,
            cam_age_s=cam_age_s,
            esp32_note=esp32_note,
        )

        # Update DataSourceManager camera availability
        self._data_source_manager.set_camera_available(
            self._camera_adapter.is_available if self._camera_adapter else False
        )

        # Update console with major state changes
        esp32_connected = self._esp32_link is not None and self._esp32_link.connected
        if esp32_connected and not getattr(self, "_esp32_logged_connected", False):
            self.console.log("MODULE", "ESP32 link CONNECTED (hardware monitoring mode).")
            self._esp32_logged_connected = True
        elif not esp32_connected and getattr(self, "_esp32_logged_connected", False):
            self.console.log("WARN", "ESP32 link DISCONNECTED.")
            self._esp32_logged_connected = False

        if self._camera_adapter and cam_frames > 0 and not getattr(self, "_cam_logged_frames", False):
            self.console.log("SENSOR", f"Camera delivering frames: {cam_frames} total.")
            self._cam_logged_frames = True
        elif self._camera_adapter and cam_frames == 0 and getattr(self, "_cam_logged_frames", False):
            self.console.log("WARN", "Camera stopped delivering frames.")
            self._cam_logged_frames = False

    def _on_tick(self) -> None:
        if self.engine.status is not SimulationStatus.RUNNING:
            return
        now_wall = time.perf_counter()
        dt_wall = max(1e-4, now_wall - self._last_tick_wall)
        self._last_tick_wall = now_wall
        self._loop_hz = 1.0 / dt_wall

        frame = self.engine.step()
        self._render_frame(frame)
        self._update_hardware_health_display()  # Assignment 5: poll hardware every frame
        if self.engine.mission_last_error:
            if self.engine.mission_last_error != self._last_mission_error_logged:
                self.console.log(
                    "ERROR",
                    f"Mission update failed and was stopped: {self.engine.mission_last_error}",
                )
                self._last_mission_error_logged = self.engine.mission_last_error
        else:
            self._last_mission_error_logged = None
        if frame.hcd1_result and frame.hcd1_result.error:
            self.console.log("ERROR", f"HCD1 error: {frame.hcd1_result.error}")
            self._on_stop()
        elif frame.hcd1_result and frame.hcd1_result.issues and frame.step_count % 20 == 0:
            self.console.log("WARN", f"HCD1 validation issues: {', '.join(frame.hcd1_result.issues)}")

    def _render_frame(self, frame: SimulationFrame) -> None:
        if frame.control_mode is ControlMode.DEMO:
            mode_tag = "DEMO MODE"
        elif frame.control_mode is ControlMode.SIM_AUTONOMOUS:
            mode_tag = "SIMULATOR AUTONOMOUS"
        elif frame.control_mode is ControlMode.FREE_FLIGHT:
            mode_tag = "MANUAL FREE FLIGHT [SIM]"
        elif frame.control_mode is ControlMode.DIRECT_MOTOR:
            mode_tag = "DIRECT MOTOR CONTROL [SIM]"
        elif frame.control_mode is ControlMode.HCD1_ASSISTED:
            mode_tag = f"HCD1 ASSISTED ({self.engine.adapter.software_info})"
        else:
            mode_tag = f"HCD1 AUTONOMOUS ({self.engine.adapter.software_info})"
        status_text = f"{mode_tag} | {frame.status.value.upper()}"
        self.viewport.update_drone_state(
            frame.drone_state.position_enu_m,
            frame.drone_state.orientation_rpy_rad,
            frame.drone_state.motor_commands_normalized,
            status_text,
        )
        self.telemetry.update_frame(frame)
        self.flight_control.update_frame(frame, self._loop_hz)
        self.manual_flight.update_manual_state(
            frame.control_mode,
            self.engine.manual_throttle,
            self.engine.direct_motor_commands,
        )
        self.nav_dashboard.update_frame(frame)
        self.vision_dashboard.update_frame(frame)
        self.viewport.set_awareness_map(
            frame.awareness.spatial_map if frame.awareness is not None else None
        )
        if frame.mission is not None:
            self.mission_dashboard.update_frame(frame)
        self.controls.update_time(frame.drone_state.sim_time_s, frame.step_count)

    def closeEvent(self, event: object) -> None:
        self._timer.stop()
        self._controller_timer.stop()
        self.engine.stop()
        self.local_camera.stop()
        if self._controller_backend is not None:
            self._controller_backend.close()
        if self._application is not None:
            self._application.removeEventFilter(self)
        super().closeEvent(event)  # type: ignore[arg-type]
