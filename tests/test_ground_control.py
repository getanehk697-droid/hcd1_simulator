from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from gcs.controller import (
    ControllerMapping,
    ControllerSnapshot,
    PygameControllerBackend,
    apply_deadzone,
    map_controller_inputs,
)
from gcs.mission_file import (
    MissionDocument,
    MissionFileError,
    load_mission_file,
    save_mission_file,
)


def test_controller_mapping_respects_deadzone_inversion_and_calibration() -> None:
    snapshot = ControllerSnapshot(
        connected=True,
        name="test controller",
        axes=(0.6, 0.5, -0.05, 0.8),
        buttons=(False, True),
        timestamp=datetime.now(timezone.utc),
    )
    mapping = ControllerMapping(
        roll_axis=0,
        pitch_axis=1,
        yaw_axis=2,
        throttle_axis=3,
        deadzone=0.1,
        invert_pitch=True,
    )

    values = map_controller_inputs(
        snapshot,
        mapping,
        neutral_offsets=(0.1, 0.0, 0.0, 0.2),
    )

    assert values == pytest.approx(
        (0.444444, -0.444444, 0.0, 0.555556),
        abs=1e-6,
    )
    assert map_controller_inputs(
        ControllerSnapshot(
            False,
            None,
            (),
            (),
            datetime.now(timezone.utc),
        ),
        mapping,
    ) == (0.0, 0.0, 0.0, 0.0)
    assert apply_deadzone(0.05, 0.1) == 0.0


def test_controller_mapping_rejects_nonfinite_axis_and_duplicate_axis() -> None:
    with pytest.raises(ValueError):
        apply_deadzone(math.nan, 0.1)
    with pytest.raises(ValueError):
        ControllerMapping(roll_axis=1, pitch_axis=1)


def test_controller_backend_disconnect_and_reconnect_with_fake_devices() -> None:
    class FakeJoystick:
        def __init__(self, device: dict[str, object]) -> None:
            self.device = device
            self.initialized = False

        def get_init(self) -> bool:
            return self.initialized

        def init(self) -> None:
            self.initialized = True

        def quit(self) -> None:
            self.initialized = False

        def get_instance_id(self) -> int:
            return int(self.device["id"])

        def get_name(self) -> str:
            return str(self.device["name"])

        def get_numaxes(self) -> int:
            return len(self.device["axes"])  # type: ignore[arg-type]

        def get_numbuttons(self) -> int:
            return len(self.device["buttons"])  # type: ignore[arg-type]

        def get_axis(self, index: int) -> float:
            return self.device["axes"][index]  # type: ignore[index, return-value]

        def get_button(self, index: int) -> bool:
            return self.device["buttons"][index]  # type: ignore[index, return-value]

    class FakeJoystickManager:
        def __init__(self) -> None:
            self.devices: list[dict[str, object]] = []

        def init(self) -> None:
            return None

        def quit(self) -> None:
            return None

        def get_count(self) -> int:
            return len(self.devices)

        def Joystick(self, index: int) -> FakeJoystick:
            return FakeJoystick(self.devices[index])

    joystick_manager = FakeJoystickManager()
    backend = PygameControllerBackend.__new__(PygameControllerBackend)
    backend._pygame = SimpleNamespace(
        joystick=joystick_manager,
        display=SimpleNamespace(get_init=lambda: False),
        event=SimpleNamespace(pump=lambda: None),
        error=RuntimeError,
    )
    backend._selected_instance_id = None
    backend._selected_index = None
    backend._selected_joystick = None
    joystick_manager.devices.append(
        {"id": 4, "name": "fake pad", "axes": [0.25, -0.5], "buttons": [True]}
    )

    devices = backend.list_devices()
    assert len(devices) == 1
    backend.select_device(devices[0].instance_id)
    assert backend.poll().axes == (0.25, -0.5)
    assert backend.poll().buttons == (True,)

    joystick_manager.devices.clear()
    assert backend.list_devices() == ()
    assert backend.poll().connected is False
    joystick_manager.devices.append(
        {"id": 9, "name": "reconnected pad", "axes": [0.0], "buttons": []}
    )
    reconnected = backend.list_devices()
    assert reconnected[0].instance_id == 9
    backend.select_device(reconnected[0].instance_id)
    assert backend.poll().connected is True
    backend.close()


def test_mission_file_round_trip_and_rejects_invalid_coordinates(tmp_path) -> None:
    path = tmp_path / "mission.json"
    mission = MissionDocument(
        name="test-route",
        scenario_name="open",
        difficulty=1.0,
        waypoints_enu_m=((1.25, -2.0, 3.5), (4.0, 0.0, 2.0)),
    )

    save_mission_file(path, mission)

    assert load_mission_file(path) == mission
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["waypoints_enu_m"][0][1] = float("nan")
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(MissionFileError, match="finite numbers"):
        load_mission_file(path)


def test_mission_dashboard_waypoint_editor_rejects_incomplete_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from ui.mission_dashboard import MissionDashboard

    app = QApplication.instance() or QApplication([])
    dashboard = MissionDashboard(("open",))
    dashboard.set_waypoints(((1.0, 2.0, 3.0),))

    assert dashboard.edited_waypoints() == ((1.0, 2.0, 3.0),)
    dashboard._waypoint_table.item(0, 1).setText("not-a-number")
    with pytest.raises(ValueError, match="non-numeric"):
        dashboard.edited_waypoints()
    dashboard.close()
    app.processEvents()


def test_ground_control_modes_gate_manual_controls_and_use_edited_waypoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from simulator.simulation_engine import ControlMode
    from ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window._on_free_flight_start()
        assert window.engine.control_mode is ControlMode.FREE_FLIGHT
        window.engine.set_free_flight_inputs(0.5, 0.0, 0.0, 0.0)

        monitoring_index = window.controls.combo_operating_mode.findData("monitoring")
        window.controls.combo_operating_mode.setCurrentIndex(monitoring_index)
        assert window.engine.control_mode is ControlMode.DEMO
        assert window.engine._free_flight_inputs == (0.0, 0.0, 0.0, 0.0)
        assert not window.manual_flight.btn_free_flight.isEnabled()
        assert window.right_tabs.currentWidget() is window.vision_dashboard
        assert window.local_camera._camera is None

        planning_index = window.controls.combo_operating_mode.findData("mission_planning")
        window.controls.combo_operating_mode.setCurrentIndex(planning_index)
        window.mission_dashboard.edit_mission_name.setText("edited-route")
        window.mission_dashboard.set_waypoints(((0.5, 0.0, 1.5),))
        window._on_mission_start()
        mission = window.engine.mission_manager.current_mission
        assert mission is not None
        assert mission.name == "edited-route"
        assert mission.waypoints_enu_m == ((0.5, 0.0, 1.5),)
        assert window.controls.lbl_hardware_status.text().startswith(
            "HARDWARE: DISCONNECTED"
        )
    finally:
        window.close()
        app.processEvents()


def test_local_camera_adapter_rejects_unavailable_device_without_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from gcs.camera import LocalWebcamCapture

    app = QApplication.instance() or QApplication([])
    camera = LocalWebcamCapture()
    statuses: list[str] = []
    camera.status_changed.connect(statuses.append)
    camera.start("not-an-enumerated-device")

    assert camera._camera is None
    assert statuses == ["ERROR: selected camera is unavailable"]
    camera.deleteLater()
    app.processEvents()

