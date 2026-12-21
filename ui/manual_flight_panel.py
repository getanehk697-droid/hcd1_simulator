"""Simulation-only keyboard flight and direct motor output controls."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from gcs.controller import ControllerDevice, ControllerMapping, ControllerSnapshot
from simulator.simulation_engine import ControlMode


class ManualFlightPanel(QWidget):
    """Controls manual simulated flight and normalized motor setpoints."""

    free_flight_clicked = Signal()
    direct_motor_clicked = Signal()
    throttle_changed = Signal(float)
    motor_commands_changed = Signal(float, float, float, float)
    controller_device_selected = Signal(object)
    controller_connect_requested = Signal(object)
    controller_calibration_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(10)
        root.addWidget(scroll)
        scroll.setWidget(content)

        notice = QLabel(
            "SIMULATION ONLY — these controls operate the desktop physics model, "
            "not a connected aircraft or physical motors."
        )
        notice.setWordWrap(True)
        notice.setStyleSheet("color: #fbbf24; font-weight: bold;")
        layout.addWidget(notice)

        mode_box = QGroupBox("Manual Control Modes")
        mode_layout = QVBoxLayout(mode_box)
        button_row = QHBoxLayout()
        self.btn_free_flight = QPushButton("Start Free Flight")
        self.btn_direct_motor = QPushButton("Direct Motor Output")
        button_row.addWidget(self.btn_free_flight)
        button_row.addWidget(self.btn_direct_motor)
        mode_layout.addLayout(button_row)

        self.lbl_mode = QLabel("Inactive — start the simulation or choose a manual mode.")
        self.lbl_mode.setWordWrap(True)
        mode_layout.addWidget(self.lbl_mode)
        mode_layout.addWidget(
            QLabel(
                "Free Flight: click the 3D viewport, then hold W/S (pitch), A/D (roll), "
                "Q/E (yaw), and Space/Shift (throttle up/down)."
            )
        )
        layout.addWidget(mode_box)

        throttle_box = QGroupBox("Free Flight Collective Throttle")
        throttle_layout = QHBoxLayout(throttle_box)
        self.throttle_slider = QSlider(Qt.Orientation.Horizontal)
        self.throttle_slider.setRange(0, 100)
        self.throttle_slider.setValue(0)
        self.throttle_value = QLabel("0%")
        self.throttle_value.setMinimumWidth(42)
        throttle_layout.addWidget(self.throttle_slider, stretch=1)
        throttle_layout.addWidget(self.throttle_value)
        self._throttle_box = throttle_box
        layout.addWidget(throttle_box)

        motor_box = QGroupBox("Direct Motor Setpoints [0–100%]")
        self._motor_box = motor_box
        motor_form = QFormLayout(motor_box)
        self.motor_sliders: list[QSlider] = []
        self.motor_values: list[QLabel] = []
        for name in (
            "M0 Front-Right",
            "M1 Rear-Left",
            "M2 Front-Left",
            "M3 Rear-Right",
        ):
            row = QHBoxLayout()
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            value = QLabel("0%")
            value.setMinimumWidth(42)
            row.addWidget(slider, stretch=1)
            row.addWidget(value)
            self.motor_sliders.append(slider)
            self.motor_values.append(value)
            motor_form.addRow(name, row)
        layout.addWidget(motor_box)

        input_box = QGroupBox("Input Configuration [SIMULATION ONLY]")
        self._input_box = input_box
        input_layout = QVBoxLayout(input_box)
        self._keyboard_combos: dict[str, QComboBox] = {}
        keyboard_form = QFormLayout()
        key_options = (
            ("W", Qt.Key.Key_W),
            ("A", Qt.Key.Key_A),
            ("S", Qt.Key.Key_S),
            ("D", Qt.Key.Key_D),
            ("Q", Qt.Key.Key_Q),
            ("E", Qt.Key.Key_E),
            ("Space", Qt.Key.Key_Space),
            ("Shift", Qt.Key.Key_Shift),
            ("Up", Qt.Key.Key_Up),
            ("Down", Qt.Key.Key_Down),
            ("Left", Qt.Key.Key_Left),
            ("Right", Qt.Key.Key_Right),
        )
        key_defaults = (
            ("Pitch forward", Qt.Key.Key_W),
            ("Pitch backward", Qt.Key.Key_S),
            ("Roll left", Qt.Key.Key_A),
            ("Roll right", Qt.Key.Key_D),
            ("Yaw left", Qt.Key.Key_Q),
            ("Yaw right", Qt.Key.Key_E),
            ("Throttle up", Qt.Key.Key_Space),
            ("Throttle down", Qt.Key.Key_Shift),
        )
        for action, default_key in key_defaults:
            combo = QComboBox()
            for label, key in key_options:
                combo.addItem(label, int(key))
            combo.setCurrentIndex(
                next(
                    index
                    for index in range(combo.count())
                    if combo.itemData(index) == int(default_key)
                )
            )
            self._keyboard_combos[action] = combo
            keyboard_form.addRow(f"{action}:", combo)
        self._keyboard_last_valid = {
            action: int(combo.currentData())
            for action, combo in self._keyboard_combos.items()
        }
        for action, combo in self._keyboard_combos.items():
            combo.currentIndexChanged.connect(
                lambda _index, binding=action: self._on_keyboard_binding_changed(binding)
            )
        input_layout.addWidget(QLabel("Keyboard bindings"))
        input_layout.addLayout(keyboard_form)

        controller_form = QFormLayout()
        self.controller_device_combo = QComboBox()
        self.controller_device_combo.addItem("No controller selected", None)
        self.controller_status = QLabel("DISCONNECTED")
        self.controller_status.setWordWrap(True)
        self.controller_status.setStyleSheet("color: #fbbf24; font-family: Consolas;")
        controller_form.addRow("Controller:", self.controller_device_combo)
        controller_form.addRow("Status:", self.controller_status)
        self.btn_connect_controller = QPushButton("Connect / Reconnect")
        input_layout.addWidget(self.btn_connect_controller)
        self._axis_combos: dict[str, QComboBox] = {}
        for name in ("Roll", "Pitch", "Yaw", "Throttle"):
            combo = QComboBox()
            combo.addItem("Unmapped", -1)
            self._axis_combos[name] = combo
            controller_form.addRow(f"{name} axis:", combo)
            combo.currentIndexChanged.connect(
                lambda _index, binding=name: self._on_controller_axis_changed(binding)
            )
        self._axis_last_valid = {name: -1 for name in self._axis_combos}
        self.deadzone_spin = QDoubleSpinBox()
        self.deadzone_spin.setRange(0.0, 0.95)
        self.deadzone_spin.setSingleStep(0.01)
        self.deadzone_spin.setValue(0.12)
        controller_form.addRow("Deadzone:", self.deadzone_spin)
        self._invert_checks: dict[str, QCheckBox] = {}
        for name, checked in (
            ("Invert roll", False),
            ("Invert pitch", True),
            ("Invert yaw", False),
            ("Invert throttle", False),
        ):
            checkbox = QCheckBox()
            checkbox.setChecked(checked)
            self._invert_checks[name] = checkbox
            controller_form.addRow(f"{name}:", checkbox)
        input_layout.addWidget(QLabel("Game controller — no device is assumed"))
        input_layout.addLayout(controller_form)
        self.btn_calibrate_controller = QPushButton("Set Current Axes as Neutral")
        input_layout.addWidget(self.btn_calibrate_controller)
        layout.addWidget(input_box)
        layout.addStretch()

        self.btn_free_flight.clicked.connect(self.free_flight_clicked.emit)
        self.btn_direct_motor.clicked.connect(self.direct_motor_clicked.emit)
        self.controller_device_combo.currentIndexChanged.connect(
            lambda: self.controller_device_selected.emit(
                self.controller_device_combo.currentData()
            )
        )
        self.btn_connect_controller.clicked.connect(
            lambda: self.controller_connect_requested.emit(
                self.controller_device_combo.currentData()
            )
        )
        self.btn_calibrate_controller.clicked.connect(
            self.controller_calibration_requested.emit
        )
        self.throttle_slider.valueChanged.connect(self._emit_throttle)
        for slider, value in zip(self.motor_sliders, self.motor_values):
            slider.valueChanged.connect(
                lambda position, label=value: label.setText(f"{position}%")
            )
            slider.valueChanged.connect(self._emit_motor_commands)

    def _emit_throttle(self, value: int) -> None:
        self.throttle_value.setText(f"{value}%")
        self.throttle_changed.emit(value / 100.0)

    def _on_keyboard_binding_changed(self, action: str) -> None:
        combo = self._keyboard_combos[action]
        selected = int(combo.currentData())
        if any(
            name != action and int(other.currentData()) == selected
            for name, other in self._keyboard_combos.items()
        ):
            blocker = QSignalBlocker(combo)
            combo.setCurrentIndex(combo.findData(self._keyboard_last_valid[action]))
            del blocker
            combo.setToolTip("Each action must use a unique key.")
            return
        self._keyboard_last_valid[action] = selected
        combo.setToolTip("")

    def _on_controller_axis_changed(self, action: str) -> None:
        combo = self._axis_combos[action]
        selected = int(combo.currentData())
        if selected >= 0 and any(
            name != action and int(other.currentData()) == selected
            for name, other in self._axis_combos.items()
        ):
            blocker = QSignalBlocker(combo)
            combo.setCurrentIndex(combo.findData(self._axis_last_valid[action]))
            del blocker
            combo.setToolTip("Each controller axis may be assigned only once.")
            return
        self._axis_last_valid[action] = selected
        combo.setToolTip("")

    def _emit_motor_commands(self, _value: int) -> None:
        self.motor_commands_changed.emit(
            *(slider.value() / 100.0 for slider in self.motor_sliders)
        )

    def motor_command_values(self) -> tuple[float, float, float, float]:
        """Return the four normalized motor setpoints shown by the sliders."""
        return (
            self.motor_sliders[0].value() / 100.0,
            self.motor_sliders[1].value() / 100.0,
            self.motor_sliders[2].value() / 100.0,
            self.motor_sliders[3].value() / 100.0,
        )

    def keyboard_mapping(self) -> dict[str, int]:
        """Return the configured key for each momentary manual-flight action."""
        mapping = {
            action: int(combo.currentData())
            for action, combo in self._keyboard_combos.items()
        }
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("Each keyboard action must use a different key.")
        return mapping

    def controller_mapping(self) -> ControllerMapping:
        """Build the current controller binding and reject duplicate axis assignments."""
        selected_axes = {
            name: int(combo.currentData())
            for name, combo in self._axis_combos.items()
        }
        return ControllerMapping(
            roll_axis=None if selected_axes["Roll"] < 0 else selected_axes["Roll"],
            pitch_axis=None if selected_axes["Pitch"] < 0 else selected_axes["Pitch"],
            yaw_axis=None if selected_axes["Yaw"] < 0 else selected_axes["Yaw"],
            throttle_axis=(
                None if selected_axes["Throttle"] < 0 else selected_axes["Throttle"]
            ),
            deadzone=float(self.deadzone_spin.value()),
            invert_roll=self._invert_checks["Invert roll"].isChecked(),
            invert_pitch=self._invert_checks["Invert pitch"].isChecked(),
            invert_yaw=self._invert_checks["Invert yaw"].isChecked(),
            invert_throttle=self._invert_checks["Invert throttle"].isChecked(),
        )

    def set_controller_devices(self, devices: tuple[ControllerDevice, ...]) -> None:
        """Refresh discovered controllers without changing the current selection."""
        selected_id = self.controller_device_combo.currentData()
        blocker = QSignalBlocker(self.controller_device_combo)
        self.controller_device_combo.clear()
        self.controller_device_combo.addItem("No controller selected", None)
        for device in devices:
            self.controller_device_combo.addItem(
                f"{device.name} ({device.axis_count} axes)",
                device.instance_id,
            )
        index = self.controller_device_combo.findData(selected_id)
        self.controller_device_combo.setCurrentIndex(max(0, index))
        del blocker
        selected = next(
            (device for device in devices if device.instance_id == selected_id),
            None,
        )
        axis_count = selected.axis_count if selected is not None else 0
        for name, combo in self._axis_combos.items():
            previous_axis = int(combo.currentData())
            axis_blocker = QSignalBlocker(combo)
            combo.clear()
            combo.addItem("Unmapped", -1)
            for axis in range(axis_count):
                combo.addItem(f"Axis {axis}", axis)
            index = combo.findData(previous_axis)
            combo.setCurrentIndex(max(0, index))
            del axis_blocker
            self._axis_last_valid[name] = int(combo.currentData())

    def set_controller_snapshot(self, snapshot: ControllerSnapshot) -> None:
        """Show live connection state and actual reported inputs, not assumed values."""
        if not snapshot.connected:
            self.controller_status.setText(snapshot.error or "DISCONNECTED")
            return
        axes = ", ".join(f"{value:+.2f}" for value in snapshot.axes) or "none"
        pressed = [str(index) for index, value in enumerate(snapshot.buttons) if value]
        buttons = ", ".join(pressed) if pressed else "none"
        self.controller_status.setText(
            f"CONNECTED: {snapshot.name}; axes [{axes}]; buttons [{buttons}]"
        )

    def set_operating_enabled(self, enabled: bool) -> None:
        """Enable manual controls only while the GCS is explicitly in Manual mode."""
        for widget in (
            self.btn_free_flight,
            self.btn_direct_motor,
            self._throttle_box,
            self._motor_box,
            self._input_box,
        ):
            widget.setEnabled(enabled)

    def reset_manual_commands(self) -> None:
        """Return the throttle and direct setpoint sliders to zero."""
        blockers = [
            QSignalBlocker(self.throttle_slider),
            *(QSignalBlocker(slider) for slider in self.motor_sliders),
        ]
        self.throttle_slider.setValue(0)
        self.throttle_value.setText("0%")
        for slider, label in zip(self.motor_sliders, self.motor_values):
            slider.setValue(0)
            label.setText("0%")
        del blockers

    def update_manual_state(
        self,
        mode: ControlMode,
        throttle: float,
        motor_commands: tuple[float, float, float, float],
    ) -> None:
        """Refresh controls without emitting new commands back to the engine."""
        active = mode in (ControlMode.FREE_FLIGHT, ControlMode.DIRECT_MOTOR)
        self.lbl_mode.setText(f"Active: {mode.value.replace('_', ' ').title()}" if active else "Inactive")

        if mode is ControlMode.FREE_FLIGHT:
            blocker = QSignalBlocker(self.throttle_slider)
            value = round(throttle * 100.0)
            self.throttle_slider.setValue(value)
            self.throttle_value.setText(f"{value}%")
            del blocker

        if mode is ControlMode.DIRECT_MOTOR:
            blockers = [QSignalBlocker(slider) for slider in self.motor_sliders]
            for slider, label, command in zip(
                self.motor_sliders,
                self.motor_values,
                motor_commands,
            ):
                value = round(command * 100.0)
                slider.setValue(value)
                label.setText(f"{value}%")
            del blockers
