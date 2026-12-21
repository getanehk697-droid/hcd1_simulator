"""Dedicated Flight Control Panel for HCD1 closed-loop simulation."""

from __future__ import annotations

import math

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from simulator.simulation_engine import ControlMode, SimulationFrame


class FlightControlPanel(QWidget):
    """Displays simulated motor outputs, desired vs actual state, and HCD1 control actions."""

    enable_hcd1_autonomous_clicked = Signal()
    enable_hcd1_assisted_clicked = Signal()
    enable_sim_autonomous_clicked = Signal()
    disable_hcd1_clicked = Signal()
    emergency_stop_clicked = Signal()
    reset_sim_clicked = Signal()
    hcd1_mode_changed = Signal(str, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(330)
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # 1. Control Mode & Actions (Clearly labeled Simulation Only)
        ctrl_box = QGroupBox("Flight Control [SIMULATION ONLY]")
        ctrl_layout = QVBoxLayout(ctrl_box)

        btn_row1 = QHBoxLayout()
        self.btn_enable_auto = QPushButton("Enable HCD1 Control")
        self.btn_enable_auto.setStyleSheet("background-color: #7c3aed; color: white; font-weight: bold;")
        self.btn_enable_sim_auto = QPushButton("Simulator Autonomous")
        self.btn_enable_sim_auto.setStyleSheet("background-color: #0369a1; color: white; font-weight: bold;")
        self.btn_enable_assisted = QPushButton("HCD1 Assisted")
        self.btn_disable = QPushButton("Disable HCD1 (Demo)")
        btn_row1.addWidget(self.btn_enable_auto)
        btn_row1.addWidget(self.btn_enable_sim_auto)
        btn_row1.addWidget(self.btn_enable_assisted)
        btn_row1.addWidget(self.btn_disable)

        btn_row2 = QHBoxLayout()
        self.btn_estop = QPushButton("EMERGENCY SIM STOP")
        self.btn_estop.setStyleSheet("background-color: #dc2626; color: white; font-weight: bold;")
        self.btn_reset = QPushButton("Reset Simulation")
        btn_row2.addWidget(self.btn_estop)
        btn_row2.addWidget(self.btn_reset)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("HCD1 Mode:"))
        self.combo_hcd1_mode = QComboBox()
        for label, val in [
            ("Stabilize", "stabilize"),
            ("Altitude Hold", "altitude_hold"),
            ("Position Hold", "position_hold"),
            ("Waypoint", "waypoint"),
            ("Trajectory", "trajectory"),
        ]:
            self.combo_hcd1_mode.addItem(label, val)
        self.combo_hcd1_mode.setCurrentIndex(1)
        mode_row.addWidget(self.combo_hcd1_mode)

        mode_row.addWidget(QLabel("Target Z (m):"))
        self.spin_target_z = QDoubleSpinBox()
        self.spin_target_z.setRange(0.5, 10.0)
        self.spin_target_z.setSingleStep(0.5)
        self.spin_target_z.setValue(2.0)
        mode_row.addWidget(self.spin_target_z)

        ctrl_layout.addLayout(btn_row1)
        ctrl_layout.addLayout(btn_row2)
        ctrl_layout.addLayout(mode_row)

        # 2. Simulated Motor Outputs
        motor_box = QGroupBox("Simulated Motor Outputs [0-100%]")
        motor_form = QFormLayout(motor_box)
        self._motor_bars: list[QProgressBar] = []
        for name in ("M0 Front-Right:", "M1 Rear-Left:", "M2 Front-Left:", "M3 Rear-Right:"):
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFormat("%p%")
            bar.setStyleSheet(
                "QProgressBar { border: 1px solid #334155; background: #0f172a; text-align: center; }"
                "QProgressBar::chunk { background-color: #38bdf8; }"
            )
            self._motor_bars.append(bar)
            motor_form.addRow(name, bar)

        # 3. Desired vs Actual Comparison & Loop Diagnostics
        diag_box = QGroupBox("Closed-Loop Diagnostics")
        diag_form = QFormLayout(diag_box)
        self._lbl_controller = self._val_label()
        self._lbl_mode = self._val_label()
        self._lbl_ori_cmp = self._val_label()
        self._lbl_alt_cmp = self._val_label()
        self._lbl_pos_cmp = self._val_label()
        self._lbl_nav_conf = self._val_label()
        self._lbl_freq = self._val_label()
        self._lbl_comm_err = self._val_label()

        diag_form.addRow("Active Controller:", self._lbl_controller)
        diag_form.addRow("Active Flight Mode:", self._lbl_mode)
        diag_form.addRow("Ori (Des vs Act):", self._lbl_ori_cmp)
        diag_form.addRow("Alt (Des vs Act):", self._lbl_alt_cmp)
        diag_form.addRow("Pos (Des vs Act):", self._lbl_pos_cmp)
        diag_form.addRow("Nav Confidence:", self._lbl_nav_conf)
        diag_form.addRow("Loop Frequency:", self._lbl_freq)
        diag_form.addRow("Comm Errors:", self._lbl_comm_err)

        root.addWidget(ctrl_box)
        root.addWidget(motor_box)
        root.addWidget(diag_box)
        root.addStretch()

        # Signals
        self.btn_enable_auto.clicked.connect(self.enable_hcd1_autonomous_clicked.emit)
        self.btn_enable_sim_auto.clicked.connect(self.enable_sim_autonomous_clicked.emit)
        self.btn_enable_assisted.clicked.connect(self.enable_hcd1_assisted_clicked.emit)
        self.btn_disable.clicked.connect(self.disable_hcd1_clicked.emit)
        self.btn_estop.clicked.connect(self.emergency_stop_clicked.emit)
        self.btn_reset.clicked.connect(self.reset_sim_clicked.emit)
        self.combo_hcd1_mode.currentIndexChanged.connect(self._emit_mode)
        self.spin_target_z.valueChanged.connect(self._emit_mode)

    def _emit_mode(self) -> None:
        self.hcd1_mode_changed.emit(
            str(self.combo_hcd1_mode.currentData()),
            float(self.spin_target_z.value()),
        )

    def set_operating_enabled(self, enabled: bool) -> None:
        """Gate new simulation control-mode changes by the selected GCS mode."""
        for widget in (
            self.btn_enable_auto,
            self.btn_enable_sim_auto,
            self.btn_enable_assisted,
            self.combo_hcd1_mode,
            self.spin_target_z,
        ):
            widget.setEnabled(enabled)

    @staticmethod
    def _val_label() -> QLabel:
        lbl = QLabel("--")
        lbl.setStyleSheet("font-family: Consolas; color: #e2e8f0;")
        lbl.setWordWrap(True)
        return lbl

    def update_frame(self, frame: SimulationFrame, loop_hz: float) -> None:
        for i, bar in enumerate(self._motor_bars):
            bar.setValue(int(round(frame.active_motor_commands[i] * 100.0)))

        if frame.control_mode is ControlMode.DEMO:
            self._lbl_controller.setText("Simulator Demo Autopilot [SIM]")
        elif frame.control_mode is ControlMode.SIM_AUTONOMOUS:
            self._lbl_controller.setText("Simulator Autonomous Decision Engine [SIM]")
        elif frame.control_mode is ControlMode.FREE_FLIGHT:
            self._lbl_controller.setText("Manual Keyboard Flight [SIM]")
        elif frame.control_mode is ControlMode.DIRECT_MOTOR:
            self._lbl_controller.setText("Direct Motor Inputs [SIM]")
        elif frame.control_mode is ControlMode.HCD1_ASSISTED:
            self._lbl_controller.setText("HCD1 Assisted (Sim drives motion)")
        else:
            self._lbl_controller.setText("HCD1 Autonomous FlightController [SIM]")

        self._lbl_freq.setText(f"{loop_hz:.1f} Hz")

        res = frame.hcd1_result
        if res is None:
            if frame.control_mode is ControlMode.SIM_AUTONOMOUS:
                self._lbl_mode.setText("Simulator Autonomous Mission")
            elif frame.control_mode is ControlMode.FREE_FLIGHT:
                self._lbl_mode.setText("Keyboard Free Flight")
            elif frame.control_mode is ControlMode.DIRECT_MOTOR:
                self._lbl_mode.setText("Direct Motor Setpoints")
            else:
                self._lbl_mode.setText("Demo Pattern")
            self._lbl_ori_cmp.setText("--")
            self._lbl_alt_cmp.setText(f"Act: {frame.drone_state.position_enu_m[2]:.2f} m")
            px, py, pz = frame.drone_state.position_enu_m
            self._lbl_pos_cmp.setText(f"Act: ({px:+.2f}, {py:+.2f}, {pz:+.2f})")
            self._lbl_nav_conf.setText(
                "N/A (Manual Simulation)"
                if frame.control_mode in (ControlMode.FREE_FLIGHT, ControlMode.DIRECT_MOTOR)
                else "N/A (Demo Mode)"
            )
            self._lbl_comm_err.setText("None")
            return

        self._lbl_mode.setText(f"{res.flight_mode} ({res.controller_status})")
        if res.desired_orientation_deg and res.actual_orientation_deg:
            d = res.desired_orientation_deg
            a = res.actual_orientation_deg
            self._lbl_ori_cmp.setText(
                f"Des({d[0]:+.1f},{d[1]:+.1f},{d[2]:+.1f})° | Act({a[0]:+.1f},{a[1]:+.1f},{a[2]:+.1f})°"
            )
        else:
            r, p, y = (math.degrees(v) for v in frame.drone_state.orientation_rpy_rad)
            self._lbl_ori_cmp.setText(f"Act({r:+.1f},{p:+.1f},{y:+.1f})°")

        act_alt = res.actual_altitude_m if res.actual_altitude_m is not None else frame.drone_state.position_enu_m[2]
        des_alt = res.desired_altitude_m if res.desired_altitude_m is not None else 0.0
        self._lbl_alt_cmp.setText(f"Des: {des_alt:.2f} m | Act: {act_alt:.2f} m")

        if res.desired_position_enu_m and res.actual_position_enu_m:
            dp = res.desired_position_enu_m
            ap = res.actual_position_enu_m
            self._lbl_pos_cmp.setText(
                f"Des({dp[0]:+.1f},{dp[1]:+.1f},{dp[2]:+.1f}) | Act({ap[0]:+.1f},{ap[1]:+.1f},{ap[2]:+.1f})"
            )
        else:
            px, py, pz = frame.drone_state.position_enu_m
            self._lbl_pos_cmp.setText(f"Act({px:+.2f},{py:+.2f},{pz:+.2f})")

        valid_ests = sum(1 for v in res.estimates.values() if v.get("valid"))
        self._lbl_nav_conf.setText(
            f"{'VALID' if res.has_valid_sensor_data else 'INVALID'} | {valid_ests}/4 estimates active"
        )
        self._lbl_comm_err.setText(res.error if res.error else "None")
