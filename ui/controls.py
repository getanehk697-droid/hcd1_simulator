"""Simulation control bar: project loading, start/pause/stop/reset, speed, and demo mode."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class SimulationControlsPanel(QWidget):
    """Top control bar for simulation lifecycle and project integration."""

    load_project_clicked = Signal()
    start_clicked = Signal()
    pause_resume_clicked = Signal()
    stop_clicked = Signal()
    reset_clicked = Signal()
    speed_changed = Signal(float)
    demo_mode_changed = Signal(str, float)
    custom_arena_selected = Signal()
    wind_changed = Signal(float)
    operating_mode_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(6)

        row1 = QHBoxLayout()
        self.btn_load = QPushButton("Load HCD1 Project...")
        self.btn_load.setStyleSheet("background-color: #1d4ed8; color: white; font-weight: bold; padding: 5px 10px;")
        self.lbl_project = QLabel("No project loaded (Demo Mode)")
        self.lbl_project.setStyleSheet("color: #94a3b8; font-weight: bold;")

        self.btn_start = QPushButton("Start")
        self.btn_start.setStyleSheet("background-color: #15803d; color: white; font-weight: bold; padding: 5px 12px;")
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setEnabled(False)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_reset = QPushButton("Reset")

        row1.addWidget(self.btn_load)
        row1.addWidget(self.lbl_project, stretch=1)
        row1.addWidget(self.btn_start)
        row1.addWidget(self.btn_pause)
        row1.addWidget(self.btn_stop)
        row1.addWidget(self.btn_reset)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Speed:"))
        self.combo_speed = QComboBox()
        for label, val in [("0.25x", 0.25), ("0.5x", 0.5), ("1.0x", 1.0), ("2.0x", 2.0), ("4.0x", 4.0)]:
            self.combo_speed.addItem(label, val)
        self.combo_speed.setCurrentIndex(2)

        row2.addWidget(self.combo_speed)
        row2.addSpacing(12)
        row2.addWidget(QLabel("Flight Pattern:"))
        self.combo_pattern = QComboBox()
        for label, mode in [
            ("Orbit", "orbit"),
            ("Hover", "hover"),
            ("Figure-8", "figure8"),
            ("Idle (Landed)", "idle"),
            ("Custom (Arena)", "custom"),
        ]:
            self.combo_pattern.addItem(label, mode)
        row2.addWidget(self.combo_pattern)

        row2.addWidget(QLabel("Target Alt (m):"))
        self.spin_alt = QDoubleSpinBox()
        self.spin_alt.setRange(0.5, 15.0)
        self.spin_alt.setSingleStep(0.5)
        self.spin_alt.setValue(2.0)
        row2.addWidget(self.spin_alt)

        row2.addSpacing(12)
        row2.addWidget(QLabel("Turbulence (m/s):"))
        self.spin_wind = QDoubleSpinBox()
        self.spin_wind.setRange(0.0, 5.0)
        self.spin_wind.setSingleStep(0.25)
        self.spin_wind.setValue(0.0)
        row2.addWidget(self.spin_wind)

        row2.addStretch()
        self.lbl_sim_time = QLabel("Sim Time: 0.00 s | Step: 0")
        self.lbl_sim_time.setStyleSheet("font-family: Consolas; color: #38bdf8; font-weight: bold;")
        row2.addWidget(self.lbl_sim_time)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Ground Control Mode:"))
        self.combo_operating_mode = QComboBox()
        self.combo_operating_mode.addItem("Manual", "manual")
        self.combo_operating_mode.addItem("Monitoring", "monitoring")
        self.combo_operating_mode.addItem("Mission Planning", "mission_planning")
        self.combo_operating_mode.setCurrentIndex(0)
        row3.addWidget(self.combo_operating_mode)
        self.lbl_hardware_status = QLabel(
            "HARDWARE: DISCONNECTED | SIMULATION ONLY"
        )
        self.lbl_hardware_status.setStyleSheet(
            "color: #fbbf24; font-family: Consolas; font-weight: bold;"
        )
        row3.addWidget(self.lbl_hardware_status, stretch=1)

        root.addLayout(row1)
        root.addLayout(row2)
        root.addLayout(row3)

        # Wire signals
        self.btn_load.clicked.connect(self.load_project_clicked.emit)
        self.btn_start.clicked.connect(self.start_clicked.emit)
        self.btn_pause.clicked.connect(self.pause_resume_clicked.emit)
        self.btn_stop.clicked.connect(self.stop_clicked.emit)
        self.btn_reset.clicked.connect(self.reset_clicked.emit)
        self.combo_speed.currentIndexChanged.connect(
            lambda: self.speed_changed.emit(float(self.combo_speed.currentData()))
        )
        self.combo_pattern.currentIndexChanged.connect(self._on_pattern_changed)
        self.spin_alt.valueChanged.connect(self._emit_demo_mode)
        self.spin_wind.valueChanged.connect(lambda v: self.wind_changed.emit(float(v)))
        self.combo_operating_mode.currentIndexChanged.connect(
            lambda: self.operating_mode_changed.emit(
                str(self.combo_operating_mode.currentData())
            )
        )

    def _emit_demo_mode(self) -> None:
        mode = str(self.combo_pattern.currentData())
        if mode != "custom":
            self.demo_mode_changed.emit(mode, float(self.spin_alt.value()))

    def _on_pattern_changed(self) -> None:
        if self.combo_pattern.currentData() == "custom":
            self.custom_arena_selected.emit()
        else:
            self._emit_demo_mode()

    def set_project_label(self, text: str, ready: bool) -> None:
        self.lbl_project.setText(text)
        color = "#34d399" if ready else "#fbbf24"
        self.lbl_project.setStyleSheet(f"color: {color}; font-weight: bold;")

    def set_running_state(self, running: bool, paused: bool) -> None:
        self.btn_start.setEnabled(not running and not paused)
        self.btn_pause.setEnabled(running or paused)
        self.btn_pause.setText("Resume" if paused else "Pause")
        self.btn_stop.setEnabled(running or paused)
        self.btn_load.setEnabled(not running and not paused)

    def update_time(self, sim_time_s: float, step_count: int) -> None:
        self.lbl_sim_time.setText(f"Sim Time: {sim_time_s:6.2f} s | Step: {step_count}")
