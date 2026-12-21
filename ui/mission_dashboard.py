"""Mission Dashboard for intelligent simulated mission planning."""

from __future__ import annotations

import math

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from simulator.simulation_engine import SimulationFrame
from mission.state import MissionStatus


class MissionDashboard(QWidget):
    """Displays mission status, planning events, and Arena scenario controls."""

    scenario_selected = Signal(str)
    mission_start_clicked = Signal()
    mission_pause_clicked = Signal()
    mission_resume_clicked = Signal()
    mission_cancel_clicked = Signal()
    arena_reset_clicked = Signal()
    scenario_validation_clicked = Signal()
    save_mission_clicked = Signal()
    load_mission_clicked = Signal()

    def __init__(self, scenario_names: tuple[str, ...], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(360)
        self._planning_enabled = False
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(2, 2, 2, 2)
        content_layout.setSpacing(8)
        root.addWidget(scroll)
        scroll.setWidget(content)

        arena_box = QGroupBox("Awareness Arena [SIM]")
        arena_layout = QVBoxLayout(arena_box)
        scenario_row = QHBoxLayout()
        scenario_row.addWidget(QLabel("Scenario:"))
        self.combo_scenario = QComboBox()
        for name in scenario_names:
            self.combo_scenario.addItem(name.replace("_", " ").title(), name)
        scenario_row.addWidget(self.combo_scenario, stretch=1)

        scenario_row.addWidget(QLabel("Difficulty:"))
        self.spin_difficulty = QDoubleSpinBox()
        self.spin_difficulty.setRange(0.0, 2.0)
        self.spin_difficulty.setSingleStep(0.1)
        self.spin_difficulty.setValue(1.0)
        scenario_row.addWidget(self.spin_difficulty)
        arena_layout.addLayout(scenario_row)

        button_row = QHBoxLayout()
        self.btn_start = QPushButton("Start Mission")
        self.btn_pause = QPushButton("Pause")
        self.btn_resume = QPushButton("Resume")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_reset_arena = QPushButton("Reset Arena")
        for button in (self.btn_start, self.btn_pause, self.btn_resume, self.btn_cancel, self.btn_reset_arena):
            button_row.addWidget(button)
        arena_layout.addLayout(button_row)

        self._lbl_description = self._value_label()
        self._lbl_description.setWordWrap(True)
        arena_layout.addWidget(self._lbl_description)

        mission_name_row = QHBoxLayout()
        mission_name_row.addWidget(QLabel("Mission name:"))
        self.edit_mission_name = QLineEdit("open-d1.0")
        mission_name_row.addWidget(self.edit_mission_name, stretch=1)
        arena_layout.addLayout(mission_name_row)
        self._waypoint_table = QTableWidget(0, 3)
        self._waypoint_table.setHorizontalHeaderLabels(["East (m)", "North (m)", "Up (m)"])
        self._waypoint_table.horizontalHeader().setStretchLastSection(True)
        self._waypoint_table.setMaximumHeight(150)
        arena_layout.addWidget(QLabel("Editable ENU waypoint coordinates"))
        arena_layout.addWidget(self._waypoint_table)
        self._lbl_waypoint_status = self._value_label()
        self._lbl_waypoint_status.setText("Coordinates use local East, North, Up metres.")
        arena_layout.addWidget(self._lbl_waypoint_status)
        waypoint_buttons = QHBoxLayout()
        self.btn_add_waypoint = QPushButton("Add Waypoint")
        self.btn_remove_waypoint = QPushButton("Remove Selected")
        self.btn_save_mission = QPushButton("Save Mission...")
        self.btn_load_mission = QPushButton("Load Mission...")
        for button in (
            self.btn_add_waypoint,
            self.btn_remove_waypoint,
            self.btn_save_mission,
            self.btn_load_mission,
        ):
            waypoint_buttons.addWidget(button)
        arena_layout.addLayout(waypoint_buttons)

        validation_row = QHBoxLayout()
        self.btn_validate_scenario = QPushButton("Validate Selected Scenario")
        self._lbl_validation = self._value_label()
        validation_row.addWidget(self.btn_validate_scenario)
        validation_row.addWidget(self._lbl_validation, stretch=1)
        arena_layout.addLayout(validation_row)

        status_box = QGroupBox("Mission Status")
        status_form = QFormLayout(status_box)
        self._lbl_mission_status = self._value_label()
        self._lbl_current_wp = self._value_label()
        self._lbl_next_wp = self._value_label()
        self._lbl_route_points = self._value_label()
        self._lbl_nav_conf = self._value_label()
        self._lbl_replans = self._value_label()
        self._lbl_obstacles = self._value_label()
        self._lbl_result = self._value_label()
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        status_form.addRow("Status:", self._lbl_mission_status)
        status_form.addRow("Current Waypoint:", self._lbl_current_wp)
        status_form.addRow("Next Waypoint:", self._lbl_next_wp)
        status_form.addRow("Route Points:", self._lbl_route_points)
        status_form.addRow("Nav Confidence:", self._lbl_nav_conf)
        status_form.addRow("Replan Events:", self._lbl_replans)
        status_form.addRow("Confirmed Obstacles:", self._lbl_obstacles)
        status_form.addRow("Mission Progress:", self._progress)
        status_form.addRow("Completion / Failure:", self._lbl_result)

        decision_box = QGroupBox("Mission Decision History")
        decision_layout = QVBoxLayout(decision_box)
        self._decision_table = QTableWidget(0, 3)
        self._decision_table.setHorizontalHeaderLabels(["Step", "Action", "Reason"])
        self._decision_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self._decision_table.verticalHeader().setVisible(False)
        self._decision_table.setStyleSheet("background-color: #0b0f14; color: #e2e8f0; gridline-color: #1e293b;")
        decision_layout.addWidget(self._decision_table)

        content_layout.addWidget(arena_box)
        content_layout.addWidget(status_box)
        content_layout.addWidget(decision_box, stretch=1)

        self.combo_scenario.currentIndexChanged.connect(
            lambda: self.scenario_selected.emit(str(self.combo_scenario.currentData()))
        )
        self.btn_start.clicked.connect(self.mission_start_clicked.emit)
        self.btn_pause.clicked.connect(self.mission_pause_clicked.emit)
        self.btn_resume.clicked.connect(self.mission_resume_clicked.emit)
        self.btn_cancel.clicked.connect(self.mission_cancel_clicked.emit)
        self.btn_reset_arena.clicked.connect(self.arena_reset_clicked.emit)
        self.btn_validate_scenario.clicked.connect(self.scenario_validation_clicked.emit)
        self.btn_add_waypoint.clicked.connect(self._add_waypoint)
        self.btn_remove_waypoint.clicked.connect(self._remove_selected_waypoint)
        self.btn_save_mission.clicked.connect(self.save_mission_clicked.emit)
        self.btn_load_mission.clicked.connect(self.load_mission_clicked.emit)
        self.btn_pause.setEnabled(False)
        self.btn_resume.setEnabled(False)
        self.btn_cancel.setEnabled(False)
        self.set_planning_enabled(False)

    @staticmethod
    def _value_label() -> QLabel:
        label = QLabel("--")
        label.setStyleSheet("font-family: Consolas; color: #e2e8f0;")
        label.setWordWrap(True)
        return label

    @staticmethod
    def _coordinate_text(value: tuple[float, float, float] | None) -> str:
        return f"({value[0]:+.1f}, {value[1]:+.1f}, {value[2]:+.1f})" if value else "Final / None"

    def set_enabled_state(self, mission_active: bool, paused: bool) -> None:
        self.btn_start.setEnabled(self._planning_enabled and not mission_active)
        self.btn_pause.setEnabled(mission_active and not paused)
        self.btn_resume.setEnabled(mission_active and paused)
        self.btn_cancel.setEnabled(mission_active)

    def set_planning_enabled(self, enabled: bool) -> None:
        """Enable mission editing and starting only in Mission Planning mode."""
        self._planning_enabled = enabled
        for widget in (
            self.combo_scenario,
            self.spin_difficulty,
            self.edit_mission_name,
            self._waypoint_table,
            self.btn_add_waypoint,
            self.btn_remove_waypoint,
            self.btn_save_mission,
            self.btn_load_mission,
            self.btn_validate_scenario,
        ):
            widget.setEnabled(enabled)
        self.btn_start.setEnabled(enabled and not self.btn_pause.isEnabled() and not self.btn_cancel.isEnabled())

    def set_waypoints(self, waypoints: tuple[tuple[float, float, float], ...]) -> None:
        """Replace the editable waypoint table with finite ENU coordinates."""
        self._waypoint_table.setRowCount(len(waypoints))
        self._lbl_waypoint_status.setText(
            "Coordinates use local East, North, Up metres."
        )
        for row, waypoint in enumerate(waypoints):
            for column, coordinate in enumerate(waypoint):
                self._waypoint_table.setItem(
                    row,
                    column,
                    QTableWidgetItem(f"{coordinate:.3f}"),
                )

    def edited_waypoints(self) -> tuple[tuple[float, float, float], ...]:
        """Parse user-edited coordinates and reject incomplete or non-finite rows."""
        rows = self._waypoint_table.rowCount()
        if not 1 <= rows <= 32:
            raise ValueError("A mission must contain between 1 and 32 waypoints.")
        waypoints: list[tuple[float, float, float]] = []
        for row in range(rows):
            point: list[float] = []
            for column in range(3):
                item = self._waypoint_table.item(row, column)
                try:
                    value = float(item.text()) if item is not None else math.nan
                except ValueError as error:
                    raise ValueError(
                        f"Waypoint {row + 1} contains a non-numeric coordinate."
                    ) from error
                if not math.isfinite(value):
                    raise ValueError(
                        f"Waypoint {row + 1} contains an incomplete or non-finite coordinate."
                    )
                point.append(value)
            waypoints.append((point[0], point[1], point[2]))
        return tuple(waypoints)

    def _add_waypoint(self) -> None:
        row = self._waypoint_table.rowCount()
        if row >= 32:
            self._lbl_waypoint_status.setText(
                "Waypoint limit reached (32). Remove a row before adding another."
            )
            return
        self._waypoint_table.insertRow(row)
        for column, value in enumerate((0.0, 0.0, 1.0)):
            self._waypoint_table.setItem(row, column, QTableWidgetItem(f"{value:.3f}"))
        self._lbl_waypoint_status.setText(
            "New waypoint initialized to (0, 0, 1) m; edit as required."
        )

    def _remove_selected_waypoint(self) -> None:
        row = self._waypoint_table.currentRow()
        if row >= 0:
            self._waypoint_table.removeRow(row)
            self._lbl_waypoint_status.setText(f"Removed waypoint {row + 1}.")
        else:
            self._lbl_waypoint_status.setText(
                "Select a waypoint row before removing it."
            )

    def update_scenario_description(self, description: str) -> None:
        self._lbl_description.setText(description)
        self._lbl_validation.setText("Not run")

    def set_validation_result(self, text: str) -> None:
        self._lbl_validation.setText(text)

    def update_frame(self, frame: SimulationFrame) -> None:
        self._lbl_mission_status.setText(frame.mission.status.value.upper())
        mission_in_progress = frame.mission.status in {
            MissionStatus.ACTIVE,
            MissionStatus.HOLDING,
            MissionStatus.PAUSED,
            MissionStatus.AWAITING_RECOVERY,
        }
        mission_paused = frame.mission.status in {
            MissionStatus.HOLDING,
            MissionStatus.PAUSED,
            MissionStatus.AWAITING_RECOVERY,
        }
        self.set_enabled_state(mission_in_progress, mission_paused)
        self._lbl_current_wp.setText(self._coordinate_text(frame.mission.current_waypoint))
        self._lbl_next_wp.setText(self._coordinate_text(frame.mission.next_waypoint))
        self._lbl_route_points.setText(str(len(frame.mission.planned_route)))
        confidence = frame.hcd1_result.navigation_confidence if frame.hcd1_result else None
        self._lbl_nav_conf.setText(f"{confidence * 100.0:.0f}%" if confidence is not None else "N/A")
        replan_count = sum(1 for event in frame.mission_events if event.kind in {"route_replanned", "route_recomputed"})
        self._lbl_replans.setText(str(replan_count))
        self._lbl_obstacles.setText(str(len(frame.mission.confirmed_obstacles)))
        self._progress.setValue(int(round(frame.mission.route_progress * 100.0)))
        if frame.mission.status.value == "completed":
            self._lbl_result.setText("COMPLETED")
        elif frame.mission.status.value == "failed":
            self._lbl_result.setText(f"FAILED: {frame.mission.failure_reason.value}")
        elif frame.mission.status.value == "cancelled":
            self._lbl_result.setText("CANCELLED")
        else:
            self._lbl_result.setText("In progress")

        decisions = frame.mission_decision_history[-20:]
        self._decision_table.setRowCount(len(decisions))
        for row, event in enumerate(decisions):
            step = event.get("step", 0)
            action = event.get("action", "")
            reason = event.get("reason", "")
            self._decision_table.setItem(row, 0, QTableWidgetItem(str(step)))
            self._decision_table.setItem(row, 1, QTableWidgetItem(str(action)))
            self._decision_table.setItem(row, 2, QTableWidgetItem(str(reason)))
