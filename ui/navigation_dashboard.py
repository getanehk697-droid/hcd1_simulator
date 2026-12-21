"""Navigation Dashboard displaying EKF state, route progress, and obstacle controls."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from simulator.simulation_engine import SimulationFrame


class NavigationDashboard(QWidget):
    """Displays EKF position, confidence, waypoint progress, and route actions."""

    start_demo_route_clicked = Signal()
    pause_route_clicked = Signal()
    resume_route_clicked = Signal()
    cancel_route_clicked = Signal()
    gps_outage_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(330)
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # 1. EKF Navigation State
        ekf_box = QGroupBox("EKF Navigation State [SIM]")
        ekf_form = QFormLayout(ekf_box)
        self._lbl_est_pos = self._val_label()
        self._lbl_target_pos = self._val_label()
        self._lbl_pos_err = self._val_label()
        self._lbl_conf = self._val_label()
        self._lbl_origin = self._val_label()
        ekf_form.addRow("Est. Position (ENU):", self._lbl_est_pos)
        ekf_form.addRow("Target Position:", self._lbl_target_pos)
        ekf_form.addRow("Est. Pos Error (±m):", self._lbl_pos_err)
        ekf_form.addRow("Nav Confidence:", self._lbl_conf)
        ekf_form.addRow("GPS Origin:", self._lbl_origin)

        # 2. Route & Waypoint Progress
        route_box = QGroupBox("Autonomous Route & Obstacles")
        route_layout = QVBoxLayout(route_box)
        route_form = QFormLayout()
        self._lbl_route_status = self._val_label()
        self._lbl_curr_wp = self._val_label()
        self._lbl_next_wp = self._val_label()
        self._lbl_dist = self._val_label()
        self._prog_bar = QProgressBar()
        self._prog_bar.setRange(0, 100)
        self._prog_bar.setValue(0)
        route_form.addRow("Route Status:", self._lbl_route_status)
        route_form.addRow("Current Waypoint:", self._lbl_curr_wp)
        route_form.addRow("Next Waypoint:", self._lbl_next_wp)
        route_form.addRow("Dist to Destination:", self._lbl_dist)
        route_form.addRow("Route Progress:", self._prog_bar)

        btn_row1 = QHBoxLayout()
        self.btn_start_route = QPushButton("Run Obstacle Route")
        self.btn_start_route.setStyleSheet("background-color: #0f766e; color: white; font-weight: bold;")
        self.btn_pause_route = QPushButton("Pause")
        self.btn_resume_route = QPushButton("Resume")
        self.btn_cancel_route = QPushButton("Cancel")
        btn_row1.addWidget(self.btn_start_route)
        btn_row1.addWidget(self.btn_pause_route)
        btn_row1.addWidget(self.btn_resume_route)
        btn_row1.addWidget(self.btn_cancel_route)

        self.chk_gps_outage = QCheckBox("Simulate GPS Outage (EKF dead-reckoning test)")
        route_layout.addLayout(route_form)
        route_layout.addLayout(btn_row1)
        route_layout.addWidget(self.chk_gps_outage)

        root.addWidget(ekf_box)
        root.addWidget(route_box)
        root.addStretch()

        self.btn_start_route.clicked.connect(self.start_demo_route_clicked.emit)
        self.btn_pause_route.clicked.connect(self.pause_route_clicked.emit)
        self.btn_resume_route.clicked.connect(self.resume_route_clicked.emit)
        self.btn_cancel_route.clicked.connect(self.cancel_route_clicked.emit)
        self.chk_gps_outage.toggled.connect(self.gps_outage_toggled.emit)

    @staticmethod
    def _val_label() -> QLabel:
        lbl = QLabel("--")
        lbl.setStyleSheet("font-family: Consolas; color: #e2e8f0;")
        lbl.setWordWrap(True)
        return lbl

    def set_gps_outage_state(self, active: bool) -> None:
        """Reflect the active scenario's GPS outage without re-emitting a user toggle."""
        blocker = QSignalBlocker(self.chk_gps_outage)
        self.chk_gps_outage.setChecked(active)
        del blocker

    def update_frame(self, frame: SimulationFrame) -> None:
        res = frame.hcd1_result
        if res is None or res.ekf_position_enu_m is None:
            self._lbl_est_pos.setText("--")
            self._lbl_target_pos.setText("--")
            self._lbl_pos_err.setText("--")
            self._lbl_conf.setText("--")
            self._lbl_origin.setText("--")
            self._lbl_route_status.setText("IDLE")
            self._lbl_curr_wp.setText("--")
            self._lbl_next_wp.setText("--")
            self._lbl_dist.setText("--")
            self._prog_bar.setValue(0)
            return

        ep = res.ekf_position_enu_m
        self._lbl_est_pos.setText(f"({ep[0]:+.2f}, {ep[1]:+.2f}, {ep[2]:+.2f}) m")
        if res.desired_position_enu_m:
            tp = res.desired_position_enu_m
            self._lbl_target_pos.setText(f"({tp[0]:+.2f}, {tp[1]:+.2f}, {tp[2]:+.2f}) m")
        self._lbl_pos_err.setText(
            f"±{res.position_std_m:.2f} m" if res.position_std_m is not None else "--"
        )
        self._lbl_conf.setText(
            f"{res.navigation_confidence * 100.0:.0f}%" if res.navigation_confidence is not None else "--"
        )
        self._lbl_origin.setText("LOCKED (Averaged)" if res.origin_locked else "ACQUIRING...")

        rt = res.route_state
        if rt:
            self._lbl_route_status.setText(
                f"{rt.get('status', 'idle').upper()} ({rt.get('current_index', 0) + 1}/{rt.get('total_waypoints', 0)})"
            )
            cwp = rt.get("current_waypoint")
            nwp = rt.get("next_waypoint")
            self._lbl_curr_wp.setText(f"({cwp[0]:+.1f}, {cwp[1]:+.1f}, {cwp[2]:+.1f})" if cwp else "--")
            self._lbl_next_wp.setText(f"({nwp[0]:+.1f}, {nwp[1]:+.1f}, {nwp[2]:+.1f})" if nwp else "Final")
            self._lbl_dist.setText(f"{rt.get('distance_to_current_m', 0.0):.2f} m")
            self._prog_bar.setValue(int(round(rt.get("progress", 0.0) * 100.0)))
        else:
            self._lbl_route_status.setText("IDLE")
            self._lbl_curr_wp.setText("--")
            self._lbl_next_wp.setText("--")
            self._lbl_dist.setText("--")
            self._prog_bar.setValue(0)
