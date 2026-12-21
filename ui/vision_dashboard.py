"""Vision & Environmental Awareness Dashboard tab for the HCD1 Flight Simulator."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from simulator.simulation_engine import SimulationFrame


class VisionDashboard(QWidget):
    """Displays simulated camera feed with bounding boxes, detections, and latency."""

    lighting_changed = Signal(float)
    visibility_changed = Signal(float)
    camera_interrupted_toggled = Signal(bool)
    camera_source_apply_clicked = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(340)
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # 1. Live Camera Feed
        self._camera_box = QGroupBox("Simulated Forward Camera [SIM]")
        cam_layout = QVBoxLayout(self._camera_box)
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Camera source:"))
        self.combo_camera_source = QComboBox()
        self.combo_camera_source.addItem("Simulated camera [SIM]", "simulation")
        source_row.addWidget(self.combo_camera_source, stretch=1)
        self.btn_apply_camera_source = QPushButton("Use Selected Source")
        source_row.addWidget(self.btn_apply_camera_source)
        cam_layout.addLayout(source_row)
        self._lbl_camera_source = QLabel("SIMULATED FORWARD CAMERA [SIM]")
        self._lbl_camera_source.setStyleSheet(
            "color: #fbbf24; font-family: Consolas; font-weight: bold;"
        )
        cam_layout.addWidget(self._lbl_camera_source)
        self._cam_label = QLabel("No camera frame yet")
        self._cam_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._cam_label.setMinimumHeight(175)
        self._cam_label.setStyleSheet("background-color: #0b0f14; border: 1px solid #334155;")
        cam_layout.addWidget(self._cam_label)

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(QLabel("Light:"))
        self.spin_light = QDoubleSpinBox()
        self.spin_light.setRange(0.2, 1.5)
        self.spin_light.setSingleStep(0.1)
        self.spin_light.setValue(1.0)
        ctrl_row.addWidget(self.spin_light)

        ctrl_row.addWidget(QLabel("Visibility:"))
        self.spin_vis = QDoubleSpinBox()
        self.spin_vis.setRange(0.2, 1.0)
        self.spin_vis.setSingleStep(0.1)
        self.spin_vis.setValue(1.0)
        ctrl_row.addWidget(self.spin_vis)

        self.chk_interrupt = QCheckBox("Interrupt Cam")
        ctrl_row.addWidget(self.chk_interrupt)
        cam_layout.addLayout(ctrl_row)

        # 2. Awareness Metrics
        stat_box = QGroupBox("Environmental Awareness Status")
        stat_form = QFormLayout(stat_box)
        self._lbl_status = self._val_label()
        self._lbl_latency = self._val_label()
        self._lbl_freq = self._val_label()
        self._lbl_route_alert = self._val_label()
        self._lbl_map = self._val_label()
        stat_form.addRow("Awareness Status:", self._lbl_status)
        stat_form.addRow("Detection Latency:", self._lbl_latency)
        stat_form.addRow("Detection Freq:", self._lbl_freq)
        stat_form.addRow("Route Alert:", self._lbl_route_alert)
        stat_form.addRow("Spatial Map:", self._lbl_map)

        # 3. Detected Objects Table
        self._table = QTableWidget(0, 9)
        self._table.setHorizontalHeaderLabels(
            [
                "ID",
                "Category",
                "Conf",
                "Identity",
                "Track",
                "Range ±σ",
                "ENU estimate (m)",
                "Projected W/H (m)",
                "Source",
            ]
        )
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setStyleSheet("background-color: #0b0f14; color: #e2e8f0; gridline-color: #1e293b;")

        self._history_table = QTableWidget(0, 4)
        self._history_table.setHorizontalHeaderLabels(
            ["Persistent track", "State", "Observations", "Last observed"]
        )
        self._history_table.horizontalHeader().setStretchLastSection(True)
        self._history_table.setMaximumHeight(120)
        self._history_table.setStyleSheet(
            "background-color: #0b0f14; color: #e2e8f0; gridline-color: #1e293b;"
        )
        self._local_camera_active = False

        root.addWidget(self._camera_box)
        root.addWidget(stat_box)
        root.addWidget(self._table, stretch=1)
        root.addWidget(QLabel("Persistent map-object history"))
        root.addWidget(self._history_table)

        self.spin_light.valueChanged.connect(lambda v: self.lighting_changed.emit(float(v)))
        self.spin_vis.valueChanged.connect(lambda v: self.visibility_changed.emit(float(v)))
        self.chk_interrupt.toggled.connect(self.camera_interrupted_toggled.emit)
        self.btn_apply_camera_source.clicked.connect(
            lambda: self.camera_source_apply_clicked.emit(
                str(self.combo_camera_source.currentData())
            )
        )

    def set_local_camera_devices(
        self,
        devices: tuple[tuple[str, str], ...],
    ) -> None:
        """List discovered cameras without opening or starting any device."""
        selected_id = self.combo_camera_source.currentData()
        self.combo_camera_source.clear()
        self.combo_camera_source.addItem("Simulated camera [SIM]", "simulation")
        for device_id, description in devices:
            self.combo_camera_source.addItem(
                f"Local camera: {description} [PREVIEW ONLY]",
                device_id,
            )
        index = self.combo_camera_source.findData(selected_id)
        self.combo_camera_source.setCurrentIndex(max(0, index))

    def set_camera_status(self, status: str) -> None:
        if self._local_camera_active:
            status = f"{status} | Awareness remains on simulated feed"
        self._lbl_camera_source.setText(status)

    def begin_local_camera_preview(self) -> None:
        """Stop drawing simulated frames while an explicitly selected camera opens."""
        self._local_camera_active = True
        self._camera_box.setTitle("Local Webcam Preview [PREVIEW ONLY]")
        self._cam_label.setPixmap(QPixmap())
        self._cam_label.setText("Waiting for local preview frame...")

    def set_local_camera_frame(
        self,
        image: QImage,
        timestamp: str,
        width: int,
        height: int,
        frame_rate: float,
    ) -> None:
        """Display a preview-only local frame without synthetic awareness overlays."""
        self._local_camera_active = True
        self._camera_box.setTitle("Local Webcam Preview [PREVIEW ONLY]")
        pixmap = QPixmap.fromImage(image).scaled(
            self._cam_label.width(),
            self._cam_label.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._cam_label.setText("")
        self._cam_label.setPixmap(pixmap)
        self._lbl_camera_source.setText(
            f"LOCAL WEBCAM PREVIEW ONLY | {width}x{height} | "
            f"{frame_rate:.1f} FPS | {timestamp} | Awareness remains on simulated feed"
        )

    def clear_local_camera(self) -> None:
        """Return display ownership to the simulator's generated camera feed."""
        self._local_camera_active = False
        self._camera_box.setTitle("Simulated Forward Camera [SIM]")
        self._cam_label.setPixmap(QPixmap())
        self._cam_label.setText("Waiting for simulated camera frame [SIM]")
        self._lbl_camera_source.setText("SIMULATED FORWARD CAMERA [SIM]")

    @staticmethod
    def _val_label() -> QLabel:
        lbl = QLabel("--")
        lbl.setStyleSheet("font-family: Consolas; color: #e2e8f0;")
        return lbl

    def update_frame(self, frame: SimulationFrame) -> None:
        aw = frame.awareness
        cf = frame.camera_frame

        if not self._local_camera_active and (
            cf is None or not cf.valid or cf.image_rgb.size == 0
        ):
            self._cam_label.setPixmap(QPixmap())
            self._cam_label.setText("CAMERA INTERRUPTED [NO SIGNAL]")
        elif not self._local_camera_active:
            h, w, _ = cf.image_rgb.shape
            qimg = QImage(cf.image_rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            painter = QPainter(qimg)
            painter.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
            if aw is not None:
                for obj in aw.objects:
                    x1, y1, x2, y2 = obj.bbox_xyxy
                    color = QColor("#fbbf24") if obj.route_relevant else QColor("#22c55e")
                    painter.setPen(QPen(color, 1.5))
                    painter.drawRect(x1, y1, max(1, x2 - x1), max(1, y2 - y1))
                    painter.drawText(
                        x1,
                        max(9, y1 - 2),
                        f"#{obj.object_id} {obj.category} {obj.confidence:.0%}",
                    )
            painter.end()
            pix = QPixmap.fromImage(qimg).scaled(
                self._cam_label.width(),
                self._cam_label.height(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._cam_label.setPixmap(pix)

        if aw is None:
            self._lbl_status.setText("--")
            self._lbl_latency.setText("--")
            self._lbl_freq.setText("--")
            self._lbl_route_alert.setText("--")
            self._lbl_map.setText("--")
            self._table.setRowCount(0)
            self._history_table.setRowCount(0)
            return

        provenance = "SIM" if aw.is_simulated else "NON-SIM"
        self._lbl_status.setText(f"{aw.status} ({len(aw.objects)} objects) [{provenance}]")
        self._lbl_latency.setText(f"{aw.processing_latency_ms:.2f} ms")
        hz = 1000.0 / max(0.1, aw.processing_latency_ms)
        self._lbl_freq.setText(f"{hz:.0f} Hz max")
        self._lbl_route_alert.setText("UNMAPPED OBSTACLE NEAR ROUTE" if aw.route_alert else "Clear")
        spatial_map = aw.spatial_map
        if spatial_map is None:
            self._lbl_map.setText("Unavailable")
            map_objects = ()
        else:
            map_provenance = "SIM" if spatial_map.is_simulated else "NON-SIM"
            self._lbl_map.setText(
                f"{len(spatial_map.objects)} tracks; "
                f"{spatial_map.occupied_cell_count} occupied, "
                f"{spatial_map.observed_free_cell_count} observed-free; "
                f"{spatial_map.dropped_cell_count + spatial_map.dropped_object_count} capacity drops; "
                f"unmapped space = UNKNOWN [{map_provenance}]"
            )
            map_objects = spatial_map.objects

        self._table.setRowCount(len(aw.objects))
        for row, obj in enumerate(aw.objects):
            if obj.estimated_range_m is None:
                rng = "Unknown"
            elif obj.uncertainty_m is None:
                rng = f"{obj.estimated_range_m:.2f} ± unknown"
            else:
                rng = f"{obj.estimated_range_m:.2f} ± {obj.uncertainty_m:.2f}"
            enu = (
                "(" + ", ".join(f"{value:.2f}" for value in obj.estimated_enu_m) + ")"
                if obj.estimated_enu_m is not None
                else "Unknown"
            )
            dimensions = (
                "W/H/D=(" + ", ".join(f"{value:.2f}" for value in obj.dimensions_m) + ")"
                if obj.dimensions_m is not None
                else "Unknown"
            )
            if obj.projected_dimensions is not None:
                projected = obj.projected_dimensions
                width = f"{projected.width_m:.2f}" if projected.width_m is not None else "?"
                height = f"{projected.height_m:.2f}" if projected.height_m is not None else "?"
                width_sigma = (
                    f"±{projected.width_uncertainty_m:.2f}"
                    if projected.width_uncertainty_m is not None
                    else "±?"
                )
                height_sigma = (
                    f"±{projected.height_uncertainty_m:.2f}"
                    if projected.height_uncertainty_m is not None
                    else "±?"
                )
                dimensions = f"Projected W/H: {width}{width_sigma}/{height}{height_sigma}; D=?"
            vals = [
                str(obj.object_id),
                obj.category,
                f"{obj.confidence:.2f}",
                f"{obj.identity_confidence:.2f}",
                obj.tracking_status,
                rng,
                enu,
                dimensions,
                obj.position_source,
            ]
            for col, text in enumerate(vals):
                self._table.setItem(row, col, QTableWidgetItem(text))

        self._history_table.setRowCount(len(map_objects))
        for row, mapped in enumerate(map_objects):
            last_seen = mapped.last_observed_at.isoformat(timespec="seconds")
            values = [
                f"#{mapped.track_id} {mapped.category}",
                mapped.status.value,
                str(mapped.observation_count),
                last_seen,
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setToolTip(
                    f"First detected: {mapped.first_detected_at.isoformat(timespec='seconds')}\n"
                    f"Position source: {mapped.position_source}\n"
                    f"Position uncertainty: {mapped.position_uncertainty_m}\n"
                    f"Projected dimensions: {mapped.projected_dimensions}"
                )
                self._history_table.setItem(row, col, item)
