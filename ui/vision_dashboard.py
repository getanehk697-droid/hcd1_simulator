"""Vision & Environmental Awareness Dashboard tab for the HCD1 Flight Simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal, QRectF
from PySide6.QtGui import QBrush, QColor, QConicalGradient, QFont, QGradient, QImage, QPainter, QPen, QPixmap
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


@dataclass
class ForwardViewConfig:
    """Configuration for forward-facing spatial awareness visualization."""
    field_of_view_deg: float = 70.0
    draw_horizon: bool = True
    draw_obstacle_markers: bool = True
    draw_range_circles: bool = True
    draw_object_labels: bool = True
    min_object_distance_m: float = 0.5
    max_object_distance_m: float = 15.0


class SpatialAwarenessView:
    """Forward-facing coordinate visualization for spatial awareness overlay."""

    def __init__(self, config: ForwardViewConfig | None = None):
        self.config = config or ForwardViewConfig()

    def render_forward_view(
        self,
        painter: QPainter,
        target_rect: QRectF,
        drone_yaw_rad: float | None,
        objects: tuple,
        rays: tuple,
        voxel_size_m: float,
        is_simulated: bool,
    ) -> None:
        """Render a forward-facing coordinate view with obstacles and measurements."""
        if not objects and not rays:
            return

        # Draw gradient background for depth perception
        self._draw_depth_gradient(painter, target_rect)

        # Draw grid lines for distance reference
        self._draw_distance_grid(painter, target_rect)

        # Draw range rays (observed free space / occupied cells)
        self._draw_range_rays(painter, target_rect, rays, drone_yaw_rad)

        # Draw obstacle markers and object positions
        self._draw_obstacles(painter, target_rect, objects, drone_yaw_rad)

        # Draw horizon line if enabled
        if self.config.draw_horizon:
            self._draw_horizon(painter, target_rect)

    def _draw_depth_gradient(
        self, painter: QPainter, rect: QRectF
    ) -> None:
        """Draw a subtle depth gradient from foreground (bright) to background (dark)."""
        gradient = QConicalGradient(rect.center(), 0)
        gradient.setColorAt(0.0, QColor(20, 30, 45, 120))
        gradient.setColorAt(1.0, QColor(10, 15, 25, 180))
        painter.setBrush(gradient)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(rect, 4, 4)

    def _draw_distance_grid(
        self, painter: QPainter, rect: QRectF
    ) -> None:
        """Draw distance reference circles at 3m intervals."""
        center = rect.center()
        radius = min(rect.width(), rect.height()) * 0.45

        for distance_m, color in [
            (3.0, QColor(100, 150, 200, 80)),
            (6.0, QColor(80, 120, 180, 60)),
            (9.0, QColor(60, 100, 160, 40)),
            (12.0, QColor(40, 80, 140, 30)),
            (15.0, QColor(20, 60, 120, 20)),
        ]:
            painter.setPen(QPen(color, 1.0, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, radius * (distance_m / 15.0), radius * (distance_m / 15.0))

            # Draw distance label on the right edge
            label = f"{distance_m:.0f}m"
            painter.setPen(QPen(QColor(100, 150, 200), 1.0))
            painter.setFont(QFont("Consolas", 7))
            painter.drawText(
                rect.right() - 30,
                center.y() - 10,
                label
            )

    def _draw_horizon(
        self, painter: QPainter, rect: QRectF
    ) -> None:
        """Draw a subtle horizon line dividing sky and ground."""
        center_y = rect.center().y()
        painter.setPen(QPen(QColor(100, 100, 120, 180), 1.0, Qt.PenStyle.DashDotLine))
        painter.drawLine(rect.left(), center_y, rect.right(), center_y)

        # Horizon label
        painter.setFont(QFont("Consolas", 7))
        painter.setPen(QPen(QColor(150, 150, 170), 1.0))
        painter.drawText(rect.left() + 5, center_y - 5, "HORIZON")

    def _draw_range_rays(
        self,
        painter: QPainter,
        rect: QRectF,
        rays: tuple,
        drone_yaw_rad: float | None,
    ) -> None:
        """Draw observed range rays showing measured distances."""
        center = rect.center()
        max_dist = self.config.max_object_distance_m
        radius = min(rect.width(), rect.height()) * 0.45

        for ray in rays:
            if not ray.confidence or ray.confidence < 0.5:
                continue

            # Convert endpoint to angular position relative to drone orientation
            dx = ray.endpoint_enu_m[0] - ray.origin_enu_m[0]
            dy = ray.endpoint_enu_m[1] - ray.origin_enu_m[1]

            if dx <= 0:
                continue  # Behind the drone

            distance = math.sqrt(dx * dx + dy * dy)
            if distance > max_dist:
                distance = max_dist

            # Calculate angle relative to forward (X) axis
            angle = math.atan2(dy, dx)
            if drone_yaw_rad is not None:
                angle -= drone_yaw_rad

            # Convert angle to screen coordinates
            screen_angle = angle  # Already in radians
            screen_x = center.x() + (distance / max_dist) * radius * math.cos(screen_angle)
            screen_y = center.y() + (distance / max_dist) * radius * math.sin(screen_angle)

            # Draw ray
            alpha = int(200 * ray.confidence)
            pen_color = QColor(0, 200, 150, alpha) if ray.is_simulated else QColor(0, 255, 200, alpha)
            painter.setPen(QPen(pen_color, 2.0, Qt.PenStyle.SolidLine))
            painter.drawLine(center.x(), center.y(), screen_x, screen_y)

    def _draw_obstacles(
        self,
        painter: QPainter,
        rect: QRectF,
        objects: tuple,
        drone_yaw_rad: float | None,
    ) -> None:
        """Draw obstacle markers and object positions with uncertainty bounds."""
        center = rect.center()
        radius = min(rect.width(), rect.height()) * 0.45
        max_dist = self.config.max_object_distance_m

        for obj in objects:
            if obj.estimated_enu_m is None:
                continue

            # Convert to relative position from drone
            dx = obj.estimated_enu_m[0]
            dy = obj.estimated_enu_m[1]

            if dx <= 0:
                continue  # Behind the drone

            distance = math.sqrt(dx * dx + dy * dy)
            if distance > max_dist:
                distance = max_dist

            # Calculate angle relative to forward
            angle = math.atan2(dy, dx)
            if drone_yaw_rad is not None:
                angle -= drone_yaw_rad

            # Convert to screen coordinates
            screen_x = center.x() + (distance / max_dist) * radius * math.cos(angle)
            screen_y = center.y() + (distance / max_dist) * radius * math.sin(angle)

            # Draw marker based on category and route relevance
            if obj.route_relevant:
                color = QColor(245, 158, 66, 220)  # Amber for route-relevant
                size = 10
            elif obj.confidence >= 0.7:
                color = QColor(34, 197, 94, 200)  # Green for high confidence
                size = 8
            else:
                color = QColor(161, 161, 173, 180)  # Gray for lower confidence
                size = 6

            # Draw filled circle marker
            painter.setBrush(QBrush(color))
            painter.setPen(QPen(color.darker(150), 1.0))
            painter.drawEllipse(screen_x - size/2, screen_y - size/2, size, size)

            # Draw uncertainty circle if available
            if obj.uncertainty_m is not None and obj.uncertainty_m > 0:
                uncertainty_radius = (obj.uncertainty_m / max_dist) * radius
                uncertainty_color = QColor(color.red(), color.green(), color.blue(), 80)
                painter.setPen(QPen(uncertainty_color, 1.0, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(screen_x - uncertainty_radius, screen_y - uncertainty_radius,
                                   uncertainty_radius * 2, uncertainty_radius * 2)

            # Draw object label if enabled
            if self.config.draw_object_labels and obj.confidence >= 0.3:
                label = f"#{obj.object_id}"
                painter.setPen(QPen(QColor(226, 232, 240), 1.0))
                painter.setFont(QFont("Consolas", 6, QFont.Weight.Bold))
                painter.drawText(screen_x + 5, screen_y - 5, label)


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
