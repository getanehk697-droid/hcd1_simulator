"""Interactive 3D quadcopter viewport rendered with PySide6 QPainter + NumPy projection."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QPolygonF, QWheelEvent
from PySide6.QtWidgets import QWidget

from simulator.physics import rotation_matrix_body_to_world
from vision.spatial_map import CellState, SpatialMapSnapshot


class DroneViewport3D(QWidget):
    """3D perspective viewport with orbit, zoom, pan, ground grid, axes, and quadcopter."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 360)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # Camera state (spherical orbit around target)
        self._azimuth_deg: float = 42.0
        self._elevation_deg: float = 26.0
        self._distance: float = 9.0
        self._target = np.array([0.0, 0.0, 1.0], dtype=float)

        # Mouse drag state
        self._last_pos: QPointF | None = None
        self._drag_mode: str | None = None

        # Drone state
        self._position = (0.0, 0.0, 0.0)
        self._orientation_rpy = (0.0, 0.0, 0.0)
        self._motor_cmds = (0.0, 0.0, 0.0, 0.0)
        self._rotor_phase = 0.0
        self._trail: deque[tuple[float, float, float]] = deque(maxlen=220)
        self._status_text = "DEMO MODE | STOPPED"
        self._planned_route: list[tuple[float, float, float]] = []
        self._obstacles: list[tuple[float, float, float, float]] = []  # (x, y, radius, height)
        self._awareness_map: SpatialMapSnapshot | None = None

    def set_navigation_overlays(
        self,
        planned_route: list[tuple[float, float, float]],
        obstacles: list[tuple[float, float, float, float]],
    ) -> None:
        self._planned_route = list(planned_route)
        self._obstacles = list(obstacles)
        self.update()

    def set_awareness_map(self, spatial_map: SpatialMapSnapshot | None) -> None:
        """Display sensor-derived map evidence without filling unknown space."""
        self._awareness_map = spatial_map
        self.update()

    def update_drone_state(
        self,
        position_enu: tuple[float, float, float],
        orientation_rpy_rad: tuple[float, float, float],
        motor_cmds: tuple[float, float, float, float],
        status_text: str,
    ) -> None:
        self._position = position_enu
        self._orientation_rpy = orientation_rpy_rad
        self._motor_cmds = motor_cmds
        self._status_text = status_text
        avg_cmd = sum(motor_cmds) / 4.0
        self._rotor_phase = (self._rotor_phase + 0.35 + 1.8 * avg_cmd) % (2.0 * math.pi)
        if not self._trail or (
            abs(self._trail[-1][0] - position_enu[0]) > 0.04
            or abs(self._trail[-1][1] - position_enu[1]) > 0.04
            or abs(self._trail[-1][2] - position_enu[2]) > 0.04
        ):
            self._trail.append(position_enu)
        self.update()

    def clear_trail(self) -> None:
        self._trail.clear()
        self.update()

    def reset_camera(self) -> None:
        self._azimuth_deg = 42.0
        self._elevation_deg = 26.0
        self._distance = 9.0
        self._target = np.array([0.0, 0.0, 1.0], dtype=float)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus()
        self._last_pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self._drag_mode = "orbit"
        elif event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or (
            event.button() == Qt.MouseButton.LeftButton and (event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        ):
            self._drag_mode = "pan"

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_pos is None or self._drag_mode is None:
            return
        dx = event.position().x() - self._last_pos.x()
        dy = event.position().y() - self._last_pos.y()
        self._last_pos = event.position()

        if self._drag_mode == "orbit":
            self._azimuth_deg = (self._azimuth_deg - dx * 0.45) % 360.0
            self._elevation_deg = max(3.0, min(88.0, self._elevation_deg + dy * 0.45))
        elif self._drag_mode == "pan":
            az = math.radians(self._azimuth_deg)
            right = np.array([-math.sin(az), math.cos(az), 0.0])
            fwd = np.array([-math.cos(az), -math.sin(az), 0.0])
            scale = self._distance * 0.0022
            self._target = self._target - right * (dx * scale) + fwd * (dy * scale)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_mode = None
        self._last_pos = None

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.reset_camera()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        factor = 0.88 if delta > 0 else 1.13
        self._distance = max(2.0, min(45.0, self._distance * factor))
        self.update()

    def _project_points(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project Nx3 ENU world points to Nx2 screen coordinates and depth."""
        az = math.radians(self._azimuth_deg)
        el = math.radians(self._elevation_deg)

        cam_offset = np.array([
            self._distance * math.cos(el) * math.cos(az),
            self._distance * math.cos(el) * math.sin(az),
            self._distance * math.sin(el),
        ])
        cam_pos = self._target + cam_offset

        fwd = self._target - cam_pos
        fwd /= np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, world_up)
        norm_r = np.linalg.norm(right)
        right = right / norm_r if norm_r > 1e-6 else np.array([1.0, 0.0, 0.0])
        up = np.cross(right, fwd)

        rel = pts - cam_pos
        cx = rel @ right
        cy = rel @ up
        cz = rel @ fwd  # depth along camera forward

        fov_scale = min(self.width(), self.height()) * 1.15
        safe_z = np.where(cz > 0.1, cz, 0.1)
        sx = self.width() * 0.5 + (cx / safe_z) * fov_scale
        sy = self.height() * 0.5 - (cy / safe_z) * fov_scale
        return np.column_stack((sx, sy)), cz

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Background
        painter.fillRect(self.rect(), QColor("#0d1117"))
        painter.setPen(QColor("#94a3b8"))
        painter.setFont(QFont("Segoe UI", 8))

        # 1. Ground grid (-6..6 m)
        grid_lines = []
        for i in range(-6, 7):
            grid_lines.append((float(i), -6.0, 0.0))
            grid_lines.append((float(i), 6.0, 0.0))
            grid_lines.append((-6.0, float(i), 0.0))
            grid_lines.append((6.0, float(i), 0.0))
        grid_arr = np.array(grid_lines, dtype=float)
        g_2d, g_z = self._project_points(grid_arr)

        for idx in range(0, len(g_2d), 2):
            if g_z[idx] <= 0.15 and g_z[idx + 1] <= 0.15:
                continue
            is_center = (idx // 2) % 2 == 0 and abs(grid_arr[idx, 0]) < 1e-6 or abs(grid_arr[idx, 1]) < 1e-6
            pen = QPen(QColor("#263040") if not is_center else QColor("#36455a"), 1.0)
            painter.setPen(pen)
            painter.drawLine(
                QPointF(g_2d[idx, 0], g_2d[idx, 1]),
                QPointF(g_2d[idx + 1, 0], g_2d[idx + 1, 1]),
            )

        # 2. World coordinate axes at origin (X=East red, Y=North green, Z=Up blue)
        axes_pts = np.array([
            [0.0, 0.0, 0.0], [1.6, 0.0, 0.0],
            [0.0, 0.0, 0.0], [0.0, 1.6, 0.0],
            [0.0, 0.0, 0.0], [0.0, 0.0, 1.6],
        ])
        ax_2d, ax_z = self._project_points(axes_pts)
        axis_specs = [
            (0, QColor("#ef4444"), "X (E)"),
            (2, QColor("#22c55e"), "Y (N)"),
            (4, QColor("#3b82f6"), "Z (Up)"),
        ]
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        for start_i, color, label in axis_specs:
            if ax_z[start_i] > 0.15 and ax_z[start_i + 1] > 0.15:
                painter.setPen(QPen(color, 2.0))
                p0 = QPointF(ax_2d[start_i, 0], ax_2d[start_i, 1])
                p1 = QPointF(ax_2d[start_i + 1, 0], ax_2d[start_i + 1, 1])
                painter.drawLine(p0, p1)
                painter.drawText(p1 + QPointF(4, -4), label)

        # 3. Virtual obstacles & planned route
        for ox, oy, orad, oheight in self._obstacles:
            ring_pts = []
            for k in range(17):
                ang = 2.0 * math.pi * k / 16.0
                ring_pts.append((ox + orad * math.cos(ang), oy + orad * math.sin(ang), 0.0))
                ring_pts.append((ox + orad * math.cos(ang), oy + orad * math.sin(ang), min(oheight, 4.0)))
            r_arr = np.array(ring_pts, dtype=float)
            r_2d, r_z = self._project_points(r_arr)
            painter.setPen(QPen(QColor("#ef4444"), 1.3))
            for idx in range(0, len(r_2d) - 2, 2):
                if r_z[idx] > 0.15 and r_z[idx + 2] > 0.15:
                    painter.drawLine(QPointF(r_2d[idx, 0], r_2d[idx, 1]), QPointF(r_2d[idx + 2, 0], r_2d[idx + 2, 1]))
                    painter.drawLine(QPointF(r_2d[idx + 1, 0], r_2d[idx + 1, 1]), QPointF(r_2d[idx + 3, 0], r_2d[idx + 3, 1]))
                if idx % 4 == 0 and r_z[idx] > 0.15 and r_z[idx + 1] > 0.15:
                    painter.drawLine(QPointF(r_2d[idx, 0], r_2d[idx, 1]), QPointF(r_2d[idx + 1, 0], r_2d[idx + 1, 1]))

        if len(self._planned_route) >= 1:
            wp_arr = np.array(self._planned_route, dtype=float)
            w_2d, w_z = self._project_points(wp_arr)
            painter.setPen(QPen(QColor("#22c55e"), 1.6, Qt.PenStyle.DashLine))
            for i in range(len(w_2d) - 1):
                if w_z[i] > 0.15 and w_z[i + 1] > 0.15:
                    painter.drawLine(QPointF(w_2d[i, 0], w_2d[i, 1]), QPointF(w_2d[i + 1, 0], w_2d[i + 1, 1]))
            painter.setBrush(QColor("#22c55e"))
            for i in range(len(w_2d)):
                if w_z[i] > 0.15:
                    painter.drawEllipse(QPointF(w_2d[i, 0], w_2d[i, 1]), 4.5, 4.5)

        # 3.5. Sparse awareness evidence; omitted voxels remain unknown.
        if self._awareness_map is not None:
            cells = self._awareness_map.cells
            stride = max(1, len(cells) // 800)
            for cell in cells[::stride]:
                point_2d, depth = self._project_points(
                    np.array([cell.center_enu_m], dtype=float)
                )
                if depth[0] <= 0.15:
                    continue
                alpha = int(50 + 180 * cell.confidence)
                color = (
                    QColor(239, 68, 68, alpha)
                    if cell.state is CellState.OCCUPIED
                    else QColor(34, 197, 94, alpha // 2)
                )
                painter.setPen(QPen(Qt.PenStyle.NoPen))
                painter.setBrush(color)
                radius = 4.0 if cell.state is CellState.OCCUPIED else 2.5
                painter.drawEllipse(
                    QPointF(point_2d[0, 0], point_2d[0, 1]),
                    radius,
                    radius,
                )

        # 3.6. Known-map extent: a subtle wireframe box around measured voxels so
        # the operator can see where sensor evidence exists; everything outside
        # the box is unknown / unmeasured.
        if self._awareness_map is not None and len(self._awareness_map.cells) > 0:
            centers = np.array(
                [cell.center_enu_m for cell in self._awareness_map.cells], dtype=float
            )
            lo = centers.min(axis=0)
            hi = centers.max(axis=0)
            pad = 0.5 * self._awareness_map.voxel_size_m
            corners = np.array(
                [
                    [lo[0] - pad, lo[1] - pad, lo[2] - pad],
                    [hi[0] + pad, lo[1] - pad, lo[2] - pad],
                    [hi[0] + pad, hi[1] + pad, lo[2] - pad],
                    [lo[0] - pad, hi[1] + pad, lo[2] - pad],
                    [lo[0] - pad, lo[1] - pad, hi[2] + pad],
                    [hi[0] + pad, lo[1] - pad, hi[2] + pad],
                    [hi[0] + pad, hi[1] + pad, hi[2] + pad],
                    [lo[0] - pad, hi[1] + pad, hi[2] + pad],
                ],
                dtype=float,
            )
            c_2d, c_z = self._project_points(corners)
            edges = (
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            )
            painter.setPen(QPen(QColor("#94a3b8"), 1.0))
            for a, b in edges:
                if c_z[a] > 0.15 and c_z[b] > 0.15:
                    painter.drawLine(
                        QPointF(c_2d[a, 0], c_2d[a, 1]),
                        QPointF(c_2d[b, 0], c_2d[b, 1]),
                    )

        # 4. Flight path trail
        if len(self._trail) >= 2:
            trail_arr = np.array(self._trail, dtype=float)
            t_2d, t_z = self._project_points(trail_arr)
            painter.setPen(QPen(QColor("#38bdf8"), 1.5))
            for i in range(len(t_2d) - 1):
                if t_z[i] > 0.15 and t_z[i + 1] > 0.15:
                    painter.drawLine(
                        QPointF(t_2d[i, 0], t_2d[i, 1]),
                        QPointF(t_2d[i + 1, 0], t_2d[i + 1, 1]),
                    )

        # 4. Drone shadow & altitude drop-line
        px, py, pz = self._position
        shadow_pts = np.array([[px, py, 0.0], [px, py, pz]], dtype=float)
        sh_2d, sh_z = self._project_points(shadow_pts)
        if sh_z[0] > 0.15:
            painter.setPen(QPen(QColor("#475569"), 1.0, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(sh_2d[0, 0], sh_2d[0, 1]), QPointF(sh_2d[1, 0], sh_2d[1, 1]))
            painter.setBrush(QColor(15, 23, 42, 160))
            painter.setPen(QPen(QColor("#64748b"), 1.0))
            painter.drawEllipse(QPointF(sh_2d[0, 0], sh_2d[0, 1]), 10.0, 5.0)

        # 5. 3D Quadcopter geometry in body frame -> world ENU
        roll, pitch, yaw = self._orientation_rpy
        rot = np.array(rotation_matrix_body_to_world(roll, pitch, yaw), dtype=float)
        pos = np.array([px, py, pz], dtype=float)

        arm = 0.28
        d = arm / math.sqrt(2.0)
        # Arms: FR, RL, FL, RR
        motor_body = np.array([
            [d, -d, 0.0],
            [-d, d, 0.0],
            [d, d, 0.0],
            [-d, -d, 0.0],
        ])
        fwd_body = np.array([[0.0, 0.0, 0.0], [0.24, 0.0, 0.0]])
        body_box = np.array([
            [0.09, -0.06, 0.0],
            [0.09, 0.06, 0.0],
            [-0.09, 0.06, 0.0],
            [-0.09, -0.06, 0.0],
        ])

        motors_w = (motor_body @ rot.T) + pos
        fwd_w = (fwd_body @ rot.T) + pos
        box_w = (body_box @ rot.T) + pos
        center_w = pos.reshape(1, 3)

        all_pts = np.vstack([center_w, motors_w, fwd_w, box_w])
        p2d, pz_cam = self._project_points(all_pts)

        if pz_cam[0] > 0.15:
            c2d = QPointF(p2d[0, 0], p2d[0, 1])
            # Draw 4 arms
            for i in range(4):
                mp = QPointF(p2d[1 + i, 0], p2d[1 + i, 1])
                is_front = i in (0, 2)
                painter.setPen(QPen(QColor("#cbd5e1") if not is_front else QColor("#f59e0b"), 3.0))
                painter.drawLine(c2d, mp)

                # Rotor disc & spinning blade
                rotor_r = max(6.0, min(26.0, 115.0 / max(1.0, pz_cam[1 + i])))
                painter.setPen(QPen(QColor("#38bdf8") if is_front else QColor("#94a3b8"), 1.5))
                painter.setBrush(QColor(56, 189, 248, 35) if is_front else QColor(148, 163, 184, 25))
                painter.drawEllipse(mp, rotor_r, rotor_r * 0.55)

                angle = self._rotor_phase + i * 1.1
                bx = rotor_r * math.cos(angle)
                by = rotor_r * 0.55 * math.sin(angle)
                painter.setPen(QPen(QColor("#e2e8f0"), 1.4))
                painter.drawLine(mp - QPointF(bx, by), mp + QPointF(bx, by))

            # Central chassis polygon
            poly = QPolygonF([QPointF(p2d[7 + j, 0], p2d[7 + j, 1]) for j in range(4)])
            painter.setPen(QPen(QColor("#f8fafc"), 1.5))
            painter.setBrush(QColor("#1e293b"))
            painter.drawPolygon(poly)

            # Forward heading indicator
            painter.setPen(QPen(QColor("#ef4444"), 2.2))
            painter.drawLine(
                QPointF(p2d[5, 0], p2d[5, 1]),
                QPointF(p2d[6, 0], p2d[6, 1]),
            )

        # 6. HUD Overlay
        occupied = free = dropped = 0
        if self._awareness_map is not None:
            occupied = self._awareness_map.occupied_cell_count
            free = self._awareness_map.observed_free_cell_count
            dropped = (
                self._awareness_map.dropped_cell_count
                + self._awareness_map.dropped_object_count
            )
        painter.setPen(QColor("#e2e8f0"))
        painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        painter.drawText(12, 22, self._status_text)
        painter.setPen(QColor("#94a3b8"))
        painter.setFont(QFont("Segoe UI", 8))
        painter.drawText(
            12,
            self.height() - 12,
            f"Alt: {pz:.2f} m | Pos: ({px:+.2f}, {py:+.2f}, {pz:.2f}) m | "
            f"Map: {occupied} occupied / {free} observed-free / {dropped} dropped "
            "(rest unknown/unmeasured)",
        )
        painter.drawText(
            12,
            self.height() - 24,
            "Red = occupied | Green = observed-free | Wireframe = known extent | "
            "Drag: Orbit | Right-Drag: Pan | Scroll: Zoom | Double-Click: Reset",
        )
