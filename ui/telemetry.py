"""Live Telemetry Dashboard for flight state, simulated sensors, and HCD1 navigation."""

from __future__ import annotations

import math

from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from simulator.simulation_engine import SimulationFrame


class TelemetryPanel(QScrollArea):
    """Displays real-time drone dynamics, simulated sensors, and HCD1 navigation state."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setMinimumWidth(330)

        container = QWidget()
        self.setWidget(container)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        # 1. Flight State
        flight_box = QGroupBox("Flight State (6-DOF)")
        flight_form = QFormLayout(flight_box)
        self._lbl_alt = self._val_label()
        self._lbl_pos = self._val_label()
        self._lbl_vel = self._val_label()
        self._lbl_acc = self._val_label()
        self._lbl_rpy = self._val_label()
        self._lbl_bat = self._val_label()
        flight_form.addRow("Altitude (Z):", self._lbl_alt)
        flight_form.addRow("Position (X,Y,Z):", self._lbl_pos)
        flight_form.addRow("Velocity (m/s):", self._lbl_vel)
        flight_form.addRow("Accel (m/s²):", self._lbl_acc)
        flight_form.addRow("Roll/Pitch/Yaw:", self._lbl_rpy)
        flight_form.addRow("Battery [SIM]:", self._lbl_bat)

        # 2. Simulated Sensors
        sensor_box = QGroupBox("Simulated Sensors [SIM]")
        sensor_form = QFormLayout(sensor_box)
        self._lbl_imu_acc = self._val_label()
        self._lbl_imu_gyro = self._val_label()
        self._lbl_imu_mag = self._val_label()
        self._lbl_baro = self._val_label()
        self._lbl_gps = self._val_label()
        self._lbl_ultra = self._val_label()
        self._lbl_env = self._val_label()
        sensor_form.addRow("IMU Accel (m/s²):", self._lbl_imu_acc)
        sensor_form.addRow("IMU Gyro (deg/s):", self._lbl_imu_gyro)
        sensor_form.addRow("Mag (µT):", self._lbl_imu_mag)
        sensor_form.addRow("Barometer:", self._lbl_baro)
        sensor_form.addRow("GPS:", self._lbl_gps)
        sensor_form.addRow("Ultrasonic:", self._lbl_ultra)
        sensor_form.addRow("Temp/Hum/Light:", self._lbl_env)

        # 3. HCD1 Navigation State
        nav_box = QGroupBox("HCD1 Navigation State")
        nav_form = QFormLayout(nav_box)
        self._lbl_hcd_conn = self._val_label()
        self._lbl_hcd_valid = self._val_label()
        self._lbl_hcd_src = self._val_label()
        self._lbl_hcd_dist = self._val_label()
        self._lbl_hcd_est = self._val_label()
        self._lbl_hcd_ch = self._val_label()
        nav_form.addRow("Adapter Status:", self._lbl_hcd_conn)
        nav_form.addRow("Valid Sensor Data:", self._lbl_hcd_valid)
        nav_form.addRow("Data Sources:", self._lbl_hcd_src)
        nav_form.addRow("HCD1 Distance:", self._lbl_hcd_dist)
        nav_form.addRow("Estimates:", self._lbl_hcd_est)
        nav_form.addRow("Channels:", self._lbl_hcd_ch)

        layout.addWidget(flight_box)
        layout.addWidget(sensor_box)
        layout.addWidget(nav_box)
        layout.addStretch()

    @staticmethod
    def _val_label() -> QLabel:
        lbl = QLabel("--")
        lbl.setStyleSheet("font-family: Consolas; color: #e2e8f0;")
        lbl.setWordWrap(True)
        return lbl

    def update_frame(self, frame: SimulationFrame) -> None:
        st = frame.drone_state
        px, py, pz = st.position_enu_m
        vx, vy, vz = st.velocity_enu_m_s
        ax, ay, az = st.acceleration_enu_m_s2
        r, p, y = (math.degrees(v) for v in st.orientation_rpy_rad)

        self._lbl_alt.setText(f"{pz:6.2f} m {'(GROUND)' if st.on_ground else '(AIRBORNE)'}")
        self._lbl_pos.setText(f"({px:+.2f}, {py:+.2f}, {pz:+.2f}) m")
        self._lbl_vel.setText(f"({vx:+.2f}, {vy:+.2f}, {vz:+.2f})")
        self._lbl_acc.setText(f"({ax:+.2f}, {ay:+.2f}, {az:+.2f})")
        self._lbl_rpy.setText(f"R {r:+.1f}° | P {p:+.1f}° | Y {y:+.1f}°")
        self._lbl_bat.setText(
            f"{st.battery.remaining_percent:.1f}% | {st.battery.voltage_v:.2f} V | {st.battery.current_a:.1f} A"
        )

        s = frame.sensors
        ia = s.imu.accel_m_s2
        ig = s.imu.gyro_dps
        im = s.imu.mag_ut
        self._lbl_imu_acc.setText(f"({ia[0]:+.2f}, {ia[1]:+.2f}, {ia[2]:+.2f})")
        self._lbl_imu_gyro.setText(f"({ig[0]:+.1f}, {ig[1]:+.1f}, {ig[2]:+.1f})")
        self._lbl_imu_mag.setText(f"({im[0]:+.1f}, {im[1]:+.1f}, {im[2]:+.1f})")
        self._lbl_baro.setText(f"{s.barometer.pressure_hpa:.2f} hPa | {s.barometer.altitude_m:.2f} m")
        self._lbl_gps.setText(
            f"{s.gps.latitude_deg:.5f}°, {s.gps.longitude_deg:.5f}° ({s.gps.satellites} sats)"
            if s.gps is not None
            else "Unavailable (simulated outage)"
        )
        self._lbl_ultra.setText(
            f"{s.ultrasonic_distance_cm:.1f} cm" if s.ultrasonic_distance_cm is not None else "Out of range (>400 cm)"
        )
        self._lbl_env.setText(
            f"{s.barometer.temperature_c:.1f}°C | {s.humidity_percent:.1f}% | {s.light_level:.0f} lx"
        )

        res = frame.hcd1_result
        if res is None:
            self._lbl_hcd_conn.setText("Demo Mode (HCD1 not attached)")
            self._lbl_hcd_valid.setText("--")
            self._lbl_hcd_src.setText("--")
            self._lbl_hcd_dist.setText("--")
            self._lbl_hcd_est.setText("--")
            self._lbl_hcd_ch.setText("--")
        elif res.error:
            self._lbl_hcd_conn.setText(f"ERROR: {res.error}")
        else:
            self._lbl_hcd_conn.setText("CONNECTED (Subprocess IPC)")
            self._lbl_hcd_valid.setText("YES" if res.has_valid_sensor_data else "NO")
            self._lbl_hcd_src.setText(", ".join(res.data_sources) or "none")
            self._lbl_hcd_dist.setText(
                f"{res.distance_cm:.1f} cm" if res.distance_cm is not None else "None"
            )
            est_parts = [
                f"{k}: {v.get('status', '?')}" for k, v in res.estimates.items()
            ]
            self._lbl_hcd_est.setText(" | ".join(est_parts))
            ch_parts = [f"{k}={v}" for k, v in res.channel_statuses.items()]
            self._lbl_hcd_ch.setText(", ".join(ch_parts))
