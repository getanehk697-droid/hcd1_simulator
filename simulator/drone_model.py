"""Quadcopter physical parameters, motor model, and battery simulation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DroneParameters:
    """Physical constants for a small development quadcopter (not hardware-validated)."""

    mass_kg: float = 1.25
    arm_length_m: float = 0.225
    ixx_kg_m2: float = 0.0142
    iyy_kg_m2: float = 0.0142
    izz_kg_m2: float = 0.0256
    thrust_coefficient: float = 1.85e-5  # N / (rad/s)^2 per motor
    torque_coefficient: float = 3.2e-7   # N*m / (rad/s)^2 per motor
    motor_time_constant_s: float = 0.05  # First-order motor lag
    max_motor_speed_rad_s: float = 900.0
    linear_drag_coeff: float = 0.35      # N / (m/s)
    angular_drag_coeff: float = 0.025    # N*m / (rad/s)
    battery_capacity_mah: float = 2200.0
    battery_nominal_voltage: float = 11.1  # 3S LiPo nominal
    battery_hover_current_a: float = 14.0


@dataclass
class BatteryState:
    """Simulated battery discharge state."""

    voltage_v: float = 12.6
    current_a: float = 0.5
    remaining_mah: float = 2200.0
    remaining_percent: float = 100.0


@dataclass
class DroneState:
    """Full 6-DOF state of the simulated drone in ENU world coordinates (Z up)."""

    sim_time_s: float = 0.0
    position_enu_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_enu_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    acceleration_enu_m_s2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)  # roll, pitch, yaw
    angular_velocity_body_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    motor_speeds_rad_s: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    motor_commands_normalized: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    on_ground: bool = True
    battery: BatteryState = field(default_factory=BatteryState)
