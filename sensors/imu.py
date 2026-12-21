"""Simulated 9-DOF IMU: accelerometer, gyroscope, and magnetometer."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime

from simulator.drone_model import DroneState
from simulator.environment import EnvironmentSample
from simulator.physics import mat_t_vec_mul, rotation_matrix_body_to_world


@dataclass(frozen=True)
class ImuConfig:
    """Noise and bias parameters for the simulated IMU."""

    accel_noise_std_m_s2: float = 0.03
    gyro_noise_std_dps: float = 0.35
    mag_noise_std_ut: float = 0.45
    accel_bias_m_s2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyro_bias_dps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Earth magnetic field in ENU (microtesla): ~21 uT North, ~-42 uT Down (+Z is Up -> -42)
    earth_mag_enu_ut: tuple[float, float, float] = (0.0, 21.0, -42.0)
    random_seed: int | None = 2026


@dataclass(frozen=True)
class ImuReading:
    """Timestamped simulated IMU measurements."""

    timestamp: datetime
    accel_m_s2: tuple[float, float, float]
    gyro_dps: tuple[float, float, float]
    mag_ut: tuple[float, float, float]
    is_simulated: bool = True


class SimulatedImu:
    """Generates body-frame accelerometer, gyroscope, and magnetometer data."""

    def __init__(self, config: ImuConfig | None = None) -> None:
        self.config = config or ImuConfig()
        self._rng = random.Random(self.config.random_seed)

    def reset(self) -> None:
        self._rng = random.Random(self.config.random_seed)

    def sample(
        self,
        state: DroneState,
        env: EnvironmentSample,
        timestamp: datetime,
    ) -> ImuReading:
        roll, pitch, yaw = state.orientation_rpy_rad
        rot_bw = rotation_matrix_body_to_world(roll, pitch, yaw)

        # Specific force in ENU: a_world - g_world, where g_world = (0, 0, -g)
        ax_w, ay_w, az_w = state.acceleration_enu_m_s2
        spec_force_world = (ax_w, ay_w, az_w + env.gravity_m_s2)
        ax_b, ay_b, az_b = mat_t_vec_mul(rot_bw, spec_force_world)

        accel = (
            ax_b + self.config.accel_bias_m_s2[0] + self._rng.gauss(0.0, self.config.accel_noise_std_m_s2),
            ay_b + self.config.accel_bias_m_s2[1] + self._rng.gauss(0.0, self.config.accel_noise_std_m_s2),
            az_b + self.config.accel_bias_m_s2[2] + self._rng.gauss(0.0, self.config.accel_noise_std_m_s2),
        )

        # Body angular velocity in deg/s
        rad_to_deg = 180.0 / math.pi
        p, q, r = state.angular_velocity_body_rad_s
        gyro = (
            p * rad_to_deg + self.config.gyro_bias_dps[0] + self._rng.gauss(0.0, self.config.gyro_noise_std_dps),
            q * rad_to_deg + self.config.gyro_bias_dps[1] + self._rng.gauss(0.0, self.config.gyro_noise_std_dps),
            r * rad_to_deg + self.config.gyro_bias_dps[2] + self._rng.gauss(0.0, self.config.gyro_noise_std_dps),
        )

        # Magnetometer in body frame (uT)
        mx_b, my_b, mz_b = mat_t_vec_mul(rot_bw, self.config.earth_mag_enu_ut)
        mag = (
            mx_b + self._rng.gauss(0.0, self.config.mag_noise_std_ut),
            my_b + self._rng.gauss(0.0, self.config.mag_noise_std_ut),
            mz_b + self._rng.gauss(0.0, self.config.mag_noise_std_ut),
        )

        return ImuReading(
            timestamp=timestamp,
            accel_m_s2=accel,
            gyro_dps=gyro,
            mag_ut=mag,
            is_simulated=True,
        )
