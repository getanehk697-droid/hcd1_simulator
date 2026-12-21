"""Unified sensor manager producing timestamped, simulated sensor bundles."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone

from sensors.barometer import BarometerConfig, BarometerReading, SimulatedBarometer
from sensors.gps import GpsConfig, GpsReading, SimulatedGps
from sensors.imu import ImuConfig, ImuReading, SimulatedImu
from simulator.drone_model import DroneState
from simulator.environment import EnvironmentSample


@dataclass(frozen=True)
class SensorBundle:
    """Complete simulated sensor snapshot at a single simulation tick."""

    timestamp: datetime
    sim_time_s: float
    imu: ImuReading
    barometer: BarometerReading
    gps: GpsReading | None
    ultrasonic_distance_cm: float | None
    humidity_percent: float
    light_level: float
    is_simulated: bool = True

    def to_dict(self) -> dict[str, object]:
        """Serialize sensor bundle to JSON-compatible dictionary."""
        ts_iso = self.timestamp.isoformat()
        return {
            "timestamp": ts_iso,
            "sim_time_s": self.sim_time_s,
            "is_simulated": self.is_simulated,
            "source": "simulated",
            "imu": {
                "timestamp": self.imu.timestamp.isoformat(),
                "accel_m_s2": list(self.imu.accel_m_s2),
                "gyro_dps": list(self.imu.gyro_dps),
                "mag_ut": list(self.imu.mag_ut),
            },
            "barometer": {
                "timestamp": self.barometer.timestamp.isoformat(),
                "pressure_hpa": self.barometer.pressure_hpa,
                "altitude_m": self.barometer.altitude_m,
                "temperature_c": self.barometer.temperature_c,
            },
            "gps": (
                {
                    "timestamp": self.gps.timestamp.isoformat(),
                    "latitude_deg": self.gps.latitude_deg,
                    "longitude_deg": self.gps.longitude_deg,
                    "altitude_m": self.gps.altitude_m,
                    "ground_speed_m_s": self.gps.ground_speed_m_s,
                    "satellites": self.gps.satellites,
                    "fix_type": self.gps.fix_type,
                }
                if self.gps is not None
                else None
            ),
            "ultrasonic_distance_cm": self.ultrasonic_distance_cm,
            "humidity_percent": self.humidity_percent,
            "light_level": self.light_level,
        }


class SensorManager:
    """Coordinates all simulated sensors and enforces consistent UTC timestamps."""

    def __init__(
        self,
        imu_config: ImuConfig | None = None,
        baro_config: BarometerConfig | None = None,
        gps_config: GpsConfig | None = None,
        random_seed: int | None = 2026,
    ) -> None:
        self.imu = SimulatedImu(imu_config)
        self.barometer = SimulatedBarometer(baro_config)
        self.gps = SimulatedGps(gps_config)
        self._seed = random_seed
        self._rng = random.Random(random_seed)

    def reset(self) -> None:
        self.imu.reset()
        self.barometer.reset()
        self.gps.reset()
        self._rng = random.Random(self._seed)

    def collect(
        self,
        state: DroneState,
        env: EnvironmentSample,
        timestamp: datetime | None = None,
    ) -> SensorBundle:
        """Sample all simulated sensors with a timezone-aware UTC timestamp."""
        now = timestamp or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        imu_reading = self.imu.sample(state, env, now)
        baro_reading = self.barometer.sample(state, env, now)
        gps_reading = self.gps.sample(state, now)

        # Downward-facing HC-SR04 ultrasonic rangefinder: 0..400 cm
        roll, pitch, _ = state.orientation_rpy_rad
        cos_tilt = max(0.2, math.cos(roll) * math.cos(pitch))
        slant_dist_cm = (state.position_enu_m[2] * 100.0) / cos_tilt
        slant_dist_cm += self._rng.gauss(0.0, 1.0)
        if 0.0 <= slant_dist_cm <= 400.0:
            ultrasonic_cm: float | None = max(0.0, min(400.0, slant_dist_cm))
        else:
            ultrasonic_cm = None

        humidity = max(0.0, min(100.0, env.humidity_percent + self._rng.gauss(0.0, 0.2)))
        light = max(0.0, min(65535.0, env.light_level + self._rng.gauss(0.0, 5.0)))

        return SensorBundle(
            timestamp=now,
            sim_time_s=state.sim_time_s,
            imu=imu_reading,
            barometer=baro_reading,
            gps=gps_reading,
            ultrasonic_distance_cm=ultrasonic_cm,
            humidity_percent=humidity,
            light_level=light,
            is_simulated=True,
        )
