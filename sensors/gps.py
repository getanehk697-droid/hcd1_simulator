"""Simulated GPS receiver (latitude, longitude, altitude, ground speed)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime

from simulator.drone_model import DroneState


@dataclass(frozen=True)
class GpsConfig:
    """Reference origin and noise parameters for the simulated GPS."""

    origin_latitude_deg: float = 37.7749
    origin_longitude_deg: float = -122.4194
    origin_altitude_m: float = 10.0
    horizontal_noise_std_m: float = 0.6
    vertical_noise_std_m: float = 1.0
    satellites_visible: int = 12
    # Probability that any single sample reports NO_FIX (GPS outage / unavailable).
    # Zero preserves the existing always-3D_FIX behavior. Values are per-sample and
    # independent; a non-zero value makes simulated GPS intermittently unavailable.
    fix_outage_probability: float = 0.0
    random_seed: int | None = 2026

    def __post_init__(self) -> None:
        if not math.isfinite(self.origin_latitude_deg) or not -90.0 <= self.origin_latitude_deg <= 90.0:
            raise ValueError("origin_latitude_deg must be finite and in [-90, 90].")
        if not math.isfinite(self.origin_longitude_deg) or not -180.0 <= self.origin_longitude_deg <= 180.0:
            raise ValueError("origin_longitude_deg must be finite and in [-180, 180].")
        if not math.isfinite(self.origin_altitude_m):
            raise ValueError("origin_altitude_m must be finite.")
        if not math.isfinite(self.horizontal_noise_std_m) or self.horizontal_noise_std_m < 0.0:
            raise ValueError("horizontal_noise_std_m must be finite and non-negative.")
        if not math.isfinite(self.vertical_noise_std_m) or self.vertical_noise_std_m < 0.0:
            raise ValueError("vertical_noise_std_m must be finite and non-negative.")
        if not isinstance(self.satellites_visible, int) or self.satellites_visible < 0:
            raise ValueError("satellites_visible must be a non-negative integer.")
        if (
            not math.isfinite(self.fix_outage_probability)
            or not 0.0 <= self.fix_outage_probability <= 1.0
        ):
            raise ValueError("fix_outage_probability must be in [0, 1].")


@dataclass(frozen=True)
class GpsReading:
    """Timestamped simulated GPS measurement."""

    timestamp: datetime
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    ground_speed_m_s: float
    satellites: int
    fix_type: str
    is_simulated: bool = True


class SimulatedGps:
    """Converts ENU local coordinates into noisy WGS84-like GPS coordinates."""

    _EARTH_RADIUS_M = 6378137.0

    def __init__(self, config: GpsConfig | None = None) -> None:
        self.config = config or GpsConfig()
        self._rng = random.Random(self.config.random_seed)

    def reset(self) -> None:
        self._rng = random.Random(self.config.random_seed)

    def sample(self, state: DroneState, timestamp: datetime) -> GpsReading:
        east_m, north_m, up_m = state.position_enu_m
        east_noisy = east_m + self._rng.gauss(0.0, self.config.horizontal_noise_std_m)
        north_noisy = north_m + self._rng.gauss(0.0, self.config.horizontal_noise_std_m)
        up_noisy = up_m + self._rng.gauss(0.0, self.config.vertical_noise_std_m)

        lat_rad = math.radians(self.config.origin_latitude_deg)
        d_lat = (north_noisy / self._EARTH_RADIUS_M) * (180.0 / math.pi)
        d_lon = (east_noisy / (self._EARTH_RADIUS_M * max(0.1, math.cos(lat_rad)))) * (180.0 / math.pi)

        vx, vy, _ = state.velocity_enu_m_s
        ground_speed = math.hypot(vx, vy)

        fix_type = "3D_FIX"
        satellites = self.config.satellites_visible
        if self.config.fix_outage_probability > 0.0:
            if self._rng.random() < self.config.fix_outage_probability:
                fix_type = "NO_FIX"
                satellites = 0

        return GpsReading(
            timestamp=timestamp,
            latitude_deg=self.config.origin_latitude_deg + d_lat,
            longitude_deg=self.config.origin_longitude_deg + d_lon,
            altitude_m=self.config.origin_altitude_m + up_noisy,
            ground_speed_m_s=ground_speed,
            satellites=satellites,
            fix_type=fix_type,
            is_simulated=True,
        )
