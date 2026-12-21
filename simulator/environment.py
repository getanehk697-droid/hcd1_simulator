"""Simulated environment model: gravity, atmosphere, wind, and disturbances."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class VirtualObstacle:
    """Cylindrical virtual obstacle in ENU world coordinates."""

    center_xy_m: tuple[float, float]
    radius_m: float
    height_m: float = 10.0
    name: str = "obstacle"


@dataclass
class EnvironmentConfig:
    """Configurable physical environment parameters."""

    gravity_m_s2: float = 9.80665
    sea_level_pressure_hpa: float = 1013.25
    ambient_temperature_c: float = 22.0
    ambient_humidity_percent: float = 45.0
    ambient_light_level: float = 300.0
    air_density_kg_m3: float = 1.225
    wind_velocity_enu: tuple[float, float, float] = (0.0, 0.0, 0.0)
    turbulence_intensity: float = 0.0
    random_seed: int | None = 2026
    obstacles: list[VirtualObstacle] = field(default_factory=list)


@dataclass(frozen=True)
class EnvironmentSample:
    """Instantaneous environmental conditions at a given altitude and time."""

    gravity_m_s2: float
    air_density_kg_m3: float
    pressure_hpa: float
    temperature_c: float
    humidity_percent: float
    light_level: float
    wind_velocity_enu: tuple[float, float, float]


class Environment:
    """Models gravity, barometric atmosphere, and wind disturbances."""

    def __init__(self, config: EnvironmentConfig | None = None) -> None:
        self.config = config or EnvironmentConfig()
        self._rng = random.Random(self.config.random_seed)

    def reset(self) -> None:
        """Reset random disturbance generator to initial seed."""
        self._rng = random.Random(self.config.random_seed)

    def sample(self, altitude_m: float, sim_time_s: float) -> EnvironmentSample:
        """Return environmental conditions at altitude_m (ENU +Z up) and sim_time_s."""
        alt = max(0.0, altitude_m)
        # Standard tropospheric temperature lapse (~0.0065 C/m)
        temp_c = self.config.ambient_temperature_c - 0.0065 * alt
        temp_k = max(200.0, temp_c + 273.15)
        base_k = max(200.0, self.config.ambient_temperature_c + 273.15)

        # Barometric formula approximation
        pressure_hpa = self.config.sea_level_pressure_hpa * math.exp(
            -self.config.gravity_m_s2 * 0.0289644 * alt / (8.3144598 * base_k)
        )
        air_density = self.config.air_density_kg_m3 * (
            pressure_hpa / self.config.sea_level_pressure_hpa
        ) * (base_k / temp_k)

        # Smooth gust + optional random turbulence
        wx, wy, wz = self.config.wind_velocity_enu
        if self.config.turbulence_intensity > 0.0:
            turb = self.config.turbulence_intensity
            wx += turb * (0.6 * math.sin(0.7 * sim_time_s) + self._rng.gauss(0.0, 0.4))
            wy += turb * (0.6 * math.cos(0.5 * sim_time_s) + self._rng.gauss(0.0, 0.4))
            wz += turb * 0.25 * self._rng.gauss(0.0, 0.3)

        return EnvironmentSample(
            gravity_m_s2=self.config.gravity_m_s2,
            air_density_kg_m3=air_density,
            pressure_hpa=pressure_hpa,
            temperature_c=temp_c,
            humidity_percent=self.config.ambient_humidity_percent,
            light_level=self.config.ambient_light_level,
            wind_velocity_enu=(wx, wy, wz),
        )
