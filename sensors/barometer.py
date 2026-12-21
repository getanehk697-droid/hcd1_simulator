"""Simulated barometer sensor (pressure, barometric altitude, temperature)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime

from simulator.drone_model import DroneState
from simulator.environment import EnvironmentSample


@dataclass(frozen=True)
class BarometerConfig:
    """Noise parameters for the simulated barometer."""

    pressure_noise_std_hpa: float = 0.08
    temperature_noise_std_c: float = 0.08
    sea_level_pressure_hpa: float = 1013.25
    random_seed: int | None = 2026


@dataclass(frozen=True)
class BarometerReading:
    """Timestamped simulated barometer measurement."""

    timestamp: datetime
    pressure_hpa: float
    altitude_m: float
    temperature_c: float
    is_simulated: bool = True


class SimulatedBarometer:
    """Generates barometric pressure, derived altitude, and temperature."""

    def __init__(self, config: BarometerConfig | None = None) -> None:
        self.config = config or BarometerConfig()
        self._rng = random.Random(self.config.random_seed)

    def reset(self) -> None:
        self._rng = random.Random(self.config.random_seed)

    def sample(
        self,
        state: DroneState,
        env: EnvironmentSample,
        timestamp: datetime,
    ) -> BarometerReading:
        pressure = env.pressure_hpa + self._rng.gauss(0.0, self.config.pressure_noise_std_hpa)
        pressure = max(100.0, pressure)
        # International barometric formula inverse
        altitude_m = 44330.0 * (1.0 - math.pow(pressure / self.config.sea_level_pressure_hpa, 0.190294957))
        temp_c = env.temperature_c + self._rng.gauss(0.0, self.config.temperature_noise_std_c)
        return BarometerReading(
            timestamp=timestamp,
            pressure_hpa=pressure,
            altitude_m=altitude_m,
            temperature_c=temp_c,
            is_simulated=True,
        )
