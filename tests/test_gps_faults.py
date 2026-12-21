"""Tests for simulated GPS missing-data / fix-outage scenarios.

These tests cover realistic GPS unavailability (NO_FIX) as an opt-in, configured
behavior. The default configuration preserves the existing always-3D_FIX behavior.
No physical hardware, motors, ESCs, or propellers are involved.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from simulator.physics import QuadcopterPhysics  # noqa: E402
from sensors.gps import GpsConfig, SimulatedGps  # noqa: E402


def _state() -> object:
    physics = QuadcopterPhysics()
    state, _ = physics.step(0.05)
    return state


def test_gps_default_is_always_3d_fix() -> None:
    """Default configuration never reports a GPS outage (behavior preserved)."""
    gps = SimulatedGps()  # default seed 2026, fix_outage_probability=0.0
    state = _state()
    for _ in range(50):
        reading = gps.sample(state, datetime.now(timezone.utc))
        assert reading.fix_type == "3D_FIX"
        assert reading.satellites == 12


def test_gps_outage_probability_zero_preserves_behavior() -> None:
    """An explicit zero outage probability is identical to the default."""
    gps = SimulatedGps(GpsConfig(fix_outage_probability=0.0, random_seed=2026))
    default = SimulatedGps(GpsConfig(random_seed=2026))
    state = _state()
    for _ in range(30):
        a = gps.sample(state, datetime.now(timezone.utc))
        b = default.sample(state, datetime.now(timezone.utc))
        assert a.fix_type == b.fix_type == "3D_FIX"
        assert a.satellites == b.satellites == 12


def test_gps_outage_probability_one_is_always_no_fix() -> None:
    """A probability of 1.0 makes every sample unavailable (NO_FIX)."""
    gps = SimulatedGps(GpsConfig(fix_outage_probability=1.0, random_seed=2026))
    state = _state()
    for _ in range(20):
        reading = gps.sample(state, datetime.now(timezone.utc))
        assert reading.fix_type == "NO_FIX"
        assert reading.satellites == 0


def test_gps_outage_is_deterministic_for_fixed_seed() -> None:
    """The same seed and probability produce the same fix-type sequence."""
    config = GpsConfig(fix_outage_probability=0.5, random_seed=1234)
    first = [SimulatedGps(config).sample(_state(), datetime.now(timezone.utc)).fix_type for _ in range(10)]
    second = [SimulatedGps(config).sample(_state(), datetime.now(timezone.utc)).fix_type for _ in range(10)]
    assert first == second
    assert "NO_FIX" in first or "3D_FIX" in first


def test_gps_reading_remains_finite_during_outage() -> None:
    """An outage marks the fix unavailable; it does not produce garbage coordinates."""
    gps = SimulatedGps(GpsConfig(fix_outage_probability=1.0, random_seed=2026))
    state = _state()
    reading = gps.sample(state, datetime.now(timezone.utc))
    assert reading.fix_type == "NO_FIX"
    assert reading.satellites == 0
    import math

    assert all(math.isfinite(value) for value in (reading.latitude_deg, reading.longitude_deg, reading.altitude_m))


def test_gps_outage_probability_must_be_in_unit_interval() -> None:
    for bad in (-0.1, 1.1, float("nan")):
        try:
            GpsConfig(fix_outage_probability=bad)  # type: ignore[arg-type]
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for fix_outage_probability={bad}")
