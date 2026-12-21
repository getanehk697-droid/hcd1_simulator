"""Repeatable tests for the expanded synthetic Awareness Arena validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SIM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM_ROOT))

from benchmarks.awareness_benchmark import run_scenario_validation
from mission.arena import AwarenessArena


def test_arena_has_explicit_motion_noise_occlusion_and_geometry_scenarios() -> None:
    scenarios = set(AwarenessArena.list_scenarios())
    assert {
        "stationary_drone_static_objects",
        "moving_drone_static_objects",
        "stationary_drone_moving_objects",
        "moving_drone_moving_objects",
        "crossing_pair",
        "partial_occlusion",
        "camera_interruption",
        "intermittent_observations",
        "enter_leave_view",
        "distance_size_orientation",
    } <= scenarios


def test_scenario_validation_reports_independent_measurements_and_recovery() -> None:
    result = run_scenario_validation(
        "camera_interruption",
        frame_count=16,
        ideal_pose=True,
    )
    assert result["label"].startswith("synthetic")
    assert result["frames"] == 16
    assert result["valid_frames"] == 9
    assert result["tracking"]["recovery_candidates"] == 1
    assert result["tracking"]["recovered_after_camera_interruption"] == 1
    assert result["projected_dimension_error_m"]["depth_estimates_emitted"] == 0
    assert result["mapping"]["unknown_space_is_unscored_as_free"] is True
    assert result["processing_latency_ms"]["samples"] == 16
    assert result["memory"]["peak_bytes"] > 0


@pytest.mark.parametrize("scenario_name", ["distance_size_orientation", "crossing_pair"])
def test_scenario_measurements_are_repeatable(scenario_name: str) -> None:
    first = run_scenario_validation(scenario_name, frame_count=16, ideal_pose=True)
    second = run_scenario_validation(scenario_name, frame_count=16, ideal_pose=True)
    for metric in ("detection", "tracking", "mapping", "position_error_m", "distance_error_m"):
        assert first[metric] == second[metric]


def test_empty_scenario_reports_unmeasurable_metrics_as_not_applicable() -> None:
    result = run_scenario_validation("open", frame_count=16, ideal_pose=True)
    assert result["detection"]["f1"] is None
    assert result["tracking"]["identity_consistency"] is None
    assert result["mapping"]["known_space_coverage"] is None
