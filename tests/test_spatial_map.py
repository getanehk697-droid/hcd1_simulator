"""Tests for sparse occupancy evidence and persistent object records."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from vision.spatial_map import (
    CellState,
    MapObjectObservation,
    MappedObjectStatus,
    RangeRay,
    SpatialMap,
)


def _timestamp(seconds: int = 0) -> datetime:
    return datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=seconds)


def _observation(
    timestamp: datetime,
    position: tuple[float, float, float] = (2.0, 0.0, 0.0),
    track_id: int = 1,
) -> MapObjectObservation:
    return MapObjectObservation(
        track_id=track_id,
        category="obstacle",
        timestamp=timestamp,
        position_enu_m=position,
        position_uncertainty_m=0.2,
        confidence=0.9,
        identity_confidence=0.6,
        is_simulated=True,
    )


def test_range_evidence_distinguishes_free_occupied_and_unknown() -> None:
    spatial_map = SpatialMap(voxel_size_m=0.5)
    ray = RangeRay(
        origin_enu_m=(0.0, 0.0, 0.0),
        endpoint_enu_m=(3.0, 0.0, 0.0),
        confidence=0.8,
        is_simulated=True,
    )

    snapshot = spatial_map.update(_timestamp(), range_rays=(ray,), is_simulated=True)

    assert spatial_map.state_at((1.0, 0.0, 0.0)) is CellState.OBSERVED_FREE
    assert spatial_map.state_at((3.0, 0.0, 0.0)) is CellState.OCCUPIED
    assert spatial_map.state_at((0.0, 10.0, 0.0)) is CellState.UNKNOWN
    assert snapshot.observed_free_cell_count > 0
    assert snapshot.occupied_cell_count == 1


def test_missing_observation_does_not_clear_occupied_cell_or_infer_free_space() -> None:
    spatial_map = SpatialMap(voxel_size_m=0.5)
    endpoint = (2.0, 0.0, 0.0)
    ray = RangeRay((0.0, 0.0, 0.0), endpoint, 0.9, True)
    spatial_map.update(_timestamp(), range_rays=(ray,), is_simulated=True)

    snapshot = spatial_map.update(_timestamp(1), is_simulated=True)

    assert spatial_map.state_at(endpoint) is CellState.OCCUPIED
    assert spatial_map.state_at((0.0, 5.0, 0.0)) is CellState.UNKNOWN
    assert snapshot.occupied_cell_count == 1


def test_low_confidence_range_does_not_create_free_or_occupied_cells() -> None:
    spatial_map = SpatialMap(minimum_ray_confidence=0.5)
    ray = RangeRay((0.0, 0.0, 0.0), (3.0, 0.0, 0.0), 0.49, True)

    snapshot = spatial_map.update(_timestamp(), range_rays=(ray,), is_simulated=True)

    assert snapshot.cells == ()
    assert spatial_map.state_at((1.0, 0.0, 0.0)) is CellState.UNKNOWN
    assert spatial_map.state_at((3.0, 0.0, 0.0)) is CellState.UNKNOWN


def test_object_record_persists_with_timestamps_and_movement_estimate() -> None:
    spatial_map = SpatialMap()
    spatial_map.update(
        _timestamp(),
        observations=(_observation(_timestamp(), (1.0, 0.0, 0.0)),),
        is_simulated=True,
    )
    snapshot = spatial_map.update(
        _timestamp(1),
        observations=(_observation(_timestamp(1), (2.0, 0.0, 0.0)),),
        is_simulated=True,
    )

    record = snapshot.objects[0]
    assert record.first_detected_at == _timestamp()
    assert record.last_observed_at == _timestamp(1)
    assert record.observation_count == 2
    assert record.velocity_enu_m_s == pytest.approx((1.0, 0.0, 0.0))
    assert record.position_uncertainty_m is not None
    assert 0.0 < record.position_uncertainty_m < 0.2
    assert record.dimensions_m is None


def test_object_becomes_temporarily_missing_without_being_deleted() -> None:
    spatial_map = SpatialMap(stale_after_misses=3)
    spatial_map.update(
        _timestamp(),
        observations=(_observation(_timestamp()),),
        is_simulated=True,
    )

    snapshot = spatial_map.update(_timestamp(1), is_simulated=True)

    assert snapshot.objects[0].status is MappedObjectStatus.TEMPORARILY_MISSING
    assert snapshot.objects[0].missed_observations == 1
    assert snapshot.objects[0].last_observed_at == _timestamp()


def test_spatial_map_rejects_bad_time_and_observation_values() -> None:
    spatial_map = SpatialMap()
    spatial_map.update(_timestamp(1), is_simulated=True)
    with pytest.raises(ValueError, match="backwards"):
        spatial_map.update(_timestamp(), is_simulated=True)

    with pytest.raises(ValueError, match="invalid values"):
        spatial_map.update(
            _timestamp(2),
            observations=(
                MapObjectObservation(
                    track_id=0,
                    category="",
                    timestamp=_timestamp(2),
                    position_enu_m=(float("nan"), 0.0, 0.0),
                    position_uncertainty_m=-1.0,
                    confidence=1.2,
                    identity_confidence=0.0,
                    is_simulated=True,
                ),
            ),
            is_simulated=True,
        )


def test_spatial_map_rejects_duplicate_track_ids_atomically() -> None:
    spatial_map = SpatialMap()
    observations = (
        _observation(_timestamp(), track_id=1),
        _observation(_timestamp(), (3.0, 0.0, 0.0), track_id=1),
    )

    with pytest.raises(ValueError, match="duplicate track IDs"):
        spatial_map.update(
            _timestamp(),
            observations=observations,
            is_simulated=True,
        )

    with pytest.raises(RuntimeError, match="has not received an update"):
        spatial_map.snapshot()


def test_map_capacity_is_bounded_and_reports_evictions() -> None:
    spatial_map = SpatialMap(voxel_size_m=0.1, max_cells=2)
    rays = (
        RangeRay((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.9, True),
        RangeRay((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.9, True),
        RangeRay((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.9, True),
    )

    snapshot = spatial_map.update(_timestamp(), range_rays=rays, is_simulated=True)

    assert len(snapshot.cells) <= 2
    assert snapshot.dropped_cell_count > 0


def test_object_capacity_drops_are_reported() -> None:
    spatial_map = SpatialMap(max_objects=1)
    spatial_map.update(
        _timestamp(),
        observations=(_observation(_timestamp(), track_id=1),),
        is_simulated=True,
    )

    snapshot = spatial_map.update(
        _timestamp(1),
        observations=(_observation(_timestamp(1), track_id=2),),
        is_simulated=True,
    )

    assert len(snapshot.objects) == 1
    assert snapshot.objects[0].track_id == 1
    assert snapshot.dropped_object_count == 1
