"""Repeatable synthetic benchmark for perception, mapping, recovery, and cost."""

from __future__ import annotations

import json
import math
import statistics
import sys
import tracemalloc
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SIMULATOR_ROOT.parent
sys.path.insert(0, str(SIMULATOR_ROOT))
sys.path.append(str(PROJECT_ROOT))

from mission.arena import ArenaScenario, AwarenessArena  # noqa: E402
from sensors.camera import CameraConfig, CameraFrame, GroundTruthBox, SceneObject, SimulatedCamera  # noqa: E402
from sensors.gps import GpsConfig  # noqa: E402
from sensors.imu import ImuConfig  # noqa: E402
from sensors.sensor_manager import SensorManager  # noqa: E402
from simulator.drone_model import DroneState  # noqa: E402
from simulator.environment import EnvironmentSample  # noqa: E402
from simulator.simulation_engine import SimulationEngine  # noqa: E402
from vision.awareness import AwarenessSnapshot, EnvironmentalAwareness, PerceivedObject  # noqa: E402
from vision.camera_input import CameraFrameInput  # noqa: E402
from vision.detector import RawDetection  # noqa: E402
from vision.spatial_map import RangeRay, SpatialMap  # noqa: E402
from vision.tracker import ObjectTracker, _iou  # noqa: E402


def _match_objects(
    awareness: AwarenessSnapshot,
    ground_truth_boxes: list[GroundTruthBox],
) -> list[tuple[PerceivedObject, GroundTruthBox]]:
    matched: set[int] = set()
    result: list[tuple[PerceivedObject, GroundTruthBox]] = []
    for perceived in awareness.objects:
        candidates = [
            (_iou(perceived.bbox_xyxy, box.bbox_xyxy), index, box)
            for index, box in enumerate(ground_truth_boxes)
            if index not in matched
        ]
        if not candidates:
            continue
        overlap, index, box = max(candidates, key=lambda item: item[0])
        if overlap >= 0.35:
            matched.add(index)
            result.append((perceived, box))
    return result


def _expected_map_keys(
    frame: CameraFrame,
    state: DroneState,
    voxel_size_m: float,
) -> tuple[set[tuple[int, int, int]], set[tuple[int, int, int]]]:
    depth = frame.depth_m
    if depth is None:
        return set(), set()
    focal = (frame.image_rgb.shape[1] * 0.5) / math.tan(
        math.radians(frame.fov_deg * 0.5)
    )
    expected_free: set[tuple[int, int, int]] = set()
    expected_occupied: set[tuple[int, int, int]] = set()
    evaluator = SpatialMap(voxel_size_m=voxel_size_m)
    for y in range(0, frame.image_rgb.shape[0], 8):
        for x in range(0, frame.image_rgb.shape[1], 8):
            distance = float(depth[y, x])
            if not math.isfinite(distance):
                continue
            body_point = EnvironmentalAwareness._camera_ray_body_m(
                x,
                y,
                frame.image_rgb.shape[1],
                frame.image_rgb.shape[0],
                focal,
                distance,
            )
            world_offset = EnvironmentalAwareness._rotate_body_to_world(
                body_point,
                state.orientation_rpy_rad,
            )
            endpoint = tuple(
                state.position_enu_m[index] + world_offset[index]
                for index in range(3)
            )
            free_keys, endpoint_key = evaluator._trace_ray(
                RangeRay(state.position_enu_m, endpoint, 1.0, True)
            )
            expected_free.update(free_keys)
            expected_occupied.add(endpoint_key)
    return expected_free.difference(expected_occupied), expected_occupied


def _process_synthetic_observation(
    engine: SimulationEngine,
    camera: SimulatedCamera,
    awareness: EnvironmentalAwareness,
    state: DroneState,
    environment: EnvironmentSample,
    timestamp: datetime,
    *,
    gps_outage: bool = False,
) -> tuple[CameraFrame, AwarenessSnapshot]:
    frame = camera.capture(state, timestamp)
    sensors = engine.sensor_manager.collect(state, environment, timestamp)
    if gps_outage:
        sensors = replace(sensors, gps=None)
    estimated_position = (
        engine._gps_position_to_enu(sensors.gps)
        if sensors.gps is not None
        else None
    )
    orientation = engine._estimated_orientation_from_imu(sensors)
    orientation_uncertainty = engine._estimated_orientation_uncertainty_rad(sensors)
    gps_config = engine.sensor_manager.gps.config
    position_uncertainty = (
        math.sqrt(
            2.0 * gps_config.horizontal_noise_std_m**2
            + gps_config.vertical_noise_std_m**2
        )
        if sensors.gps is not None
        else None
    )
    camera_input = CameraFrameInput(
        frame_id=frame.frame_id,
        timestamp=frame.timestamp,
        image_rgb=frame.image_rgb,
        fov_deg=frame.fov_deg,
        is_simulated=frame.is_simulated,
        valid=frame.valid,
        depth_m=frame.depth_m,
        depth_noise_std_m=frame.depth_noise_std_m,
    )
    snapshot = awareness.process_frame(
        camera_input,
        drone_pos_enu_m=estimated_position,
        drone_yaw_rad=orientation[2] if orientation is not None else None,
        drone_orientation_rpy_rad=orientation,
        position_uncertainty_m=position_uncertainty,
        orientation_uncertainty_rad=orientation_uncertainty,
    )
    return frame, snapshot


def _crossing_tracker_benchmark(start: datetime) -> dict[str, Any]:
    tracker = ObjectTracker(min_hits_to_confirm=1)
    identities: dict[str, int] = {}
    correct = 0
    observations = 0
    recovery: dict[str, int] = {}
    frames = (
        (("left", 10), ("right", 80)),
        (("left", 30), ("right", 60)),
        (("right", 40), ("left", 50)),
        (),
        (("right", 20), ("left", 70)),
    )
    for frame_index, objects in enumerate(frames):
        timestamp = start + timedelta(milliseconds=100 * frame_index)
        detections = [
            RawDetection(
                bbox_xyxy=(left, 20, left + 9, 29),
                category="moving_object",
                confidence=0.9,
                area_px=100,
                mean_rgb=(0.0, 0.0, 1.0),
                timestamp=timestamp,
            )
            for _, left in objects
        ]
        tracks = tracker.update(detections, timestamp)
        for object_id, left in objects:
            track = next(
                (
                    candidate
                    for candidate in tracks
                    if candidate.bbox_xyxy[0] == left
                    and candidate.tracking_status != "lost"
                ),
                None,
            )
            if track is None:
                continue
            observations += 1
            expected_track = identities.setdefault(object_id, track.track_id)
            if expected_track == track.track_id:
                correct += 1
            if frame_index == len(frames) - 1:
                recovery[object_id] = track.track_id
    return {
        "observations": observations,
        "identity_consistency": correct / max(1, observations),
        "objects_recovered_after_crossing_and_miss": sum(
            identities.get(object_id) == track_id
            for object_id, track_id in recovery.items()
        ),
        "recovery_candidates": len(identities),
        "conditions": "two same-category objects cross, one empty frame, then reappear",
    }


def run_benchmark(
    frame_count: int = 40,
    *,
    ideal_pose: bool = False,
) -> dict[str, Any]:
    """Run a deterministic benchmark using synthetic camera/IMU/GPS observations."""
    if frame_count < 16:
        raise ValueError("frame_count must be at least 16 to include recovery testing.")

    camera = SimulatedCamera(
        CameraConfig(
            noise_std=0.0,
            depth_noise_std_m=0.0,
            depth_dropout_probability=0.0,
            random_seed=2026,
        )
    )
    sensor_manager = None
    if ideal_pose:
        sensor_manager = SensorManager(
            imu_config=ImuConfig(
                accel_noise_std_m_s2=0.0,
                gyro_noise_std_dps=0.0,
                mag_noise_std_ut=0.0,
                random_seed=2026,
            ),
            gps_config=GpsConfig(
                horizontal_noise_std_m=0.0,
                vertical_noise_std_m=0.0,
                random_seed=2026,
            ),
            random_seed=2026,
        )
    engine = SimulationEngine(camera=camera, sensor_manager=sensor_manager)
    state = DroneState(
        position_enu_m=(0.0, 0.0, 1.8),
        orientation_rpy_rad=(0.0, 0.0, 0.0),
    )
    environment = engine.physics.environment.sample(1.8, 0.0)
    awareness = EnvironmentalAwareness()
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    processing_ms: list[float] = []
    position_errors_m: list[float] = []
    identity_assignments: dict[str, int] = {}
    identity_observations = 0
    identity_correct = 0
    continuity_observations = 0
    continuity_correct = 0
    previous_tracks: dict[str, int] = {}
    pre_interrupt_tracks: dict[str, int] = {}
    recovered_tracks: dict[str, int] = {}
    projected_width_errors_m: list[float] = []
    projected_height_errors_m: list[float] = []
    projected_dimension_estimate_count = 0
    detection_true_positive = 0
    detection_false_positive = 0
    detection_false_negative = 0
    expected_free: set[tuple[int, int, int]] = set()
    expected_occupied: set[tuple[int, int, int]] = set()
    for index in range(frame_count):
        if index == 12:
            pre_interrupt_tracks = dict(previous_tracks)
            camera.config.enabled = False
        elif index == 15:
            camera.config.enabled = True
        timestamp = start + timedelta(milliseconds=50 * index)
        frame, snapshot = _process_synthetic_observation(
            engine,
            camera,
            awareness,
            state,
            environment,
            timestamp,
        )
        processing_ms.append(snapshot.processing_latency_ms)

        if not frame.valid:
            continue
        ground_truth_boxes = camera.compute_ground_truth_boxes(state)
        matched = _match_objects(snapshot, ground_truth_boxes)
        detection_true_positive += len(matched)
        detection_false_positive += len(snapshot.objects) - len(matched)
        detection_false_negative += len(ground_truth_boxes) - len(matched)
        object_by_id = {obj.object_id: obj for obj in camera.scene_objects}
        current_tracks: dict[str, int] = {}
        for perceived, truth in matched:
            identity_observations += 1
            current_tracks[truth.object_id] = perceived.object_id
            expected_track = identity_assignments.setdefault(
                truth.object_id,
                perceived.object_id,
            )
            if expected_track == perceived.object_id:
                identity_correct += 1
            if truth.object_id in previous_tracks:
                continuity_observations += 1
                if previous_tracks[truth.object_id] == perceived.object_id:
                    continuity_correct += 1
            if truth.object_id in pre_interrupt_tracks:
                recovered_tracks[truth.object_id] = perceived.object_id
            estimated = perceived.estimated_enu_m
            if estimated is not None:
                true_position = object_by_id[truth.object_id].center_enu_m
                position_errors_m.append(math.dist(estimated, true_position))
            dimensions = perceived.projected_dimensions
            if dimensions is not None:
                focal_px = (frame.image_rgb.shape[1] * 0.5) / math.tan(
                    math.radians(frame.fov_deg * 0.5)
                )
                expected_width = (
                    (truth.bbox_xyxy[2] - truth.bbox_xyxy[0] + 1)
                    * truth.range_m
                    / focal_px
                )
                expected_height = (
                    (truth.bbox_xyxy[3] - truth.bbox_xyxy[1] + 1)
                    * truth.range_m
                    / focal_px
                )
                if dimensions.width_m is not None:
                    projected_width_errors_m.append(
                        abs(dimensions.width_m - expected_width)
                    )
                if dimensions.height_m is not None:
                    projected_height_errors_m.append(
                        abs(dimensions.height_m - expected_height)
                    )
                projected_dimension_estimate_count += 1
        previous_tracks = current_tracks

        free_keys, occupied_keys = _expected_map_keys(
            frame,
            state,
            awareness.spatial_map.voxel_size_m,
        )
        expected_free.update(free_keys)
        expected_occupied.update(occupied_keys)

    final_map = awareness.spatial_map.snapshot()
    predicted = {cell.key: cell.state.value for cell in final_map.cells}
    expected_states = {
        **{key: "observed_free" for key in expected_free},
        **{key: "occupied" for key in expected_occupied},
    }
    known_truth_count = len(expected_states)
    evaluation_keys = set(expected_states).union(predicted)
    correct_cells = sum(
        predicted.get(key, "unknown") == expected_states.get(key, "unknown")
        for key in evaluation_keys
    )
    occupied_true_positive = sum(
        predicted.get(key) == "occupied" for key in expected_occupied
    )
    occupied_false_positive = sum(
        state_name == "occupied" and key not in expected_occupied
        for key, state_name in predicted.items()
    )
    occupied_false_negative = len(expected_occupied) - occupied_true_positive
    occupied_precision = occupied_true_positive / max(
        1,
        occupied_true_positive + occupied_false_positive,
    )
    occupied_recall = occupied_true_positive / max(
        1,
        occupied_true_positive + occupied_false_negative,
    )
    detection_precision = detection_true_positive / max(
        1,
        detection_true_positive + detection_false_positive,
    )
    detection_recall = detection_true_positive / max(
        1,
        detection_true_positive + detection_false_negative,
    )
    detection_f1 = (
        2.0 * detection_precision * detection_recall
        / max(1e-12, detection_precision + detection_recall)
    )
    sorted_latency = sorted(processing_ms)
    percentile_95 = sorted_latency[min(
        len(sorted_latency) - 1,
        math.ceil(0.95 * len(sorted_latency)) - 1,
    )]

    camera.reset()
    engine.sensor_manager.reset()
    awareness.reset()
    tracemalloc.start()
    for index in range(frame_count):
        camera.config.enabled = not 12 <= index < 15
        timestamp = start + timedelta(milliseconds=50 * index)
        _process_synthetic_observation(
            engine,
            camera,
            awareness,
            state,
            environment,
            timestamp,
        )
    _, peak_memory_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "label": "synthetic software benchmark; not physical performance",
        "pose_case": "ideal_zero_noise_simulated_sensors" if ideal_pose else "nominal_simulated_sensor_noise",
        "frames": frame_count,
        "camera_interruptions": 3,
        "valid_frames": frame_count - 3,
        "position_estimation": {
            "samples": len(position_errors_m),
            "mean_error_m": (
                statistics.fmean(position_errors_m) if position_errors_m else None
            ),
            "max_error_m": max(position_errors_m) if position_errors_m else None,
        },
        "detection": {
            "true_positive": detection_true_positive,
            "false_positive": detection_false_positive,
            "false_negative": detection_false_negative,
            "precision": detection_precision,
            "recall": detection_recall,
            "f1": detection_f1,
            "iou_threshold": 0.35,
        },
        "dimensions": {
            "full_3d_estimates_emitted": 0,
            "projected_extent_estimates_emitted": projected_dimension_estimate_count,
            "projected_width_mean_absolute_error_m": (
                statistics.fmean(projected_width_errors_m)
                if projected_width_errors_m
                else None
            ),
            "projected_height_mean_absolute_error_m": (
                statistics.fmean(projected_height_errors_m)
                if projected_height_errors_m
                else None
            ),
            "depth_estimates_emitted": 0,
            "status": "camera-projected width/height only; intrinsic dimensions and depth remain unknown",
        },
        "tracking": {
            "identity_observations": identity_observations,
            "identity_consistency": identity_correct / max(1, identity_observations),
            "continuity_observations": continuity_observations,
            "continuity": continuity_correct / max(1, continuity_observations),
            "recovered_after_interruption": sum(
                pre_interrupt_tracks.get(object_id) == track_id
                for object_id, track_id in recovered_tracks.items()
            ),
            "recovery_candidates": len(pre_interrupt_tracks),
        },
        "crossing_tracking": _crossing_tracker_benchmark(start),
        "mapping": {
            "truth_labeled_voxels": known_truth_count,
            "classification_accuracy_in_evaluated_voxels": correct_cells
            / max(1, len(evaluation_keys)),
            "known_space_coverage": len(set(predicted).intersection(expected_states))
            / max(1, known_truth_count),
            "predicted_labels_outside_observed_truth": len(
                set(predicted).difference(expected_states)
            ),
            "occupied_precision": occupied_precision,
            "occupied_recall": occupied_recall,
            "occupied_truth_voxels": len(expected_occupied),
            "free_truth_voxels": len(expected_free),
            "unknown_space_is_unscored": True,
            "map_voxels_retained": len(final_map.cells),
            "map_voxels_evicted": final_map.dropped_cell_count,
        },
        "processing_latency_ms": {
            "samples": len(processing_ms),
            "mean": statistics.fmean(processing_ms),
            "p95": percentile_95,
        },
        "memory": {
            "measurement": "Python tracemalloc peak during awareness loop",
            "peak_bytes": peak_memory_bytes,
        },
        "limitations": [
            "All observations and ground-truth labels are synthetic.",
            "The renderer emits planar center-depth returns and does not model a real depth camera.",
            "Pose uncertainty is a simplified estimate from simulated sensor noise settings.",
            "Unknown space is not scored as free or occupied.",
            "Object dimensions are not observable from this benchmark and are not estimated.",
            *(
                ["Nominal simulated GPS uncertainty exceeds the 0.5 m voxel evidence threshold, so occupancy remains UNKNOWN."]
                if not ideal_pose
                else []
            ),
        ],
    }


def run_scenario_validation(
    scenario_name: str,
    frame_count: int = 24,
    *,
    ideal_pose: bool = False,
) -> dict[str, Any]:
    """Evaluate one deterministic Arena scene; truth is read only after perception."""
    if frame_count < 16:
        raise ValueError("frame_count must be at least 16 to measure interruption recovery.")
    scenario = AwarenessArena.get_scenario(scenario_name)
    camera = SimulatedCamera(
        CameraConfig(
            noise_std=scenario.camera_noise_std,
            depth_noise_std_m=scenario.camera_depth_noise_std_m,
            depth_dropout_probability=scenario.camera_depth_dropout_probability,
            object_dropout_probability=scenario.camera_object_dropout_probability,
            frame_dropout_probability=scenario.camera_frame_dropout_probability,
            random_seed=scenario.camera_random_seed,
        )
    )
    sensor_manager = None
    if ideal_pose:
        sensor_manager = SensorManager(
            imu_config=ImuConfig(
                accel_noise_std_m_s2=0.0,
                gyro_noise_std_dps=0.0,
                mag_noise_std_ut=0.0,
                random_seed=2026,
            ),
            gps_config=GpsConfig(
                horizontal_noise_std_m=0.0,
                vertical_noise_std_m=0.0,
                random_seed=2026,
            ),
            random_seed=2026,
        )
    engine = SimulationEngine(camera=camera, sensor_manager=sensor_manager)
    engine.configure_arena(scenario)
    state = DroneState(
        position_enu_m=(0.0, 0.0, 1.8),
        orientation_rpy_rad=(0.0, 0.0, 0.0),
    )
    awareness = EnvironmentalAwareness()
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    latency_ms: list[float] = []
    position_errors_m: list[float] = []
    reported_position_uncertainties_m: list[float] = []
    distance_errors_m: list[float] = []
    width_errors_m: list[float] = []
    height_errors_m: list[float] = []
    reported_width_uncertainties_m: list[float] = []
    reported_height_uncertainties_m: list[float] = []
    tp = fp = fn = 0
    expected_free: set[tuple[int, int, int]] = set()
    expected_occupied: set[tuple[int, int, int]] = set()
    identity_by_truth: dict[str, int] = {}
    previous_tracks: dict[str, int] = {}
    pre_interrupt_tracks: dict[str, int] = {}
    recovered_tracks: dict[str, int] = {}
    identity_observations = identity_correct = 0
    continuity_observations = continuity_correct = 0
    dimension_samples = 0
    valid_frame_count = 0

    def prepare_tick(index: int) -> tuple[datetime, EnvironmentSample]:
        starts_without_camera = scenario_name in (
            "camera_interruption",
            "sensor_interruption",
        )
        camera.config.enabled = not (
            (starts_without_camera and index < 4)
            or 8 <= index < 11
        )
        if scenario_name.startswith("moving_drone_"):
            state.position_enu_m = (
                0.02 * index,
                0.15 * math.sin(index * 0.12),
                1.8,
            )
            state.orientation_rpy_rad = (
                0.0,
                0.0,
                0.08 * math.sin(index * 0.1),
            )
        camera.step_scene(0.05)
        timestamp = start + timedelta(milliseconds=50 * index)
        environment = engine.physics.environment.sample(1.8, index * 0.05)
        return timestamp, environment

    for index in range(frame_count):
        timestamp, environment = prepare_tick(index)
        frame, snapshot = _process_synthetic_observation(
            engine,
            camera,
            awareness,
            state,
            environment,
            timestamp,
            gps_outage=scenario.gps_outage and 7 <= index < 12,
        )
        latency_ms.append(snapshot.processing_latency_ms)
        if not frame.valid:
            continue
        valid_frame_count += 1

        # Evaluation begins after the sensor-only awareness update.
        ground_truth_boxes = camera.compute_ground_truth_boxes(state)
        matched = _match_objects(snapshot, ground_truth_boxes)
        tp += len(matched)
        fp += len(snapshot.objects) - len(matched)
        fn += len(ground_truth_boxes) - len(matched)
        objects_by_id = {obj.object_id: obj for obj in camera.scene_objects}
        current_tracks: dict[str, int] = {}
        focal_px = (frame.image_rgb.shape[1] * 0.5) / math.tan(
            math.radians(frame.fov_deg * 0.5)
        )
        for perceived, truth in matched:
            identity_observations += 1
            current_tracks[truth.object_id] = perceived.object_id
            assigned_id = identity_by_truth.setdefault(
                truth.object_id,
                perceived.object_id,
            )
            identity_correct += assigned_id == perceived.object_id
            if truth.object_id in previous_tracks:
                continuity_observations += 1
                continuity_correct += (
                    previous_tracks[truth.object_id] == perceived.object_id
                )
            if truth.object_id in pre_interrupt_tracks and index >= 11:
                recovered_tracks[truth.object_id] = perceived.object_id
            object_truth = objects_by_id[truth.object_id]
            if perceived.estimated_enu_m is not None:
                position_errors_m.append(
                    math.dist(perceived.estimated_enu_m, object_truth.center_enu_m)
                )
            if perceived.uncertainty_m is not None:
                reported_position_uncertainties_m.append(perceived.uncertainty_m)
            if perceived.estimated_range_m is not None:
                distance_errors_m.append(
                    abs(
                        perceived.estimated_range_m
                        - math.dist(state.position_enu_m, object_truth.center_enu_m)
                    )
                )
            dimensions = perceived.projected_dimensions
            if dimensions is not None:
                truth_width = (
                    (truth.bbox_xyxy[2] - truth.bbox_xyxy[0] + 1)
                    * truth.range_m
                    / focal_px
                )
                truth_height = (
                    (truth.bbox_xyxy[3] - truth.bbox_xyxy[1] + 1)
                    * truth.range_m
                    / focal_px
                )
                if dimensions.width_m is not None:
                    width_errors_m.append(abs(dimensions.width_m - truth_width))
                if dimensions.width_uncertainty_m is not None:
                    reported_width_uncertainties_m.append(
                        dimensions.width_uncertainty_m
                    )
                if dimensions.height_m is not None:
                    height_errors_m.append(abs(dimensions.height_m - truth_height))
                if dimensions.height_uncertainty_m is not None:
                    reported_height_uncertainties_m.append(
                        dimensions.height_uncertainty_m
                    )
                dimension_samples += 1
        previous_tracks = current_tracks
        if index == 7:
            pre_interrupt_tracks = dict(previous_tracks)

        free_keys, occupied_keys = _expected_map_keys(
            frame,
            state,
            awareness.spatial_map.voxel_size_m,
        )
        expected_free.update(free_keys)
        expected_occupied.update(occupied_keys)

    final_map = awareness.spatial_map.snapshot()
    predicted = {cell.key: cell.state.value for cell in final_map.cells}
    expected_states = {
        **{key: "observed_free" for key in expected_free},
        **{key: "occupied" for key in expected_occupied},
    }
    evaluated_keys = set(predicted).union(expected_states)
    map_correct = sum(
        predicted.get(key, "unknown") == expected_states.get(key, "unknown")
        for key in evaluated_keys
    )
    occupied_tp = sum(
        predicted.get(key) == "occupied" for key in expected_occupied
    )
    occupied_fp = sum(
        state_name == "occupied" and key not in expected_occupied
        for key, state_name in predicted.items()
    )
    occupied_fn = len(expected_occupied) - occupied_tp
    ordered_latency = sorted(latency_ms)
    p95 = ordered_latency[
        min(len(ordered_latency) - 1, math.ceil(0.95 * len(ordered_latency)) - 1)
    ]

    camera.reset()
    engine.sensor_manager.reset()
    awareness.reset()
    state.position_enu_m = (0.0, 0.0, 1.8)
    state.orientation_rpy_rad = (0.0, 0.0, 0.0)
    tracemalloc.start()
    try:
        for index in range(frame_count):
            timestamp, environment = prepare_tick(index)
            _process_synthetic_observation(
                engine,
                camera,
                awareness,
                state,
                environment,
                timestamp,
                gps_outage=scenario.gps_outage and 7 <= index < 12,
            )
        _, peak_memory_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and precision + recall > 0.0
        else None
    )
    truth_voxels = len(expected_states)
    return {
        "scenario": scenario.name,
        "conditions": scenario.description,
        "label": "synthetic software validation; not physical performance",
        "pose_case": (
            "ideal_zero_noise_simulated_pose"
            if ideal_pose
            else "nominal_simulated_sensor_noise"
        ),
        "frames": frame_count,
        "valid_frames": valid_frame_count,
        "detection": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou_threshold": 0.35,
        },
        "position_error_m": {
            "samples": len(position_errors_m),
            "mean": statistics.fmean(position_errors_m) if position_errors_m else None,
            "max": max(position_errors_m) if position_errors_m else None,
            "mean_reported_uncertainty": (
                statistics.fmean(reported_position_uncertainties_m)
                if reported_position_uncertainties_m
                else None
            ),
        },
        "distance_error_m": {
            "samples": len(distance_errors_m),
            "mean_absolute": (
                statistics.fmean(distance_errors_m) if distance_errors_m else None
            ),
        },
        "projected_dimension_error_m": {
            "samples": dimension_samples,
            "width_mean_absolute": (
                statistics.fmean(width_errors_m) if width_errors_m else None
            ),
            "height_mean_absolute": (
                statistics.fmean(height_errors_m) if height_errors_m else None
            ),
            "width_mean_reported_uncertainty": (
                statistics.fmean(reported_width_uncertainties_m)
                if reported_width_uncertainties_m
                else None
            ),
            "height_mean_reported_uncertainty": (
                statistics.fmean(reported_height_uncertainties_m)
                if reported_height_uncertainties_m
                else None
            ),
            "depth_estimates_emitted": 0,
            "basis": "camera-projected bounding-box extents, not intrinsic object dimensions",
        },
        "tracking": {
            "identity_observations": identity_observations,
            "identity_consistency": (
                identity_correct / identity_observations
                if identity_observations
                else None
            ),
            "continuity_observations": continuity_observations,
            "continuity": (
                continuity_correct / continuity_observations
                if continuity_observations
                else None
            ),
            "recovered_after_camera_interruption": sum(
                pre_interrupt_tracks.get(object_id) == track_id
                for object_id, track_id in recovered_tracks.items()
            ),
            "recovery_candidates": len(pre_interrupt_tracks),
            "identity_confidence_is_heuristic": True,
        },
        "mapping": {
            "truth_labeled_voxels": truth_voxels,
            "known_space_coverage": (
                len(set(predicted).intersection(expected_states)) / truth_voxels
                if truth_voxels
                else None
            ),
            "classification_accuracy": (
                map_correct / len(evaluated_keys) if evaluated_keys else None
            ),
            "unknown_classification_false_positives": len(
                set(predicted).difference(expected_states)
            ),
            "occupied_precision": (
                occupied_tp / (occupied_tp + occupied_fp)
                if occupied_tp + occupied_fp
                else None
            ),
            "occupied_recall": (
                occupied_tp / (occupied_tp + occupied_fn)
                if occupied_tp + occupied_fn
                else None
            ),
            "map_voxels_retained": len(predicted),
            "unknown_space_is_unscored_as_free": True,
        },
        "processing_latency_ms": {
            "samples": len(latency_ms),
            "mean": statistics.fmean(latency_ms),
            "p95": p95,
        },
        "memory": {
            "measurement": "Python tracemalloc peak during one scenario",
            "peak_bytes": peak_memory_bytes,
        },
        "limitations": [
            "Ground truth is used only after perception for scoring.",
            "Synthetic depth stores center-forward depth across rendered object pixels.",
            "Projected width and height are camera-plane extents; object depth and intrinsic dimensions remain unknown.",
            "The renderer uses a thin rectangle projection and does not model full object surfaces or occlusion geometry.",
            "Nominal GPS uncertainty is not corrected by a localization filter in this perception-only benchmark; map cells may correctly remain unknown.",
        ],
    }


def run_scenario_suite(
    frame_count: int = 24,
    *,
    ideal_pose: bool = False,
) -> list[dict[str, Any]]:
    """Run the same independent measurements for each registered Arena scenario."""
    return [
        run_scenario_validation(
            scenario_name,
            frame_count,
            ideal_pose=ideal_pose,
        )
        for scenario_name in AwarenessArena.list_scenarios()
    ]


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "nominal_sensor_noise": run_benchmark(),
                "ideal_sensor_pose": run_benchmark(ideal_pose=True),
                "per_scenario": run_scenario_suite(),
            },
            indent=2,
        )
    )
