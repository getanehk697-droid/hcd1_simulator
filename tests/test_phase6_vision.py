"""Phase 6 deterministic tests for computer vision, tracking, awareness, and metrics."""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta, timezone
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HCD1_ROOT = Path(__file__).resolve().parents[2]
SIM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM_ROOT))
if str(HCD1_ROOT) not in sys.path:
    sys.path.append(str(HCD1_ROOT))

from sensors.camera import CameraConfig, SceneObject, SimulatedCamera
from simulator.drone_model import DroneState
from vision.awareness import EnvironmentalAwareness
from vision.camera_input import CameraFrameInput, ImagePreprocessor
from vision.detector import BlobObjectDetector, RawDetection
from vision.spatial_map import MapObjectObservation, SpatialMap
from vision.tracker import ObjectTracker, _iou
from waypoint_manager import VirtualObstacle


def _drone_at_hover() -> DroneState:
    return DroneState(position_enu_m=(0.0, 0.0, 1.8), orientation_rpy_rad=(0.0, 0.0, 0.0))


def _to_input(frame) -> CameraFrameInput:
    return CameraFrameInput(
        frame_id=frame.frame_id,
        timestamp=frame.timestamp,
        image_rgb=frame.image_rgb,
        fov_deg=frame.fov_deg,
        is_simulated=frame.is_simulated,
        valid=frame.valid,
        depth_m=frame.depth_m,
        depth_noise_std_m=frame.depth_noise_std_m,
    )


def test_01_camera_frame_acquisition() -> None:
    cam = SimulatedCamera(CameraConfig(width=240, height=160))
    frame = cam.capture(_drone_at_hover())
    assert frame.valid is True
    assert frame.is_simulated is True
    assert frame.image_rgb.shape == (160, 240, 3)
    assert frame.image_rgb.dtype == np.uint8


def test_02_image_preprocessing() -> None:
    cam = SimulatedCamera(CameraConfig(width=240, height=160))
    frame = cam.capture(_drone_at_hover())
    pre = ImagePreprocessor().process(_to_input(frame))
    assert pre.normalized_rgb.shape == (160, 240, 3)
    assert pre.foreground_mask.shape == (160, 240)
    assert bool(np.any(pre.foreground_mask)) is True


def test_camera_input_rejects_naive_timestamps_and_mismatched_depth() -> None:
    image = np.zeros((8, 10, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="timezone-aware"):
        CameraFrameInput(
            frame_id=0,
            timestamp=datetime(2026, 1, 1),
            image_rgb=image,
        )
    with pytest.raises(ValueError, match="match the RGB"):
        CameraFrameInput(
            frame_id=0,
            timestamp=datetime.now(timezone.utc),
            image_rgb=image,
            depth_m=np.ones((7, 10), dtype=np.float32),
            depth_noise_std_m=0.1,
        )


def test_03_object_detection_and_04_classification() -> None:
    cam = SimulatedCamera(CameraConfig(width=240, height=160))
    frame = cam.capture(_drone_at_hover())
    pre = ImagePreprocessor().process(_to_input(frame))
    dets = BlobObjectDetector().detect(pre)
    cats = {d.category for d in dets}
    assert len(dets) >= 2
    assert "tower" in cats
    assert "obstacle_box" in cats or "moving_craft" in cats


def test_05_object_tracking_across_frames() -> None:
    cam = SimulatedCamera(CameraConfig(width=240, height=160))
    preproc = ImagePreprocessor()
    det = BlobObjectDetector()
    tracker = ObjectTracker(min_hits_to_confirm=2)
    t0 = datetime.now(timezone.utc)

    for i in range(4):
        frame = cam.capture(_drone_at_hover(), t0 + timedelta(milliseconds=50 * i))
        tracks = tracker.update(det.detect(preproc.process(_to_input(frame))), frame.timestamp)

    tracked = [t for t in tracks if t.tracking_status == "tracked"]
    assert len(tracked) >= 2


def test_06_moving_object_tracking_measures_velocity() -> None:
    craft = SceneObject(
        object_id="craft-1",
        category="moving_craft",
        center_enu_m=(4.5, -1.0, 2.0),
        size_wh_m=(1.0, 0.7),
        color_rgb=(40, 130, 240),
        velocity_enu_m_s=(0.0, 1.2, 0.0),  # moving left (+Y) across FOV
        shape="ellipse",
    )
    cam = SimulatedCamera(CameraConfig(width=240, height=160), scene_objects=[craft])
    preproc = ImagePreprocessor()
    det = BlobObjectDetector()
    tracker = ObjectTracker(min_hits_to_confirm=2)
    t0 = datetime.now(timezone.utc)

    for i in range(6):
        cam.step_scene(0.05)
        frame = cam.capture(_drone_at_hover(), t0 + timedelta(milliseconds=50 * i))
        tracks = tracker.update(det.detect(preproc.process(_to_input(frame))), frame.timestamp)

    assert len(tracks) == 1
    assert tracks[0].tracking_status == "tracked"
    # Moving +Y (left) -> negative x pixel velocity
    assert tracks[0].velocity_px_s[0] < -5.0


def test_07_detection_under_different_lighting() -> None:
    for brightness in (0.35, 1.0, 1.35):
        cam = SimulatedCamera(CameraConfig(brightness=brightness))
        frame = cam.capture(_drone_at_hover())
        dets = BlobObjectDetector().detect(ImagePreprocessor().process(_to_input(frame)))
        assert len(dets) >= 2, f"Failed at brightness={brightness}"


def test_08_detection_under_reduced_visibility() -> None:
    clear_cam = SimulatedCamera(CameraConfig(visibility=1.0))
    fog_cam = SimulatedCamera(CameraConfig(visibility=0.30))
    clear_dets = BlobObjectDetector().detect(ImagePreprocessor().process(_to_input(clear_cam.capture(_drone_at_hover()))))
    fog_dets = BlobObjectDetector().detect(ImagePreprocessor().process(_to_input(fog_cam.capture(_drone_at_hover()))))
    assert len(clear_dets) >= len(fog_dets)


def test_09_false_positive_handling_empty_scene() -> None:
    cam = SimulatedCamera(CameraConfig(noise_std=4.0), scene_objects=[])
    frame = cam.capture(_drone_at_hover())
    dets = BlobObjectDetector(min_area_px=28, min_confidence=0.35).detect(
        ImagePreprocessor().process(_to_input(frame))
    )
    assert len(dets) == 0


def test_10_false_negative_handling_distant_or_dense_fog() -> None:
    far_obj = SceneObject("far", "tower", (19.5, 0.0, 1.8), (0.3, 0.4), (200, 50, 50))
    cam = SimulatedCamera(CameraConfig(visibility=0.2), scene_objects=[far_obj])
    dets = BlobObjectDetector().detect(ImagePreprocessor().process(_to_input(cam.capture(_drone_at_hover()))))
    assert len(dets) == 0  # Below min area / contrast threshold


def test_11_detection_confidence_thresholds() -> None:
    cam = SimulatedCamera(CameraConfig())
    pre = ImagePreprocessor().process(_to_input(cam.capture(_drone_at_hover())))
    low_thresh = BlobObjectDetector(min_confidence=0.2).detect(pre)
    high_thresh = BlobObjectDetector(min_confidence=0.95).detect(pre)
    assert len(low_thresh) >= len(high_thresh)


def test_12_vision_to_navigation_mapped_vs_new_and_route_alert() -> None:
    cam = SimulatedCamera(CameraConfig())
    aw = EnvironmentalAwareness()
    mapped = [VirtualObstacle(center_xy_m=(4.5, 0.6), radius_m=0.8, height_m=5.0, name="tower-1")]
    route = [(5.2, -0.4, 2.0)]  # Near moving craft

    for _ in range(3):
        frame = cam.capture(_drone_at_hover())
        snap = aw.process_frame(
            _to_input(frame),
            (0.0, 0.0, 1.8),
            0.0,
            mapped,
            route,
            position_uncertainty_m=0.1,
            orientation_uncertainty_rad=0.01,
        )

    assert snap.status == "ACTIVE"
    assert any(o.is_known_mapped for o in snap.objects)
    assert any(not o.is_known_mapped for o in snap.objects)
    assert len(snap.candidate_obstacles) >= 1
    assert all(obstacle.is_assumed_envelope for obstacle in snap.candidate_obstacles)


def test_13_camera_interruption_and_14_recovery() -> None:
    cam = SimulatedCamera(CameraConfig(enabled=True))
    aw = EnvironmentalAwareness()
    s1 = aw.process_frame(_to_input(cam.capture(_drone_at_hover())))
    assert s1.status == "ACTIVE"

    cam.config.enabled = False
    s_int = aw.process_frame(_to_input(cam.capture(_drone_at_hover())))
    assert s_int.status == "INTERRUPTED"
    assert len(s_int.objects) == 0

    cam.config.enabled = True
    s_rec = aw.process_frame(_to_input(cam.capture(_drone_at_hover())))
    assert s_rec.status == "ACTIVE"
    assert len(s_rec.objects) >= 2


def test_synthetic_depth_drives_3d_map_without_inventing_dimensions() -> None:
    cam = SimulatedCamera(
        CameraConfig(
            noise_std=0.0,
            depth_noise_std_m=0.0,
            depth_dropout_probability=0.0,
        ),
        scene_objects=[
            SceneObject(
                object_id="planar-target",
                category="tower",
                center_enu_m=(5.0, 0.0, 1.8),
                size_wh_m=(1.0, 2.4),
                color_rgb=(215, 55, 50),
                shape="box",
            )
        ],
    )
    awareness = EnvironmentalAwareness()
    timestamp = datetime.now(timezone.utc)
    frame = cam.capture(_drone_at_hover(), timestamp)
    snapshot = awareness.process_frame(
        _to_input(frame),
        drone_pos_enu_m=(0.0, 0.0, 1.8),
        drone_orientation_rpy_rad=(0.0, 0.0, 0.0),
        position_uncertainty_m=0.25,
        orientation_uncertainty_rad=0.02,
    )

    estimated = next(
        obj for obj in snapshot.objects if obj.position_source == "synthetic_depth"
    )
    assert estimated.estimated_enu_m == pytest.approx((5.0, 0.0, 1.8), abs=0.5)
    assert all(obj.dimensions_m is None for obj in snapshot.objects)
    assert snapshot.spatial_map is not None
    assert snapshot.spatial_map.occupied_cell_count > 0
    assert snapshot.spatial_map.observed_free_cell_count > 0
    assert awareness.spatial_map.state_at((100.0, 100.0, 100.0)).value == "unknown"


def test_no_depth_measurement_does_not_create_map_cells() -> None:
    cam = SimulatedCamera(CameraConfig(depth_enabled=False))
    awareness = EnvironmentalAwareness()
    frame = cam.capture(_drone_at_hover())

    snapshot = awareness.process_frame(
        _to_input(frame),
        drone_pos_enu_m=(0.0, 0.0, 1.8),
        drone_orientation_rpy_rad=(0.0, 0.0, 0.0),
        position_uncertainty_m=0.25,
        orientation_uncertainty_rad=0.02,
    )

    assert snapshot.spatial_map is not None
    assert snapshot.spatial_map.cells == ()


def test_unusable_pose_uncertainty_skips_map_rays_without_labeling_space() -> None:
    camera = SimulatedCamera(
        CameraConfig(noise_std=0.0, depth_noise_std_m=0.0),
        scene_objects=[
            SceneObject(
                object_id="uncertain-target",
                category="tower",
                center_enu_m=(5.0, 0.0, 1.8),
                size_wh_m=(1.0, 2.4),
                color_rgb=(215, 55, 50),
                shape="box",
            )
        ],
    )
    awareness = EnvironmentalAwareness()
    frame = _to_input(camera.capture(_drone_at_hover()))
    snapshot = awareness.process_frame(
        frame,
        drone_pos_enu_m=(0.0, 0.0, 1.8),
        drone_orientation_rpy_rad=(0.0, 0.0, 0.0),
        position_uncertainty_m=1.0,
        orientation_uncertainty_rad=0.0,
    )
    assert snapshot.spatial_map is not None
    assert snapshot.spatial_map.cells == ()
    assert awareness.spatial_map.state_at((5.0, 0.0, 1.8)).value == "unknown"


def test_missing_camera_detection_preserves_map_object_history() -> None:
    cam = SimulatedCamera(
        CameraConfig(noise_std=0.0, depth_noise_std_m=0.0),
        scene_objects=[
            SceneObject(
                object_id="tracked-target",
                category="tower",
                center_enu_m=(5.0, 0.0, 1.8),
                size_wh_m=(1.0, 2.4),
                color_rgb=(215, 55, 50),
                shape="box",
            )
        ],
    )
    awareness = EnvironmentalAwareness()
    start = datetime.now(timezone.utc)
    pose = {
        "drone_pos_enu_m": (0.0, 0.0, 1.8),
        "drone_orientation_rpy_rad": (0.0, 0.0, 0.0),
        "position_uncertainty_m": 0.25,
        "orientation_uncertainty_rad": 0.02,
    }
    initial = awareness.process_frame(
        _to_input(cam.capture(_drone_at_hover(), start)),
        **pose,
    )
    assert initial.spatial_map is not None
    assert initial.spatial_map.objects[0].status.value == "active"

    cam.config.object_dropout_probability = 1.0
    missed = awareness.process_frame(
        _to_input(cam.capture(_drone_at_hover(), start + timedelta(milliseconds=50))),
        **pose,
    )

    assert missed.spatial_map is not None
    assert missed.spatial_map.objects[0].status.value == "temporarily_missing"
    assert missed.spatial_map.objects[0].last_observed_at == start
    assert missed.spatial_map.occupied_cell_count > 0


def test_camera_seed_reproduces_rgb_depth_and_interruptions() -> None:
    config = CameraConfig(
        random_seed=77,
        frame_dropout_probability=0.2,
        object_dropout_probability=0.1,
        depth_dropout_probability=0.05,
    )
    first = SimulatedCamera(config)
    second = SimulatedCamera(CameraConfig(**config.__dict__))
    timestamp = datetime.now(timezone.utc)

    frames_a = [
        first.capture(_drone_at_hover(), timestamp + timedelta(milliseconds=50 * index))
        for index in range(10)
    ]
    frames_b = [
        second.capture(_drone_at_hover(), timestamp + timedelta(milliseconds=50 * index))
        for index in range(10)
    ]

    assert [frame.valid for frame in frames_a] == [frame.valid for frame in frames_b]
    for frame_a, frame_b in zip(frames_a, frames_b):
        assert np.array_equal(frame_a.image_rgb, frame_b.image_rgb)
        if frame_a.depth_m is not None and frame_b.depth_m is not None:
            assert np.array_equal(frame_a.depth_m, frame_b.depth_m, equal_nan=True)


def test_tracker_keeps_ids_through_crossing_and_temporary_misses() -> None:
    tracker = ObjectTracker(min_hits_to_confirm=1)
    start = datetime.now(timezone.utc)

    def detection(x: int, timestamp: datetime) -> RawDetection:
        return RawDetection(
            bbox_xyxy=(x, 20, x + 9, 29),
            category="obstacle",
            confidence=0.9,
            area_px=100,
            mean_rgb=(1.0, 0.0, 0.0),
            timestamp=timestamp,
        )

    tracker.update([detection(10, start), detection(80, start)], start)
    t1 = start + timedelta(milliseconds=100)
    tracker.update([detection(30, t1), detection(60, t1)], t1)
    t2 = start + timedelta(milliseconds=200)
    crossing = tracker.update([detection(40, t2), detection(50, t2)], t2)

    assert crossing[0].bbox_xyxy[0] == 50
    assert crossing[1].bbox_xyxy[0] == 40
    left_origin_id = crossing[0].track_id
    right_origin_id = crossing[1].track_id

    t3 = start + timedelta(milliseconds=300)
    assert all(track.tracking_status == "lost" for track in tracker.update([], t3))
    t4 = start + timedelta(milliseconds=400)
    recovered = tracker.update([detection(20, t4), detection(70, t4)], t4)

    assert {track.track_id for track in recovered} == {left_origin_id, right_origin_id}
    assert all(track.misses == 0 for track in recovered)
    assert all(0.0 < track.identity_confidence <= 0.95 for track in recovered)


def test_tracker_recovers_identity_after_extended_temporary_occlusion() -> None:
    tracker = ObjectTracker(min_hits_to_confirm=1)
    start = datetime.now(timezone.utc)
    detection = RawDetection(
        bbox_xyxy=(40, 20, 49, 29),
        category="obstacle",
        confidence=0.9,
        area_px=100,
        mean_rgb=(1.0, 0.0, 0.0),
        timestamp=start,
    )
    initial = tracker.update([detection], start)[0]

    for frame_index in range(1, 6):
        timestamp = start + timedelta(milliseconds=100 * frame_index)
        assert tracker.update([], timestamp)[0].tracking_status == "lost"

    recovered_time = start + timedelta(milliseconds=600)
    recovered = tracker.update(
        [
            RawDetection(
                bbox_xyxy=detection.bbox_xyxy,
                category=detection.category,
                confidence=detection.confidence,
                area_px=detection.area_px,
                mean_rgb=detection.mean_rgb,
                timestamp=recovered_time,
            )
        ],
        recovered_time,
    )[0]
    assert recovered.track_id == initial.track_id
    assert recovered.tracking_status == "tracked"
    assert recovered.identity_confidence < initial.identity_confidence


def test_15_precision_recall_f1_and_latency_benchmark() -> None:
    cam = SimulatedCamera(CameraConfig(width=240, height=160))
    preproc = ImagePreprocessor()
    det = BlobObjectDetector()
    drone = _drone_at_hover()

    tp = 0
    fp = 0
    fn = 0
    latencies_ms: list[float] = []

    for _ in range(25):
        cam.step_scene(0.05)
        frame = cam.capture(drone)
        gt_boxes = cam.compute_ground_truth_boxes(drone)

        t0 = time.perf_counter()
        preds = det.detect(preproc.process(_to_input(frame)))
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        matched_gt: set[int] = set()
        for p in preds:
            best_iou = 0.0
            best_j = -1
            for j, g in enumerate(gt_boxes):
                if j in matched_gt:
                    continue
                iou_v = _iou(p.bbox_xyxy, g.bbox_xyxy)
                if iou_v > best_iou:
                    best_iou = iou_v
                    best_j = j
            if best_iou >= 0.35 and best_j >= 0:
                tp += 1
                matched_gt.add(best_j)
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched_gt)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2.0 * precision * recall) / max(1e-9, precision + recall)
    mean_ms = sum(latencies_ms) / len(latencies_ms)

    print(
        f"\n[VISION BENCHMARK] precision={precision:.3f} recall={recall:.3f} "
        f"f1={f1:.3f} mean_latency={mean_ms:.2f}ms ({1000.0/mean_ms:.1f}Hz)"
    )
    assert precision >= 0.85
    assert recall >= 0.85
    assert f1 >= 0.85
    # Keep average perception processing within the simulator's 50 ms tick budget.
    assert mean_ms < 50.0


def test_projected_dimensions_are_scored_at_multiple_ranges_and_yaws() -> None:
    timestamp = datetime.now(timezone.utc)
    for distance, width, height, yaw in (
        (3.5, 0.8, 1.2, 0.0),
        (7.0, 1.2, 1.5, 0.55),
        (11.0, 1.8, 2.5, 1.0),
    ):
        target = SceneObject(
            object_id="target",
            category="obstacle_box",
            center_enu_m=(distance, 0.0, 1.8),
            size_wh_m=(width, height),
            color_rgb=(220, 175, 45),
            orientation_yaw_rad=yaw,
        )
        camera = SimulatedCamera(
            CameraConfig(
                noise_std=0.0,
                depth_noise_std_m=0.0,
                depth_dropout_probability=0.0,
            ),
            scene_objects=[target],
        )
        drone = _drone_at_hover()
        frame = camera.capture(drone, timestamp)
        snapshot = EnvironmentalAwareness().process_frame(
            _to_input(frame),
            drone_pos_enu_m=drone.position_enu_m,
            drone_orientation_rpy_rad=drone.orientation_rpy_rad,
            position_uncertainty_m=0.0,
            orientation_uncertainty_rad=0.0,
        )
        estimate = next(
            obj.projected_dimensions
            for obj in snapshot.objects
            if obj.projected_dimensions is not None
        )
        truth = camera.compute_ground_truth_boxes(drone)[0]
        focal = (frame.image_rgb.shape[1] * 0.5) / np.tan(
            np.radians(frame.fov_deg * 0.5)
        )
        expected_width = (
            (truth.bbox_xyxy[2] - truth.bbox_xyxy[0] + 1)
            * truth.range_m
            / focal
        )
        expected_height = (
            (truth.bbox_xyxy[3] - truth.bbox_xyxy[1] + 1)
            * truth.range_m
            / focal
        )
        pixel_scale_m = truth.range_m / focal
        assert estimate.width_m == pytest.approx(
            expected_width,
            abs=2.0 * pixel_scale_m + 1e-6,
        )
        assert estimate.height_m == pytest.approx(
            expected_height,
            abs=2.0 * pixel_scale_m + 1e-6,
        )
        assert estimate.width_uncertainty_m is not None
        assert estimate.height_uncertainty_m is not None
        assert estimate.depth_m is None
        assert estimate.provenance == "estimated_from_projected_bbox_and_center_depth"


def test_detector_and_persistent_map_preserve_non_simulated_provenance() -> None:
    camera = SimulatedCamera(CameraConfig(noise_std=0.0, depth_noise_std_m=0.0))
    frame = camera.capture(_drone_at_hover())
    nonsimulated = replace(_to_input(frame), is_simulated=False)
    detections = BlobObjectDetector().detect(ImagePreprocessor().process(nonsimulated))
    assert detections
    assert all(not detection.is_simulated for detection in detections)

    snapshot = EnvironmentalAwareness().process_frame(
        nonsimulated,
        drone_pos_enu_m=(0.0, 0.0, 1.8),
        drone_orientation_rpy_rad=(0.0, 0.0, 0.0),
        position_uncertainty_m=0.1,
        orientation_uncertainty_rad=0.01,
    )
    assert all(not obj.is_simulated for obj in snapshot.objects)
    assert snapshot.spatial_map is not None
    assert snapshot.spatial_map.is_simulated is False
    assert all(not obj.is_simulated for obj in snapshot.spatial_map.objects)


def test_mixed_depth_layers_are_not_collapsed_to_one_range_measurement() -> None:
    depth = np.full((8, 8), 3.0, dtype=np.float32)
    depth[:, 4:] = 7.0
    frame = CameraFrameInput(
        frame_id=0,
        timestamp=datetime.now(timezone.utc),
        image_rgb=np.zeros((8, 8, 3), dtype=np.uint8),
        depth_m=depth,
        depth_noise_std_m=0.05,
    )
    assert EnvironmentalAwareness._median_depth(frame, (0, 0, 7, 7)) is None


def test_map_position_update_weights_measurements_by_reported_uncertainty() -> None:
    timestamp = datetime.now(timezone.utc)

    def estimate(second_sigma: float) -> float:
        spatial_map = SpatialMap()
        first = MapObjectObservation(
            track_id=1,
            category="target",
            timestamp=timestamp,
            position_enu_m=(0.0, 0.0, 0.0),
            position_uncertainty_m=0.1,
            confidence=0.9,
            identity_confidence=0.5,
            is_simulated=True,
        )
        second_time = timestamp + timedelta(seconds=1.0)
        second = replace(
            first,
            timestamp=second_time,
            position_enu_m=(1.0, 0.0, 0.0),
            position_uncertainty_m=second_sigma,
        )
        spatial_map.update(timestamp, [first], is_simulated=True)
        return spatial_map.update(
            second_time,
            [second],
            is_simulated=True,
        ).objects[0].position_enu_m[0]

    assert estimate(0.1) > estimate(1.0)


def test_tracker_rejects_distant_overlap_and_marks_competing_matches_uncertain() -> None:
    tracker = ObjectTracker(min_hits_to_confirm=1)
    start = datetime.now(timezone.utc)

    def detection(
        bbox: tuple[int, int, int, int],
        timestamp: datetime,
    ) -> RawDetection:
        return RawDetection(
            bbox_xyxy=bbox,
            category="obstacle",
            confidence=0.9,
            area_px=100,
            mean_rgb=(1.0, 0.0, 0.0),
            timestamp=timestamp,
        )

    tracker.update([detection((0, 0, 399, 39), start)], start)
    next_time = start + timedelta(milliseconds=50)
    tracks = tracker.update(
        [detection((100, 0, 499, 39), next_time)],
        next_time,
    )
    assert any(track.track_id == 1 and track.tracking_status == "lost" for track in tracks)
    assert any(track.track_id == 2 and track.bbox_xyxy[0] == 100 for track in tracks)

    tracker.reset()
    tracker.update([detection((10, 10, 19, 19), start)], start)
    ambiguous = tracker.update(
        [
            detection((9, 10, 18, 19), next_time),
            detection((11, 10, 20, 19), next_time),
        ],
        next_time,
    )
    retained = next(track for track in ambiguous if track.track_id == 1)
    assert retained.identity_confidence < 0.35
