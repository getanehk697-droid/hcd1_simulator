"""Multi-frame obstacle confirmation from EnvironmentalAwareness output."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

_HCD1_ROOT = Path(__file__).resolve().parents[2]
if str(_HCD1_ROOT) not in sys.path:
    sys.path.append(str(_HCD1_ROOT))

from vision.awareness import AwarenessSnapshot
from waypoint_manager import VirtualObstacle
from mission.state import ConfirmedObstacle

__all__ = ["ConfirmedObstacle", "PersistentObstacleTracker"]


class PersistentObstacleTracker:
    """Confirms route alerts only after stable multi-frame perception.

    The tracker consumes estimated ENU positions from ``EnvironmentalAwareness``.
    It intentionally never receives simulator ground-truth object coordinates.
    """

    def __init__(
        self,
        required_frames: int = 3,
        association_radius_m: float = 1.3,
        confidence_threshold: float = 0.45,
        max_age_s: float = 1.5,
        max_tracked_obstacles: int = 24,
    ) -> None:
        if required_frames < 1 or association_radius_m <= 0.0:
            raise ValueError("required_frames and association_radius_m must be positive.")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0.0, 1.0].")
        self.required_frames = required_frames
        self.association_radius_m = association_radius_m
        self.confidence_threshold = confidence_threshold
        self.max_age_s = max_age_s
        self.max_tracked_obstacles = max_tracked_obstacles
        self._tracks: dict[int, dict[str, object]] = {}
        self._next_track_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    @property
    def confirmed(self) -> tuple[ConfirmedObstacle, ...]:
        """Return currently confirmed obstacles."""
        return tuple(
            self._track_to_obstacle(track)
            for track in self._tracks.values()
            if int(track["frames_seen"]) >= self.required_frames
            and float(track["confidence"]) >= self.confidence_threshold
        )

    @property
    def candidate_count(self) -> int:
        return len(self._tracks)

    @property
    def detections_rejected(self) -> int:
        return sum(
            max(0, int(track["frames_seen"]) - 1)
            for track in self._tracks.values()
            if int(track["frames_seen"]) < self.required_frames
            or float(track["confidence"]) < self.confidence_threshold
        )

    def update(self, awareness: AwarenessSnapshot | None) -> tuple[ConfirmedObstacle, ...]:
        """Fuse one awareness snapshot into persistent obstacle tracks."""
        if awareness is None or awareness.status == "INTERRUPTED":
            self._expire_missing(None)
            return self.confirmed

        unmatched = [
            obj
            for obj in awareness.objects
            if (
                obj.tracking_status == "tracked"
                and obj.confidence >= self.confidence_threshold
                and obj.estimated_enu_m is not None
                and obj.uncertainty_m is not None
                and not obj.is_known_mapped
            )
        ]
        for track in self._tracks.values():
            best: object | None = None
            best_distance = float("inf")
            track_position = track["position"]
            assert isinstance(track_position, tuple)
            for obj in unmatched:
                estimate = obj.estimated_enu_m
                assert estimate is not None
                distance = math.hypot(estimate[0] - track_position[0], estimate[1] - track_position[1])
                if distance < self.association_radius_m + obj.uncertainty_m and distance < best_distance:
                    best = obj
                    best_distance = distance
            if best is not None:
                assert isinstance(best, object)
                unmatched.remove(best)
                estimate = best.estimated_enu_m
                assert estimate is not None
                # Exponential smoothing suppresses single-frame range jitter.
                alpha = 0.45
                old_x, old_y = track_position[:2]
                track["position"] = (
                    alpha * estimate[0] + (1.0 - alpha) * old_x,
                    alpha * estimate[1] + (1.0 - alpha) * old_y,
                )
                track["frames_seen"] = int(track["frames_seen"]) + 1
                track["misses"] = 0
                track["confidence"] = max(float(track["confidence"]), best.confidence)
                track["category"] = best.category
                track["last_seen"] = best.timestamp
                track["height_m"] = max(float(track["height_m"]), 3.0 + 0.25 * best.confidence)
            else:
                track["misses"] = int(track["misses"]) + 1

        for obj in unmatched:
            estimate = obj.estimated_enu_m
            assert estimate is not None
            if len(self._tracks) >= self.max_tracked_obstacles:
                break
            track_id = self._next_track_id
            self._next_track_id += 1
            self._tracks[track_id] = {
                "track_id": track_id,
                "position": (estimate[0], estimate[1]),
                "radius_m": 0.75 + 0.1 * obj.uncertainty_m,
                "height_m": 3.5,
                "confidence": obj.confidence,
                "frames_seen": 1,
                "misses": 0,
                "last_seen": obj.timestamp,
                "category": obj.category,
            }

        self._expire_missing(awareness.timestamp)
        return self.confirmed

    def _expire_missing(self, timestamp: datetime | None) -> None:
        stale_ids: list[int] = []
        for track_id, track in self._tracks.items():
            if int(track["misses"]) >= self.required_frames:
                stale_ids.append(track_id)
                continue
            if timestamp is not None:
                age = (timestamp - track["last_seen"]).total_seconds()
                if age > self.max_age_s:
                    stale_ids.append(track_id)
        for track_id in stale_ids:
            del self._tracks[track_id]

    @staticmethod
    def _track_to_obstacle(track: dict[str, object]) -> ConfirmedObstacle:
        position = track["position"]
        assert isinstance(position, tuple)
        return ConfirmedObstacle(
            track_id=int(track["track_id"]),
            center_xy_m=(float(position[0]), float(position[1])),
            radius_m=float(track["radius_m"]),
            height_m=float(track["height_m"]),
            confidence=float(track["confidence"]),
            frames_seen=int(track["frames_seen"]),
            last_seen=track["last_seen"],  # type: ignore[arg-type]
            category=str(track["category"]),
        )
