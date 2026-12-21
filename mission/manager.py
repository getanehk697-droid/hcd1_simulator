"""Modular lifecycle manager for simulated waypoint missions."""

from __future__ import annotations

import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Protocol

_HCD1_ROOT = Path(__file__).resolve().parents[2]
if str(_HCD1_ROOT) not in sys.path:
    sys.path.append(str(_HCD1_ROOT))

from mission.decision_engine import MissionContext, MissionDecisionEngine
from mission.metrics import MissionMetrics
from mission.perception import ConfirmedObstacle, PersistentObstacleTracker
from mission.state import (
    MissionEvent,
    MissionFailureReason,
    MissionProgress,
    MissionStatus,
    WaypointMission,
)
from vision.awareness import AwarenessSnapshot
from waypoint_manager import VirtualObstacle, plan_safe_route


class ScoringObstacle(Protocol):
    """Structural obstacle geometry accepted by benchmark-only scoring."""

    center_xy_m: tuple[float, float]
    radius_m: float
    height_m: float
    name: str


class MissionError(RuntimeError):
    """Raised when mission lifecycle operations are invalid."""


class MissionManager:
    """Coordinates mission state, perception confirmation, and route replanning.

    Planning inputs are limited to ordered mission waypoints, estimated drone
    position, and perception-derived obstacle estimates. Ground truth may be
    supplied separately for benchmark scoring and is never passed to planning.
    """

    def __init__(
        self,
        decision_engine: MissionDecisionEngine | None = None,
        obstacle_tracker: PersistentObstacleTracker | None = None,
        metrics: MissionMetrics | None = None,
    ) -> None:
        self.decision_engine = decision_engine or MissionDecisionEngine()
        self.obstacle_tracker = obstacle_tracker or PersistentObstacleTracker()
        self.metrics = metrics or MissionMetrics()
        self.events: list[MissionEvent] = []
        self.mission: WaypointMission | None = None
        self.status = MissionStatus.IDLE
        self.failure_reason = MissionFailureReason.NONE
        self.planned_route: tuple[tuple[float, float, float], ...] = ()
        self.decision_history: list[tuple[str, str, float]] = []
        self.replanning_events: list[dict[str, object]] = []
        self._start_datetime = datetime.now(timezone.utc)
        self._start_monotonic = time.perf_counter()
        self._step_index = 0
        self._mission_waypoint_index = 0
        self._route_index = 0
        self._last_obstacle_signature: tuple[tuple[int, float, float], ...] = ()
        self._false_detections_seen = 0
        self._false_detections_confirmed = 0
        self._removed_obstacle_count = 0

    @property
    def current_mission(self) -> WaypointMission | None:
        return self.mission

    @property
    def confirmed_obstacles(self) -> tuple[ConfirmedObstacle, ...]:
        return self.obstacle_tracker.confirmed

    @property
    def decision_history_tuples(self) -> tuple[tuple[str, str, float], ...]:
        return tuple(self.decision_history)

    @property
    def current_route_target(self) -> tuple[float, float, float] | None:
        """Return the active simulator-autonomy route target, if available."""
        if self.mission is None or self.status is not MissionStatus.ACTIVE or not self.planned_route:
            return None
        route_index = min(self._route_index, len(self.planned_route) - 1)
        return self.planned_route[route_index]

    def create_mission(self, mission: WaypointMission) -> WaypointMission:
        """Validate and stage a mission without starting it."""
        if self.status in (
            MissionStatus.ACTIVE,
            MissionStatus.HOLDING,
            MissionStatus.PAUSED,
            MissionStatus.AWAITING_RECOVERY,
        ):
            raise MissionError("Cancel or complete the running mission before creating another.")
        self.mission = mission
        self.status = MissionStatus.IDLE
        self.failure_reason = MissionFailureReason.NONE
        self.planned_route = ()
        self.replanning_events.clear()
        self.decision_history.clear()
        self.obstacle_tracker.reset()
        self.decision_engine.reset()
        self._step_index = 0
        self._mission_waypoint_index = 0
        self._route_index = 0
        self._last_obstacle_signature = ()
        self._false_detections_seen = 0
        self._false_detections_confirmed = 0
        self._removed_obstacle_count = 0
        self._record("mission_created", mission.name, {"waypoints": len(mission.waypoints_enu_m)})
        return mission

    def start(self, estimated_position_enu_m: tuple[float, float, float]) -> MissionProgress:
        """Start the staged mission from an estimated ENU position."""
        if self.mission is None:
            raise MissionError("No mission has been created.")
        self._start_datetime = datetime.now(timezone.utc)
        self._start_monotonic = time.perf_counter()
        self._step_index = 0
        self._mission_waypoint_index = 0
        self._route_index = 0
        self._last_obstacle_signature = ()
        self._false_detections_seen = 0
        self._false_detections_confirmed = 0
        self._removed_obstacle_count = 0
        self.failure_reason = MissionFailureReason.NONE
        self.planned_route = self._plan_from(
            estimated_position_enu_m,
            self.mission.waypoints_enu_m[self._mission_waypoint_index :],
            (),
        )
        if self.planned_route is None:
            self._fail(MissionFailureReason.NO_VALID_ROUTE)
        else:
            self.status = MissionStatus.ACTIVE
        self._record("mission_started", self.mission.name, {"route_points": len(self.planned_route)})
        return self.snapshot(estimated_position_enu_m)

    def pause(self) -> None:
        if self.status is MissionStatus.ACTIVE:
            self.status = MissionStatus.PAUSED
            self._record("mission_paused", "user", {})

    def resume(self) -> None:
        if self.status is MissionStatus.PAUSED:
            self.status = MissionStatus.ACTIVE
            self._record("mission_resumed", "user", {})
        elif self.status in (MissionStatus.AWAITING_RECOVERY, MissionStatus.HOLDING):
            self.status = MissionStatus.ACTIVE
            self._record("mission_recovered", "availability", {})

    def cancel(self) -> None:
        if self.mission is None:
            raise MissionError("No mission has been created.")
        if self.status not in (MissionStatus.COMPLETED, MissionStatus.CANCELLED):
            self.status = MissionStatus.CANCELLED
            self.metrics.missions_cancelled += 1
            self._record("mission_cancelled", "user", {})

    def fail(self, reason: MissionFailureReason, detail: str = "") -> None:
        """Stop an active simulated mission after an unrecoverable integration error."""
        if self.mission is None or self.status in (
            MissionStatus.COMPLETED,
            MissionStatus.CANCELLED,
            MissionStatus.FAILED,
        ):
            return
        if reason is MissionFailureReason.NONE:
            raise ValueError("A failed mission requires a failure reason.")
        self._fail(reason, {"error": detail} if detail else {})

    def reset(self) -> None:
        self.mission = None
        self.status = MissionStatus.IDLE
        self.failure_reason = MissionFailureReason.NONE
        self.planned_route = ()
        self.events.clear()
        self.decision_history.clear()
        self.replanning_events.clear()
        self.obstacle_tracker.reset()
        self.decision_engine.reset()
        self._mission_waypoint_index = 0
        self._step_index = 0
        self._route_index = 0
        self._last_obstacle_signature = ()

    def update(
        self,
        estimated_position_enu_m: tuple[float, float, float] | None,
        awareness: AwarenessSnapshot | None,
        navigation_confidence: float | None,
        gps_available: bool,
        camera_available: bool,
        valid_sensor_count: int,
    ) -> MissionProgress:
        started = time.perf_counter()
        progress = self._update(
            estimated_position_enu_m,
            awareness,
            navigation_confidence,
            gps_available,
            camera_available,
            valid_sensor_count,
        )
        self.metrics.execution_latency_samples_s.append(time.perf_counter() - started)
        if len(self.metrics.execution_latency_samples_s) > 256:
            self.metrics.execution_latency_samples_s.pop(0)
        return progress

    def _update(
        self,
        estimated_position_enu_m: tuple[float, float, float] | None,
        awareness: AwarenessSnapshot | None,
        navigation_confidence: float | None,
        gps_available: bool,
        camera_available: bool,
        valid_sensor_count: int,
    ) -> MissionProgress:
        """Advance the mission using estimates and confirmed perception only."""
        if self.mission is None:
            raise MissionError("No mission has been created.")
        if self.status in (MissionStatus.IDLE,):
            raise MissionError("Start the mission before updating it.")
        if self.status in (MissionStatus.COMPLETED, MissionStatus.CANCELLED, MissionStatus.FAILED):
            return self.snapshot(estimated_position_enu_m)

        self._step_index += 1
        confirmed = self.obstacle_tracker.update(awareness)
        rejected = getattr(self.obstacle_tracker, "detections_rejected", 0)
        self.metrics.rejected_false_positives = max(
            self.metrics.rejected_false_positives,
            rejected,
        )
        signature = tuple(
            (obstacle.track_id, round(obstacle.center_xy_m[0], 3), round(obstacle.center_xy_m[1], 3))
            for obstacle in confirmed
        )
        if signature != self._last_obstacle_signature:
            added = set(signature) - set(self._last_obstacle_signature)
            removed = set(self._last_obstacle_signature) - set(signature)
            self._removed_obstacle_count += len(removed)
            self._record(
                "obstacle_set_changed",
                "persistent_perception",
                {"added": len(added), "removed": len(removed), "confirmed": len(confirmed)},
            )
            self._last_obstacle_signature = signature

        route_blocked = self._route_blocked(
            self.planned_route,
            confirmed,
            self.mission.safety_radius_m,
            start_position=estimated_position_enu_m,
        )
        decision = self.decision_engine.decide(
            MissionContext(
                timestamp=awareness.timestamp if awareness is not None else datetime.now(timezone.utc),
                step_index=self._step_index,
                estimated_position_enu_m=estimated_position_enu_m,
                navigation_confidence=navigation_confidence,
                origin_locked=gps_available or (navigation_confidence is not None and navigation_confidence >= 0.35),
                gps_available=gps_available,
                camera_available=camera_available,
                valid_sensor_count=valid_sensor_count,
                mission_status=self.status,
                current_waypoint=self.mission.waypoints_enu_m[self._mission_waypoint_index],
                route_progress=self.progress(estimated_position_enu_m).route_progress,
                confirmed_obstacles=confirmed,
                route_blocked=route_blocked,
            )
        )
        self.decision_history.append((decision.action, decision.reason, decision.confidence))
        if len(self.decision_history) > 256:
            self.decision_history.pop(0)
        self._record("decision", decision.action, {"reason": decision.reason, "confidence": decision.confidence})

        if decision.action == "HOLD_FOR_RECOVERY":
            self.status = MissionStatus.AWAITING_RECOVERY
        elif decision.action == "HOLD":
            self.status = MissionStatus.HOLDING
        elif decision.action == "RESUME":
            self.resume()

        if self.status is not MissionStatus.ACTIVE or estimated_position_enu_m is None:
            return self.snapshot(estimated_position_enu_m)

        if decision.action == "REPLAN":
            remaining = self.mission.waypoints_enu_m[self._mission_waypoint_index :]
            new_route = self._plan_from(estimated_position_enu_m, remaining, confirmed)
            changed = new_route != self.planned_route
            if new_route is None:
                self._fail(MissionFailureReason.NO_VALID_ROUTE)
            elif changed:
                if len(self.replanning_events) >= self.mission.max_replanning_events:
                    self._fail(MissionFailureReason.NO_VALID_ROUTE)
                else:
                    self.planned_route = new_route
                    self.replanning_events.append(
                        {
                            "step": self._step_index,
                            "reason": decision.reason,
                            "route_points": len(new_route),
                        }
                    )
                    self.metrics.route_replans += 1
                    self.metrics.persistent_alerts += 1
                    self._route_index = 0
                    self._record("route_replanned", "confirmed_obstacles", {"route_points": len(new_route)})

        self._check_arrival(estimated_position_enu_m)
        if (
            not route_blocked
            and self._removed_obstacle_count
            and estimated_position_enu_m is not None
        ):
            simplified = self._plan_from(
                estimated_position_enu_m,
                self.mission.waypoints_enu_m[self._mission_waypoint_index :],
                confirmed,
            )
            self._removed_obstacle_count = 0
            if simplified is not None and simplified != self.planned_route:
                self.planned_route = simplified
                self._route_index = 0
                self.metrics.route_replans += 1
                self._record("route_recomputed", "obstacle_disappeared", {"route_points": len(simplified)})

        if estimated_position_enu_m is not None and self.planned_route:
            route_arrival_radius = max(0.35, self.mission.arrival_radius_m * 0.8)
            while self._route_index < len(self.planned_route):
                target = self.planned_route[self._route_index]
                route_distance = math.sqrt(
                    (target[0] - estimated_position_enu_m[0]) ** 2
                    + (target[1] - estimated_position_enu_m[1]) ** 2
                    + (target[2] - estimated_position_enu_m[2]) ** 2
                )
                if route_distance > route_arrival_radius:
                    break
                self._route_index += 1
                self._record("route_point_reached", "arrival", {"index": self._route_index})

        return self.snapshot(estimated_position_enu_m)

    def progress(self, estimated_position_enu_m: tuple[float, float, float] | None) -> MissionProgress:
        return self.snapshot(estimated_position_enu_m)

    def snapshot(self, estimated_position_enu_m: tuple[float, float, float] | None) -> MissionProgress:
        if self.mission is None:
            raise MissionError("No mission has been created.")
        total = len(self.mission.waypoints_enu_m)
        current_index = min(self._mission_waypoint_index, total - 1)
        current = self.mission.waypoints_enu_m[current_index]
        next_index = current_index + 1 if current_index + 1 < total else None
        distance = 0.0
        if estimated_position_enu_m is not None:
            distance = math.sqrt(
                (current[0] - estimated_position_enu_m[0]) ** 2
                + (current[1] - estimated_position_enu_m[1]) ** 2
                + (current[2] - estimated_position_enu_m[2]) ** 2
            )
        waypoint_progress = max(0.0, min(1.0, 1.0 - distance / max(1e-9, self.mission.arrival_radius_m * 4.0))) if estimated_position_enu_m is not None else 0.0
        route_progress = current_index / total
        if self.status is MissionStatus.COMPLETED:
            route_progress = 1.0
        return MissionProgress(
            status=self.status,
            current_waypoint_index=current_index,
            next_waypoint_index=next_index,
            current_waypoint=current,
            next_waypoint=self.mission.waypoints_enu_m[next_index] if next_index is not None else None,
            distance_to_waypoint_m=distance,
            waypoint_progress=waypoint_progress,
            route_progress=route_progress,
            total_waypoints=total,
            planned_route=self.planned_route,
            elapsed_s=max(0.0, time.perf_counter() - self._start_monotonic),
            completion_ratio=route_progress,
            failure_reason=self.failure_reason,
            confirmed_obstacles=self.obstacle_tracker.confirmed,
        )

    def _plan_from(
        self,
        position: tuple[float, float, float],
        remaining: tuple[tuple[float, float, float], ...],
        obstacles: Iterable[ConfirmedObstacle],
    ) -> tuple[tuple[float, float, float], ...] | None:
        if not remaining:
            return ()
        virtual = tuple(
            VirtualObstacle(
                center_xy_m=obstacle.center_xy_m,
                radius_m=obstacle.radius_m,
                height_m=obstacle.height_m,
                name=f"confirmed-{obstacle.track_id}",
            )
            for obstacle in obstacles
        )
        route = plan_safe_route(
            remaining,
            virtual,
            clearance_m=self.mission.safety_radius_m if self.mission else 1.25,
            start_pos_enu=position,
        )
        if not route:
            return None
        if self._route_blocked(
            route,
            virtual,
            self.mission.safety_radius_m if self.mission else 1.25,
            start_position=position,
        ):
            return None
        return tuple((float(p[0]), float(p[1]), float(p[2])) for p in route)

    def _route_blocked(
        self,
        route: tuple[tuple[float, float, float], ...],
        obstacles: Iterable[ConfirmedObstacle | VirtualObstacle],
        safety_radius_m: float,
        start_position: tuple[float, float, float] | None = None,
    ) -> bool:
        for obstacle in obstacles:
            center = obstacle.center_xy_m
            radius = getattr(obstacle, "radius_m", 0.75)
            height = getattr(obstacle, "height_m", 10.0)
            blocked_radius = radius + safety_radius_m
            if start_position is not None and route:
                first = route[0]
                if min(start_position[2], first[2]) <= height and self._segment_distance(
                    start_position,
                    first,
                    center,
                ) < blocked_radius:
                    return True
            previous = None
            for point in route:
                if previous is not None and min(previous[2], point[2]) <= height:
                    if self._segment_distance(previous, point, center) < blocked_radius:
                        return True
                previous = point
        return False

    @staticmethod
    def _segment_distance(
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        center_xy: tuple[float, float],
    ) -> float:
        dx, dy = b[0] - a[0], b[1] - a[1]
        segment_length_sq = dx * dx + dy * dy
        if segment_length_sq < 1e-12:
            return math.hypot(a[0] - center_xy[0], a[1] - center_xy[1])
        t = max(0.0, min(1.0, ((center_xy[0] - a[0]) * dx + (center_xy[1] - a[1]) * dy) / segment_length_sq))
        closest_x, closest_y = a[0] + t * dx, a[1] + t * dy
        return math.hypot(closest_x - center_xy[0], closest_y - center_xy[1])

    def _check_arrival(self, estimated_position: tuple[float, float, float]) -> None:
        assert self.mission is not None
        waypoint = self.mission.waypoints_enu_m[self._mission_waypoint_index]
        distance = math.sqrt(
            (waypoint[0] - estimated_position[0]) ** 2
            + (waypoint[1] - estimated_position[1]) ** 2
            + (waypoint[2] - estimated_position[2]) ** 2
        )
        if distance > self.mission.arrival_radius_m:
            return
        if self._mission_waypoint_index + 1 < len(self.mission.waypoints_enu_m):
            self._mission_waypoint_index += 1
            self._record("waypoint_reached", "arrival", {"index": self._mission_waypoint_index})
            remaining = self.mission.waypoints_enu_m[self._mission_waypoint_index :]
            new_route = self._plan_from(estimated_position, remaining, self.confirmed_obstacles)
            if new_route is None:
                self._fail(MissionFailureReason.NO_VALID_ROUTE)
            else:
                self.planned_route = new_route
                self._route_index = 0
        else:
            self.status = MissionStatus.COMPLETED
            self.metrics.missions_completed += 1
            self._record("mission_completed", "final_arrival", {"latency_s": time.perf_counter() - self._start_monotonic})

    def _check_collision(
        self,
        estimated_position: tuple[float, float, float],
        ground_truth_obstacles: Iterable[ScoringObstacle],
    ) -> None:
        for obstacle in ground_truth_obstacles:
            if estimated_position[2] > obstacle.height_m:
                continue
            distance = math.hypot(
                estimated_position[0] - obstacle.center_xy_m[0],
                estimated_position[1] - obstacle.center_xy_m[1],
            )
            if distance < obstacle.radius_m + 0.25:
                self.metrics.simulated_collisions += 1
                self._record("simulated_collision", "benchmark_scoring", {"obstacle": obstacle.name})
                break

    def score_ground_truth_collision(
        self,
        actual_position_enu_m: tuple[float, float, float],
        ground_truth_obstacles: Iterable[ScoringObstacle],
    ) -> None:
        """Record benchmark collision data without exposing truth to mission logic."""
        if self.mission is not None and self.status in (
            MissionStatus.ACTIVE,
            MissionStatus.HOLDING,
            MissionStatus.PAUSED,
            MissionStatus.AWAITING_RECOVERY,
        ):
            self._check_collision(actual_position_enu_m, ground_truth_obstacles)

    def _fail(
        self,
        reason: MissionFailureReason,
        detail: dict[str, object] | None = None,
    ) -> None:
        self.status = MissionStatus.FAILED
        self.failure_reason = reason
        self.metrics.missions_failed += 1
        self._record("mission_failed", reason.value, detail or {})

    def _record(self, kind: str, reason: str, detail: dict[str, object]) -> None:
        self.events.append(
            MissionEvent(
                timestamp=datetime.now(timezone.utc),
                step_index=self._step_index,
                kind=kind,
                reason=reason,
                detail=dict(detail),
            )
        )
