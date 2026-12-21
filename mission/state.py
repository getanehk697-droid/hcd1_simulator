"""Immutable mission state and event types for intelligent mission planning."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class MissionStatus(str, Enum):
    """Lifecycle states for a simulated waypoint mission."""

    IDLE = "idle"
    ACTIVE = "active"
    HOLDING = "holding"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    FAILED = "failed"
    AWAITING_RECOVERY = "awaiting_recovery"


class MissionFailureReason(str, Enum):
    """Explicit reasons a simulated mission can stop making progress."""

    NONE = "none"
    CAMERA_UNAVAILABLE = "camera_unavailable"
    NAVIGATION_UNCERTAIN = "navigation_uncertain"
    SENSORS_UNAVAILABLE = "sensors_unavailable"
    NO_VALID_ROUTE = "no_valid_route"
    LOCALIZATION_FAILED = "localization_failed"
    INTERNAL_ERROR = "internal_error"


@dataclass(frozen=True)
class ConfirmedObstacle:
    """Persistent, perception-derived obstacle used by route planning."""

    track_id: int
    center_xy_m: tuple[float, float]
    radius_m: float
    height_m: float
    confidence: float
    frames_seen: int
    last_seen: datetime
    category: str


@dataclass(frozen=True)
class MissionEvent:
    """Chronological audit entry for decisions, replans, and failures."""

    timestamp: datetime
    step_index: int
    kind: str
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WaypointMission:
    """Configuration for an ordered, obstacle-aware waypoint mission."""

    name: str
    waypoints_enu_m: tuple[tuple[float, float, float], ...]
    arrival_radius_m: float = 0.55
    safety_radius_m: float = 1.25
    max_replanning_events: int = 24
    recovery_steps: int = 8
    scene_objects: tuple[dict[str, Any], ...] = ()
    obstacles: tuple[dict[str, Any], ...] = ()
    scenario_name: str = "custom"
    difficulty: float = 1.0

    def __post_init__(self) -> None:
        if not self.waypoints_enu_m:
            raise ValueError("A mission requires at least one waypoint.")
        if len(self.waypoints_enu_m) > 32:
            raise ValueError("A mission may not contain more than 32 waypoints.")
        for index, waypoint in enumerate(self.waypoints_enu_m):
            if len(waypoint) != 3 or any(not isinstance(v, (int, float)) for v in waypoint):
                raise ValueError(f"Waypoint {index} must be three numeric ENU coordinates.")
            if any(v != v or v in (float("inf"), float("-inf")) for v in waypoint):
                raise ValueError(f"Waypoint {index} coordinates must be finite.")
        if self.arrival_radius_m <= 0.0 or self.safety_radius_m <= 0.0:
            raise ValueError("Arrival and safety radii must be positive.")
        if not 0.0 <= self.difficulty <= 2.0:
            raise ValueError("Mission difficulty must be in [0.0, 2.0].")


@dataclass(frozen=True)
class MissionProgress:
    """Current mission status, waypoint order, route, and arrival state."""

    status: MissionStatus
    current_waypoint_index: int
    next_waypoint_index: int | None
    current_waypoint: tuple[float, float, float] | None
    next_waypoint: tuple[float, float, float] | None
    distance_to_waypoint_m: float
    waypoint_progress: float
    route_progress: float
    total_waypoints: int
    planned_route: tuple[tuple[float, float, float], ...]
    elapsed_s: float
    completion_ratio: float = 0.0
    failure_reason: MissionFailureReason = MissionFailureReason.NONE
    confirmed_obstacles: tuple[ConfirmedObstacle, ...] = ()
