"""Confidence-gated mission decision engine for simulated route responses."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from mission.perception import ConfirmedObstacle
from mission.state import MissionFailureReason, MissionStatus


@dataclass(frozen=True)
class MissionContext:
    """Perception- and navigation-safe inputs to the decision engine."""

    timestamp: datetime
    step_index: int
    estimated_position_enu_m: tuple[float, float, float] | None
    navigation_confidence: float | None
    origin_locked: bool
    gps_available: bool
    camera_available: bool
    valid_sensor_count: int
    mission_status: MissionStatus
    current_waypoint: tuple[float, float, float] | None
    route_progress: float
    confirmed_obstacles: tuple[ConfirmedObstacle, ...]
    route_blocked: bool = False


@dataclass(frozen=True)
class MissionDecision:
    """A conservative, explainable simulated mission action."""

    action: str
    reason: str
    confidence: float
    failure_reason: MissionFailureReason = MissionFailureReason.NONE
    detail: tuple[tuple[str, float], ...] = ()


class MissionDecisionEngine:
    """Selects safe simulated mission actions without using ground truth."""

    def __init__(
        self,
        minimum_navigation_confidence: float = 0.45,
        minimum_obstacle_confidence: float = 0.55,
        minimum_sensors: int = 2,
        camera_recovery_steps: int = 8,
    ) -> None:
        if not 0.0 <= minimum_navigation_confidence <= 1.0:
            raise ValueError("minimum_navigation_confidence must be in [0.0, 1.0].")
        if not 0.0 <= minimum_obstacle_confidence <= 1.0:
            raise ValueError("minimum_obstacle_confidence must be in [0.0, 1.0].")
        self.minimum_navigation_confidence = minimum_navigation_confidence
        self.minimum_obstacle_confidence = minimum_obstacle_confidence
        self.minimum_sensors = minimum_sensors
        self.camera_recovery_steps = camera_recovery_steps
        self._camera_outage_steps = 0

    def reset(self) -> None:
        self._camera_outage_steps = 0

    def decide(self, context: MissionContext) -> MissionDecision:
        """Return the action for one simulation tick based only on estimates."""
        if not context.camera_available:
            self._camera_outage_steps += 1
        else:
            self._camera_outage_steps = 0

        detail = (
            ("navigation_confidence", context.navigation_confidence if context.navigation_confidence is not None else -1.0),
            ("valid_sensors", float(context.valid_sensor_count)),
            ("confirmed_obstacles", float(len(context.confirmed_obstacles))),
        )

        if context.mission_status in (MissionStatus.COMPLETED, MissionStatus.CANCELLED, MissionStatus.FAILED):
            return MissionDecision("HOLD", f"Mission is {context.mission_status.value}", 1.0, detail=detail)

        if not context.camera_available:
            if self._camera_outage_steps >= self.camera_recovery_steps:
                return MissionDecision(
                    "HOLD_FOR_RECOVERY",
                    "Camera unavailable beyond recovery threshold",
                    0.1,
                    MissionFailureReason.CAMERA_UNAVAILABLE,
                    detail,
                )
            return MissionDecision("HOLD", "Camera interrupted; retaining last safe hold", 0.2, detail=detail)

        if not context.origin_locked or context.estimated_position_enu_m is None:
            return MissionDecision(
                "HOLD",
                "ENU origin or estimated position unavailable",
                0.1,
                MissionFailureReason.LOCALIZATION_FAILED,
                detail,
            )

        confidence = context.navigation_confidence
        if confidence is None or confidence < self.minimum_navigation_confidence:
            return MissionDecision(
                "HOLD",
                "Navigation confidence below mission threshold",
                max(0.0, confidence if confidence is not None else 0.0),
                MissionFailureReason.NAVIGATION_UNCERTAIN,
                detail,
            )

        if context.valid_sensor_count < self.minimum_sensors:
            return MissionDecision(
                "HOLD",
                "Too few valid sensor channels",
                confidence,
                MissionFailureReason.SENSORS_UNAVAILABLE,
                detail,
            )

        if context.mission_status in (
            MissionStatus.AWAITING_RECOVERY,
            MissionStatus.HOLDING,
        ):
            return MissionDecision("RESUME", "Sensor/navigation availability recovered", confidence, detail=detail)

        if context.route_blocked:
            reliable = [
                obstacle
                for obstacle in context.confirmed_obstacles
                if obstacle.confidence >= self.minimum_obstacle_confidence
            ]
            if not reliable:
                return MissionDecision("CONTINUE", "Route alert lacks obstacle confidence", confidence, detail=detail)
            return MissionDecision("REPLAN", "Persistent confirmed obstacles block route", confidence, detail=detail)

        return MissionDecision("CONTINUE", "Navigation and perception satisfy thresholds", confidence, detail=detail)
