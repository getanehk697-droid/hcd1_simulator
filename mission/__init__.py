"""Intelligent mission planning subsystem (software simulation only).

This package combines mission lifecycle management, confidence-gated decisions,
persistent perception, and simulated environmental scenarios.  It does not
interface with physical hardware or make flight-safety claims.
"""

from mission.arena import ArenaScenario, AwarenessArena
from mission.decision_engine import MissionDecisionEngine
from mission.decision_engine import MissionDecision
from mission.manager import MissionManager
from mission.metrics import MissionBenchmark, MissionMetrics
from mission.perception import PersistentObstacleTracker
from mission.state import (
    MissionEvent,
    MissionFailureReason,
    MissionProgress,
    MissionStatus,
    WaypointMission,
)

__all__ = [
    "ArenaScenario",
    "AwarenessArena",
    "MissionBenchmark",
    "MissionDecision",
    "MissionDecisionEngine",
    "MissionEvent",
    "MissionFailureReason",
    "MissionManager",
    "MissionMetrics",
    "MissionProgress",
    "MissionStatus",
    "PersistentObstacleTracker",
    "WaypointMission",
]
