"""Validated JSON documents for simulation-only waypoint missions."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from mission.state import WaypointMission

MISSION_FILE_VERSION = 1


@dataclass(frozen=True)
class MissionDocument:
    """Portable mission-editor data; scene objects remain selected in the Arena."""

    name: str
    scenario_name: str
    difficulty: float
    waypoints_enu_m: tuple[tuple[float, float, float], ...]


class MissionFileError(ValueError):
    """Raised when a mission file is unreadable or fails schema validation."""


def save_mission_file(path: Path, mission: MissionDocument) -> None:
    """Save validated mission-editor data as human-readable JSON."""
    if not isinstance(mission, MissionDocument):
        raise TypeError("mission must be a MissionDocument.")
    _validate_document(mission)
    payload = {
        "version": MISSION_FILE_VERSION,
        "name": mission.name,
        "scenario_name": mission.scenario_name,
        "difficulty": mission.difficulty,
        "waypoints_enu_m": [list(waypoint) for waypoint in mission.waypoints_enu_m],
    }
    try:
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except OSError as error:
        raise MissionFileError(f"Could not save mission file: {error}") from error


def load_mission_file(path: Path) -> MissionDocument:
    """Load a versioned mission file and reject unknown or invalid fields."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MissionFileError(f"Could not load mission file: {error}") from error
    expected = {
        "version",
        "name",
        "scenario_name",
        "difficulty",
        "waypoints_enu_m",
    }
    if not isinstance(payload, dict) or set(payload) != expected:
        raise MissionFileError("Mission file has missing or unexpected fields.")
    if (
        isinstance(payload["version"], bool)
        or payload["version"] != MISSION_FILE_VERSION
    ):
        raise MissionFileError("Unsupported mission file version.")
    raw_waypoints = payload["waypoints_enu_m"]
    if not isinstance(raw_waypoints, list):
        raise MissionFileError("waypoints_enu_m must be a JSON array.")
    waypoints: list[tuple[float, float, float]] = []
    for index, point in enumerate(raw_waypoints):
        if not isinstance(point, list) or len(point) != 3:
            raise MissionFileError(f"Waypoint {index} must be a three-value array.")
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            for value in point
        ):
            raise MissionFileError(f"Waypoint {index} must contain finite numbers.")
        waypoints.append(tuple(float(value) for value in point))
    if not isinstance(payload["name"], str) or not isinstance(payload["scenario_name"], str):
        raise MissionFileError("Mission name and scenario_name must be strings.")
    difficulty = payload["difficulty"]
    if (
        not isinstance(difficulty, (int, float))
        or isinstance(difficulty, bool)
        or not math.isfinite(difficulty)
    ):
        raise MissionFileError("Mission difficulty must be a finite number.")
    mission = MissionDocument(
        name=payload["name"],
        scenario_name=payload["scenario_name"],
        difficulty=float(difficulty),
        waypoints_enu_m=tuple(waypoints),
    )
    _validate_document(mission)
    return mission


def _validate_document(mission: MissionDocument) -> None:
    if not mission.name.strip() or not mission.scenario_name.strip():
        raise MissionFileError("Mission name and scenario are required.")
    try:
        WaypointMission(
            name=mission.name,
            scenario_name=mission.scenario_name,
            difficulty=mission.difficulty,
            waypoints_enu_m=mission.waypoints_enu_m,
        )
    except (TypeError, ValueError) as error:
        raise MissionFileError(f"Mission data is invalid: {error}") from error
