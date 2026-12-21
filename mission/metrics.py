"""Deterministic mission and perception benchmark metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class MissionMetrics:
    """Counters used to evaluate simulated mission behavior."""

    missions_completed: int = 0
    missions_failed: int = 0
    missions_cancelled: int = 0
    route_replans: int = 0
    persistent_alerts: int = 0
    rejected_false_positives: int = 0
    simulated_collisions: int = 0
    execution_latency_samples_s: list[float] = field(default_factory=list)

    @property
    def mission_completion_rate(self) -> float:
        finished = self.missions_completed + self.missions_failed + self.missions_cancelled
        return self.missions_completed / finished if finished else 0.0

    @property
    def mean_execution_latency_s(self) -> float:
        return sum(self.execution_latency_samples_s) / len(self.execution_latency_samples_s) if self.execution_latency_samples_s else 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "mission_completion_rate": self.mission_completion_rate,
            "route_replans": float(self.route_replans),
            "persistent_alerts": float(self.persistent_alerts),
            "rejected_false_positives": float(self.rejected_false_positives),
            "simulated_collisions": float(self.simulated_collisions),
            "mean_execution_latency_s": self.mean_execution_latency_s,
        }


@dataclass(frozen=True)
class MissionBenchmark:
    """Summary for a single deterministic mission run."""

    scenario_name: str
    status: str
    elapsed_s: float
    path_length_m: float
    direct_length_m: float
    replanning_events: int
    collision: bool
    false_trigger_rate: float
    latency_s: float
    obstacles_confirmed: int

    @property
    def route_efficiency(self) -> float:
        return self.direct_length_m / max(1e-9, self.path_length_m)

    def as_dict(self) -> dict[str, float | str]:
        return {
            "scenario": self.scenario_name,
            "status": self.status,
            "mission_completion": 1.0 if self.status == "completed" else 0.0,
            "route_efficiency": self.route_efficiency,
            "replanning_frequency": float(self.replanning_events),
            "simulated_collision_rate": 1.0 if self.collision else 0.0,
            "false_trigger_rate": self.false_trigger_rate,
            "mission_execution_latency_s": self.latency_s,
            "confirmed_obstacles": float(self.obstacles_confirmed),
        }


def aggregate_benchmarks(benchmarks: Iterable[MissionBenchmark]) -> dict[str, float]:
    """Average benchmark outputs across scenarios without fabricating runs."""
    items = list(benchmarks)
    if not items:
        return {}
    return {
        "mission_completion_rate": sum(b.as_dict()["mission_completion"] for b in items) / len(items),
        "mean_route_efficiency": sum(b.route_efficiency for b in items) / len(items),
        "mean_replanning_frequency": sum(float(b.as_dict()["replanning_frequency"]) for b in items) / len(items),
        "simulated_collision_rate": sum(1.0 if b.collision else 0.0 for b in items) / len(items),
        "mean_false_trigger_rate": sum(b.false_trigger_rate for b in items) / len(items),
        "mean_execution_latency_s": sum(b.latency_s for b in items) / len(items),
    }
