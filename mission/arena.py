"""Reproducible Awareness Arena scenarios and mission factories."""

from __future__ import annotations

import math
from dataclasses import dataclass

from mission.state import WaypointMission


@dataclass(frozen=True)
class ArenaScenario:
    """Declarative, reproducible environment scenario definition."""

    name: str
    description: str
    waypoints_enu_m: tuple[tuple[float, float, float], ...]
    scene_objects: tuple[dict[str, object], ...]
    mapped_obstacles: tuple[dict[str, object], ...]
    camera_visibility: float = 1.0
    camera_enabled: bool = True
    camera_noise_std: float = 3.5
    camera_depth_noise_std_m: float = 0.05
    camera_depth_dropout_probability: float = 0.01
    camera_object_dropout_probability: float = 0.0
    camera_frame_dropout_probability: float = 0.0
    camera_random_seed: int | None = 2026
    difficulty: float = 1.0
    gps_outage: bool = False
    wind_velocity_enu: tuple[float, float, float] = (0.0, 0.0, 0.0)
    turbulence_intensity: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.camera_visibility <= 1.0:
            raise ValueError("Arena camera visibility must be in [0, 1].")
        if (
            not math.isfinite(self.camera_noise_std)
            or self.camera_noise_std < 0.0
            or not math.isfinite(self.camera_depth_noise_std_m)
            or self.camera_depth_noise_std_m < 0.0
        ):
            raise ValueError("Arena camera noise values must be finite and non-negative.")
        for probability in (
            self.camera_depth_dropout_probability,
            self.camera_object_dropout_probability,
            self.camera_frame_dropout_probability,
        ):
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError("Arena camera dropout probabilities must be in [0, 1].")
        if self.camera_random_seed is not None and (
            isinstance(self.camera_random_seed, bool)
            or not isinstance(self.camera_random_seed, int)
            or self.camera_random_seed < 0
        ):
            raise ValueError("Arena camera seed must be a non-negative integer or None.")


class AwarenessArena:
    """Creates deterministic simulator environments and mission configurations."""

    SCENARIOS: dict[str, ArenaScenario] = {}

    @classmethod
    def register(cls, scenario: ArenaScenario) -> ArenaScenario:
        if scenario.name in cls.SCENARIOS:
            raise ValueError(f"Arena scenario already registered: {scenario.name}")
        cls.SCENARIOS[scenario.name] = scenario
        return scenario

    @classmethod
    def list_scenarios(cls) -> tuple[str, ...]:
        return tuple(sorted(cls.SCENARIOS))

    @classmethod
    def get_scenario(cls, name: str, difficulty: float | None = None) -> ArenaScenario:
        if name not in cls.SCENARIOS:
            raise KeyError(f"Unknown Arena scenario: {name}")
        scenario = cls.SCENARIOS[name]
        if difficulty is None:
            return scenario
        if not 0.0 <= difficulty <= 2.0:
            raise ValueError("Difficulty must be in [0.0, 2.0].")
        scale = difficulty / max(1e-9, scenario.difficulty)
        return ArenaScenario(
            name=scenario.name,
            description=scenario.description,
            waypoints_enu_m=scenario.waypoints_enu_m,
            scene_objects=tuple(cls._scaled_scene_objects(scenario.scene_objects, scale)),
            mapped_obstacles=tuple(cls._scaled_obstacles(scenario.mapped_obstacles, scale)),
            camera_visibility=max(0.2, min(1.0, scenario.camera_visibility * (2.0 - difficulty))),
            camera_enabled=scenario.camera_enabled,
            camera_noise_std=scenario.camera_noise_std,
            camera_depth_noise_std_m=scenario.camera_depth_noise_std_m,
            camera_depth_dropout_probability=scenario.camera_depth_dropout_probability,
            camera_object_dropout_probability=scenario.camera_object_dropout_probability,
            camera_frame_dropout_probability=scenario.camera_frame_dropout_probability,
            camera_random_seed=scenario.camera_random_seed,
            difficulty=difficulty,
            gps_outage=scenario.gps_outage,
            wind_velocity_enu=scenario.wind_velocity_enu,
            turbulence_intensity=scenario.turbulence_intensity,
        )

    @classmethod
    def create_mission(
        cls,
        name: str,
        difficulty: float | None = None,
    ) -> WaypointMission:
        scenario = cls.get_scenario(name, difficulty)
        return WaypointMission(
            name=f"{scenario.name}-d{scenario.difficulty:.1f}",
            waypoints_enu_m=scenario.waypoints_enu_m,
            scene_objects=scenario.scene_objects,
            obstacles=scenario.mapped_obstacles,
            scenario_name=scenario.name,
            difficulty=scenario.difficulty,
        )

    @staticmethod
    def _scaled_scene_objects(
        objects: tuple[dict[str, object], ...],
        scale: float,
    ) -> list[dict[str, object]]:
        scaled: list[dict[str, object]] = []
        for index, item in enumerate(objects):
            obj = dict(item)
            center = obj.get("center_enu_m")
            size = obj.get("size_wh_m")
            if isinstance(center, (list, tuple)) and len(center) == 3:
                direction = 1.0 if float(center[1]) >= 0.0 else -1.0
                obj["center_enu_m"] = (
                    float(center[0]) * scale,
                    float(center[1]) * (1.0 + 0.15 * (scale - 1.0) * direction),
                    float(center[2]),
                )
            if isinstance(size, (list, tuple)) and len(size) == 2:
                obj["size_wh_m"] = (float(size[0]) * scale, float(size[1]) * scale)
            obj["object_id"] = f"{obj.get('object_id', f'object-{index}')}-d{scale:.2f}"
            scaled.append(obj)
        return scaled

    @staticmethod
    def _scaled_obstacles(
        obstacles: tuple[dict[str, object], ...],
        scale: float,
    ) -> list[dict[str, object]]:
        scaled: list[dict[str, object]] = []
        for obstacle in obstacles:
            item = dict(obstacle)
            center = item.get("center_xy_m")
            if isinstance(center, (list, tuple)) and len(center) == 2:
                direction = 1.0 if float(center[1]) >= 0.0 else -1.0
                item["center_xy_m"] = (
                    float(center[0]) * scale,
                    float(center[1])
                    * (1.0 + 0.15 * (scale - 1.0) * direction),
                )
            if "radius_m" in item:
                item["radius_m"] = float(item["radius_m"]) * scale
            if "height_m" in item:
                item["height_m"] = float(item["height_m"]) * scale
            scaled.append(item)
        return scaled


AwarenessArena.register(
    ArenaScenario(
        name="open",
        description="Clear direct route with no scene obstacles.",
        waypoints_enu_m=((4.0, 0.0, 2.0), (4.0, 4.0, 2.0), (0.0, 4.0, 2.0)),
        scene_objects=(),
        mapped_obstacles=(),
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="static_field",
        description="Known static towers separated from the nominal route.",
        waypoints_enu_m=((5.0, 0.0, 2.0), (5.0, 4.0, 2.0), (0.0, 4.0, 2.0)),
        scene_objects=(
            {
                "object_id": "tower-1",
                "category": "tower",
                "center_enu_m": (2.0, 1.2, 1.8),
                "size_wh_m": (0.9, 2.4),
                "color_rgb": (215, 55, 50),
                "shape": "cylinder",
            },
            {
                "object_id": "box-1",
                "category": "obstacle_box",
                "center_enu_m": (4.0, 2.4, 1.3),
                "size_wh_m": (1.2, 1.2),
                "color_rgb": (220, 175, 45),
                "shape": "box",
            },
        ),
        mapped_obstacles=(
            {"center_xy_m": [2.0, 1.2], "radius_m": 0.6, "height_m": 5.0, "name": "tower-1"},
            {"center_xy_m": [4.0, 2.4], "radius_m": 0.7, "height_m": 5.0, "name": "box-1"},
        ),
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="narrow_passage",
        description="Tall obstacles leave a passage between the route waypoints.",
        waypoints_enu_m=((6.0, 0.0, 2.0), (6.0, 3.0, 2.0)),
        scene_objects=(
            {
                "object_id": "wall-left",
                "category": "tower",
                "center_enu_m": (3.0, 1.0, 1.8),
                "size_wh_m": (1.2, 2.6),
                "color_rgb": (215, 55, 50),
                "shape": "cylinder",
            },
            {
                "object_id": "wall-right",
                "category": "tower",
                "center_enu_m": (3.0, -1.0, 1.8),
                "size_wh_m": (1.2, 2.6),
                "color_rgb": (215, 55, 50),
                "shape": "cylinder",
            },
        ),
        mapped_obstacles=(
            {"center_xy_m": [3.0, 1.0], "radius_m": 0.7, "height_m": 5.0, "name": "wall-left"},
            {"center_xy_m": [3.0, -1.0], "radius_m": 0.7, "height_m": 5.0, "name": "wall-right"},
        ),
        difficulty=1.2,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="multiple_obstacles",
        description="Several static obstacles requiring lateral detours.",
        waypoints_enu_m=((6.0, 0.0, 2.0), (6.0, 4.0, 2.0), (0.0, 4.0, 2.0)),
        scene_objects=tuple(
            {
                "object_id": f"tower-{index + 1}",
                "category": "tower",
                "center_enu_m": (1.5 + 0.8 * index, -1.2 + 1.6 * index, 1.8),
                "size_wh_m": (0.8, 2.2),
                "color_rgb": (215, 55, 50),
                "shape": "cylinder",
            }
            for index in range(4)
        ),
        mapped_obstacles=tuple(
            {
                "center_xy_m": [1.5 + 0.8 * index, -1.2 + 1.6 * index],
                "radius_m": 0.55,
                "height_m": 5.0,
                "name": f"tower-{index + 1}",
            }
            for index in range(4)
        ),
        difficulty=1.3,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="moving_obstacle",
        description="A confirmed moving craft crosses the forward view.",
        waypoints_enu_m=((5.0, 0.0, 2.0), (5.0, 3.0, 2.0)),
        scene_objects=(
            {
                "object_id": "craft-1",
                "category": "moving_craft",
                "center_enu_m": (4.5, -0.8, 2.0),
                "size_wh_m": (1.0, 0.7),
                "color_rgb": (35, 95, 245),
                "velocity_enu_m_s": (0.0, 1.0, 0.0),
                "shape": "ellipse",
            },
        ),
        mapped_obstacles=(),
        difficulty=1.4,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="crossing_obstacle",
        description="A moving simulated object crosses the direct waypoint corridor.",
        waypoints_enu_m=((6.0, 0.0, 2.0),),
        scene_objects=(
            {
                "object_id": "crossing-craft",
                "category": "moving_craft",
                "center_enu_m": (3.5, -1.6, 2.0),
                "size_wh_m": (1.0, 0.7),
                "color_rgb": (35, 95, 245),
                "velocity_enu_m_s": (0.0, 0.55, 0.0),
                "shape": "ellipse",
            },
        ),
        mapped_obstacles=(),
        difficulty=1.4,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="visibility_reduction",
        description="Reduced visibility limits perception range and confidence.",
        waypoints_enu_m=((4.0, 0.0, 2.0), (4.0, 3.0, 2.0)),
        scene_objects=(
            {
                "object_id": "tower-1",
                "category": "tower",
                "center_enu_m": (3.2, 0.0, 1.8),
                "size_wh_m": (0.8, 2.4),
                "color_rgb": (215, 55, 50),
                "shape": "cylinder",
            },
        ),
        mapped_obstacles=(),
        camera_visibility=0.35,
        difficulty=1.5,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="camera_interruption",
        description="Camera initially disabled and then restored by the test harness.",
        waypoints_enu_m=((4.0, 0.0, 2.0), (4.0, 3.0, 2.0)),
        scene_objects=(
            {
                "object_id": "recovery-target",
                "category": "obstacle_box",
                "center_enu_m": (4.5, 0.0, 1.8),
                "size_wh_m": (0.9, 1.4),
                "color_rgb": (220, 175, 45),
                "shape": "box",
            },
        ),
        mapped_obstacles=(),
        camera_enabled=False,
        difficulty=1.6,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="sensor_interruption",
        description="Simulated GPS and camera interruptions exercise conservative mission holds.",
        waypoints_enu_m=((4.0, 0.0, 2.0),),
        scene_objects=(),
        mapped_obstacles=(),
        camera_enabled=False,
        gps_outage=True,
        difficulty=1.7,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="complex_environment",
        description="Mixed stationary and moving objects in a multi-waypoint course.",
        waypoints_enu_m=((5.0, 0.0, 2.0), (5.0, 3.5, 2.0), (0.0, 3.5, 2.0)),
        scene_objects=(
            {
                "object_id": "complex-tower",
                "category": "tower",
                "center_enu_m": (2.5, 0.8, 1.8),
                "size_wh_m": (0.9, 2.4),
                "color_rgb": (215, 55, 50),
                "shape": "cylinder",
            },
            {
                "object_id": "complex-box",
                "category": "obstacle_box",
                "center_enu_m": (4.0, 2.3, 1.5),
                "size_wh_m": (1.2, 1.3),
                "color_rgb": (220, 175, 45),
                "shape": "box",
            },
            {
                "object_id": "complex-craft",
                "category": "moving_craft",
                "center_enu_m": (3.0, -1.2, 2.0),
                "size_wh_m": (0.9, 0.6),
                "color_rgb": (35, 95, 245),
                "velocity_enu_m_s": (0.0, 0.4, 0.0),
                "shape": "ellipse",
            },
        ),
        mapped_obstacles=(
            {"center_xy_m": [2.5, 0.8], "radius_m": 0.6, "height_m": 5.0, "name": "complex-tower"},
            {"center_xy_m": [4.0, 2.3], "radius_m": 0.7, "height_m": 5.0, "name": "complex-box"},
        ),
        difficulty=1.6,
        wind_velocity_enu=(0.2, -0.1, 0.0),
        turbulence_intensity=0.15,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="no_valid_route",
        description="A mapped obstacle completely blocks the only mission corridor.",
        waypoints_enu_m=((4.0, 0.0, 2.0), (8.0, 0.0, 2.0)),
        scene_objects=(
            {
                "object_id": "blocker",
                "category": "tower",
                "center_enu_m": (5.0, 0.0, 1.8),
                "size_wh_m": (0.7, 2.4),
                "color_rgb": (215, 55, 50),
                "shape": "cylinder",
            },
        ),
        mapped_obstacles=(),
        difficulty=1.8,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="crossing_pair",
        description="Two moving objects cross paths to test one-to-one tracking association.",
        waypoints_enu_m=((5.0, 0.0, 2.0), (5.0, 2.0, 2.0)),
        scene_objects=(
            {
                "object_id": "crossing-left",
                "category": "moving_craft",
                "center_enu_m": (4.0, -1.4, 2.0),
                "size_wh_m": (0.8, 0.6),
                "color_rgb": (35, 95, 245),
                "velocity_enu_m_s": (0.0, 0.7, 0.0),
                "shape": "ellipse",
            },
            {
                "object_id": "crossing-right",
                "category": "moving_craft",
                "center_enu_m": (4.0, 1.4, 2.0),
                "size_wh_m": (0.8, 0.6),
                "color_rgb": (35, 95, 245),
                "velocity_enu_m_s": (0.0, -0.7, 0.0),
                "shape": "ellipse",
            },
        ),
        mapped_obstacles=(),
        difficulty=1.6,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="partial_occlusion",
        description="A near object partially covers a farther object in the camera observation.",
        waypoints_enu_m=((4.0, 0.0, 2.0), (4.0, 2.0, 2.0)),
        scene_objects=(
            {
                "object_id": "occluded-tower",
                "category": "tower",
                "center_enu_m": (5.0, 0.0, 1.8),
                "size_wh_m": (1.0, 2.4),
                "color_rgb": (215, 55, 50),
                "shape": "box",
            },
            {
                "object_id": "occluding-craft",
                "category": "moving_craft",
                "center_enu_m": (3.4, 0.0, 1.8),
                "size_wh_m": (0.8, 0.8),
                "color_rgb": (35, 95, 245),
                "shape": "ellipse",
            },
        ),
        mapped_obstacles=(),
        difficulty=1.5,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="intermittent_observations",
        description="Repeatable synthetic frame, object, and depth interruptions with noisy readings.",
        waypoints_enu_m=((4.0, 0.0, 2.0), (4.0, 2.5, 2.0)),
        scene_objects=(
            {
                "object_id": "intermittent-target",
                "category": "tower",
                "center_enu_m": (4.5, 0.2, 1.8),
                "size_wh_m": (0.8, 2.2),
                "color_rgb": (215, 55, 50),
                "shape": "box",
            },
        ),
        mapped_obstacles=(),
        camera_noise_std=7.0,
        camera_depth_noise_std_m=0.2,
        camera_depth_dropout_probability=0.2,
        camera_object_dropout_probability=0.15,
        camera_frame_dropout_probability=0.15,
        camera_random_seed=1907,
        difficulty=1.7,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="viewpoint_sweep",
        description="Repeated observations from waypoints with different drone viewpoints.",
        waypoints_enu_m=(
            (2.0, -1.5, 2.0),
            (2.0, 1.5, 2.0),
            (0.0, 1.5, 2.0),
        ),
        scene_objects=(
            {
                "object_id": "viewpoint-target",
                "category": "obstacle_box",
                "center_enu_m": (4.0, 0.0, 1.6),
                "size_wh_m": (1.1, 1.5),
                "color_rgb": (220, 175, 45),
                "shape": "box",
            },
        ),
        mapped_obstacles=(),
        difficulty=1.5,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="enter_leave_view",
        description="A moving target enters and later exits the camera field of view.",
        waypoints_enu_m=((4.0, 0.0, 2.0), (4.0, 2.0, 2.0)),
        scene_objects=(
            {
                "object_id": "enter-leave-target",
                "category": "moving_craft",
                "center_enu_m": (4.0, -3.5, 2.0),
                "size_wh_m": (0.8, 0.6),
                "color_rgb": (35, 95, 245),
                "velocity_enu_m_s": (0.0, 0.8, 0.0),
                "shape": "ellipse",
            },
        ),
        mapped_obstacles=(),
        difficulty=1.5,
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="stationary_drone_static_objects",
        description="A stationary observation of multiple static objects at known synthetic ranges.",
        waypoints_enu_m=((4.0, 0.0, 2.0),),
        scene_objects=(
            {
                "object_id": "near-static",
                "category": "obstacle_box",
                "center_enu_m": (3.5, 0.8, 1.8),
                "size_wh_m": (0.8, 1.2),
                "color_rgb": (220, 175, 45),
                "shape": "box",
            },
            {
                "object_id": "far-static",
                "category": "tower",
                "center_enu_m": (8.0, -1.0, 1.8),
                "size_wh_m": (1.2, 2.0),
                "color_rgb": (215, 55, 50),
                "shape": "box",
            },
        ),
        mapped_obstacles=(),
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="moving_drone_static_objects",
        description="A moving simulated viewpoint observes stationary targets.",
        waypoints_enu_m=((2.0, -1.0, 2.0), (3.0, 1.0, 2.0), (0.0, 2.0, 2.0)),
        scene_objects=(
            {
                "object_id": "viewpoint-static",
                "category": "obstacle_box",
                "center_enu_m": (6.0, 0.5, 1.8),
                "size_wh_m": (1.0, 1.5),
                "color_rgb": (220, 175, 45),
                "shape": "box",
            },
        ),
        mapped_obstacles=(),
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="stationary_drone_moving_objects",
        description="Moving objects pass through a fixed simulated camera view.",
        waypoints_enu_m=((4.0, 0.0, 2.0),),
        scene_objects=(
            {
                "object_id": "moving-left",
                "category": "moving_craft",
                "center_enu_m": (5.0, -1.2, 2.0),
                "size_wh_m": (0.9, 0.6),
                "color_rgb": (35, 95, 245),
                "velocity_enu_m_s": (0.0, 0.5, 0.0),
                "shape": "ellipse",
            },
            {
                "object_id": "moving-right",
                "category": "moving_craft",
                "center_enu_m": (7.0, 1.5, 2.0),
                "size_wh_m": (0.7, 0.5),
                "color_rgb": (35, 95, 245),
                "velocity_enu_m_s": (0.0, -0.35, 0.0),
                "shape": "ellipse",
            },
        ),
        mapped_obstacles=(),
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="moving_drone_moving_objects",
        description="A moving simulated viewpoint observes multiple independently moving objects.",
        waypoints_enu_m=((2.0, 0.0, 2.0), (4.0, 1.0, 2.0), (2.0, 2.0, 2.0)),
        scene_objects=(
            {
                "object_id": "moving-crossing-a",
                "category": "moving_craft",
                "center_enu_m": (5.0, -1.1, 2.0),
                "size_wh_m": (0.8, 0.6),
                "color_rgb": (35, 95, 245),
                "velocity_enu_m_s": (0.0, 0.45, 0.0),
                "shape": "ellipse",
            },
            {
                "object_id": "moving-crossing-b",
                "category": "moving_craft",
                "center_enu_m": (5.0, 1.1, 2.0),
                "size_wh_m": (1.0, 0.7),
                "color_rgb": (35, 95, 245),
                "velocity_enu_m_s": (0.0, -0.35, 0.0),
                "shape": "ellipse",
            },
        ),
        mapped_obstacles=(),
    )
)

AwarenessArena.register(
    ArenaScenario(
        name="distance_size_orientation",
        description="Targets at multiple ranges, sizes, and yaw orientations; only projected extents are observable.",
        waypoints_enu_m=((4.0, 0.0, 2.0),),
        scene_objects=(
            {
                "object_id": "near-small",
                "category": "obstacle_box",
                "center_enu_m": (3.5, -0.7, 1.8),
                "size_wh_m": (0.6, 0.8),
                "color_rgb": (220, 175, 45),
                "shape": "box",
                "orientation_yaw_rad": 0.0,
            },
            {
                "object_id": "mid-medium",
                "category": "obstacle_box",
                "center_enu_m": (7.0, 0.8, 1.8),
                "size_wh_m": (1.2, 1.5),
                "color_rgb": (220, 175, 45),
                "shape": "box",
                "orientation_yaw_rad": 0.55,
            },
            {
                "object_id": "far-large",
                "category": "tower",
                "center_enu_m": (11.0, 0.0, 1.8),
                "size_wh_m": (1.8, 2.5),
                "color_rgb": (215, 55, 50),
                "shape": "box",
                "orientation_yaw_rad": 1.0,
            },
        ),
        mapped_obstacles=(),
        difficulty=1.0,
    )
)
