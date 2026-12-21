"""Simulated forward-facing RGB camera rendering virtual obstacles and moving objects."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from simulator.drone_model import DroneState
from simulator.physics import mat_t_vec_mul, rotation_matrix_body_to_world


@dataclass
class SceneObject:
    """Virtual object in ENU coordinates for camera rendering and test evaluation."""

    object_id: str
    category: str  # "tower", "obstacle_box", "moving_craft"
    center_enu_m: tuple[float, float, float]
    size_wh_m: tuple[float, float]  # (width_m, height_m)
    color_rgb: tuple[int, int, int]
    velocity_enu_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    shape: str = "box"  # "box", "cylinder", "ellipse"
    orientation_yaw_rad: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.orientation_yaw_rad):
            raise ValueError("Object orientation must be finite.")


@dataclass
class CameraConfig:
    """Configurable RGB and synthetic depth-camera parameters."""

    width: int = 240
    height: int = 160
    fov_deg: float = 70.0
    max_range_m: float = 20.0
    brightness: float = 1.0  # 0.2 (dark) .. 1.5 (bright)
    visibility: float = 1.0  # 0.2 (dense fog) .. 1.0 (clear)
    noise_std: float = 3.5
    enabled: bool = True
    random_seed: int | None = 2026
    depth_enabled: bool = True
    depth_noise_std_m: float = 0.05
    depth_dropout_probability: float = 0.01
    object_dropout_probability: float = 0.0
    frame_dropout_probability: float = 0.0

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Camera dimensions must be positive.")
        if not math.isfinite(self.fov_deg) or not 0.0 < self.fov_deg < 180.0:
            raise ValueError("Camera field of view must be between 0 and 180 degrees.")
        if not math.isfinite(self.max_range_m) or self.max_range_m <= 0.0:
            raise ValueError("Camera range must be finite and positive.")
        if not math.isfinite(self.brightness) or self.brightness <= 0.0:
            raise ValueError("Camera brightness must be finite and positive.")
        if not math.isfinite(self.visibility) or not 0.0 <= self.visibility <= 1.0:
            raise ValueError("Camera visibility must be in [0, 1].")
        if not math.isfinite(self.noise_std) or self.noise_std < 0.0:
            raise ValueError("RGB noise must be finite and non-negative.")
        if not math.isfinite(self.depth_noise_std_m) or self.depth_noise_std_m < 0.0:
            raise ValueError("Depth noise must be finite and non-negative.")
        if self.random_seed is not None and (
            isinstance(self.random_seed, bool)
            or not isinstance(self.random_seed, int)
            or self.random_seed < 0
        ):
            raise ValueError("Camera random_seed must be a non-negative integer or None.")
        for probability in (
            self.depth_dropout_probability,
            self.object_dropout_probability,
            self.frame_dropout_probability,
        ):
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError("Camera dropout probabilities must be in [0, 1].")


@dataclass(frozen=True)
class CameraFrame:
    """Raw simulated camera frame (no ground-truth labels attached)."""

    frame_id: int
    timestamp: datetime
    image_rgb: np.ndarray
    fov_deg: float
    is_simulated: bool = True
    valid: bool = True
    depth_m: np.ndarray | None = None
    depth_noise_std_m: float | None = None


@dataclass(frozen=True)
class GroundTruthBox:
    """Test-only ground-truth projection used strictly for evaluating detector accuracy."""

    object_id: str
    category: str
    bbox_xyxy: tuple[int, int, int, int]
    range_m: float


class SimulatedCamera:
    """Renders forward-facing RGB frames from drone pose and virtual scene objects."""

    def __init__(
        self,
        config: CameraConfig | None = None,
        scene_objects: list[SceneObject] | None = None,
    ) -> None:
        self.config = config or CameraConfig()
        self.scene_objects: list[SceneObject] = list(scene_objects) if scene_objects is not None else [
            SceneObject(
                object_id="tower-1",
                category="tower",
                center_enu_m=(4.5, 0.6, 1.8),
                size_wh_m=(1.0, 2.4),
                color_rgb=(215, 55, 50),
                shape="cylinder",
            ),
            SceneObject(
                object_id="box-1",
                category="obstacle_box",
                center_enu_m=(6.0, -2.3, 1.5),
                size_wh_m=(1.3, 1.3),
                color_rgb=(220, 175, 45),
                shape="box",
            ),
            SceneObject(
                object_id="craft-1",
                category="moving_craft",
                center_enu_m=(5.2, -0.9, 2.3),
                size_wh_m=(1.0, 0.7),
                color_rgb=(35, 95, 245),
                velocity_enu_m_s=(0.0, 0.12, 0.0),
                shape="ellipse",
            ),
        ]
        self._frame_id = 0
        self._initial_scene_positions = tuple(
            obj.center_enu_m for obj in self.scene_objects
        )
        self._rng = np.random.default_rng(self.config.random_seed)
        depth_seed = (
            self.config.random_seed + 1
            if self.config.random_seed is not None
            else None
        )
        self._depth_rng = np.random.default_rng(depth_seed)

    def reset(self) -> None:
        self._frame_id = 0
        for obj, position in zip(self.scene_objects, self._initial_scene_positions):
            obj.center_enu_m = position
        self._rng = np.random.default_rng(self.config.random_seed)
        depth_seed = (
            self.config.random_seed + 1
            if self.config.random_seed is not None
            else None
        )
        self._depth_rng = np.random.default_rng(depth_seed)

    def set_scene_objects(self, scene_objects: list[SceneObject]) -> None:
        """Replace the simulated scene and establish reset positions."""
        self.scene_objects = list(scene_objects)
        self._initial_scene_positions = tuple(
            obj.center_enu_m for obj in self.scene_objects
        )
        self.reset()

    def step_scene(self, dt_s: float) -> None:
        """Advance moving scene objects."""
        for obj in self.scene_objects:
            vx, vy, vz = obj.velocity_enu_m_s
            if vx != 0.0 or vy != 0.0 or vz != 0.0:
                cx, cy, cz = obj.center_enu_m
                obj.center_enu_m = (cx + vx * dt_s, cy + vy * dt_s, max(0.5, cz + vz * dt_s))

    def _project_object(
        self,
        obj: SceneObject,
        drone_state: DroneState,
    ) -> tuple[int, int, int, int, float] | None:
        """Project a 3D ENU object into image (x1, y1, x2, y2, depth_m)."""
        roll, pitch, yaw = drone_state.orientation_rpy_rad
        rot_bw = rotation_matrix_body_to_world(roll, pitch, yaw)
        px, py, pz = drone_state.position_enu_m
        ox, oy, oz = obj.center_enu_m

        rel_world = (ox - px, oy - py, oz - pz)
        # Body frame: +X forward, +Y left, +Z up
        bx, by, bz = mat_t_vec_mul(rot_bw, rel_world)
        if bx <= 0.6 or bx > self.config.max_range_m:
            return None

        w, h = self.config.width, self.config.height
        focal = (w * 0.5) / math.tan(math.radians(self.config.fov_deg * 0.5))

        # Project the four corners of a thin, vertically aligned rectangle.
        width_axis = (
            math.sin(obj.orientation_yaw_rad),
            math.cos(obj.orientation_yaw_rad),
            0.0,
        )
        half_width, half_height = obj.size_wh_m[0] * 0.5, obj.size_wh_m[1] * 0.5
        projected_x: list[float] = []
        projected_y: list[float] = []
        for width_sign in (-1.0, 1.0):
            for height_sign in (-1.0, 1.0):
                corner_world = (
                    ox + width_sign * half_width * width_axis[0],
                    oy + width_sign * half_width * width_axis[1],
                    oz + height_sign * half_height,
                )
                corner_relative = (
                    corner_world[0] - px,
                    corner_world[1] - py,
                    corner_world[2] - pz,
                )
                corner_body = mat_t_vec_mul(rot_bw, corner_relative)
                corner_forward, corner_left, corner_up = corner_body
                if corner_forward <= 0.1:
                    return None
                projected_x.append(w * 0.5 - corner_left / corner_forward * focal)
                projected_y.append(h * 0.5 - corner_up / corner_forward * focal)

        x1 = int(round(min(projected_x)))
        x2 = int(round(max(projected_x)))
        y1 = int(round(min(projected_y)))
        y2 = int(round(max(projected_y)))

        if x2 < 0 or x1 >= w or y2 < 0 or y1 >= h:
            return None

        return (max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2), bx)

    def compute_ground_truth_boxes(self, drone_state: DroneState) -> list[GroundTruthBox]:
        """Test-only helper returning projected ground-truth boxes."""
        if not self.config.enabled:
            return []
        gt: list[GroundTruthBox] = []
        for obj in self.scene_objects:
            proj = self._project_object(obj, drone_state)
            if proj is not None:
                x1, y1, x2, y2, depth = proj
                if (x2 - x1 + 1) >= 4 and (y2 - y1 + 1) >= 4:
                    gt.append(
                        GroundTruthBox(
                            object_id=obj.object_id,
                            category=obj.category,
                            bbox_xyxy=(x1, y1, x2, y2),
                            range_m=depth,
                        )
                    )
        return gt

    def capture(self, drone_state: DroneState, timestamp: datetime | None = None) -> CameraFrame:
        """Render a raw RGB frame from the drone's forward-facing perspective."""
        self._frame_id += 1
        ts = timestamp or datetime.now(timezone.utc)
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError("Camera timestamps must be timezone-aware.")

        if not self.config.enabled:
            return CameraFrame(
                frame_id=self._frame_id,
                timestamp=ts,
                image_rgb=np.zeros((0, 0, 3), dtype=np.uint8),
                fov_deg=self.config.fov_deg,
                is_simulated=True,
                valid=False,
            )

        if (
            self.config.frame_dropout_probability > 0.0
            and self._rng.random() < self.config.frame_dropout_probability
        ):
            return CameraFrame(
                frame_id=self._frame_id,
                timestamp=ts,
                image_rgb=np.zeros((0, 0, 3), dtype=np.uint8),
                fov_deg=self.config.fov_deg,
                is_simulated=True,
                valid=False,
            )

        w, h = self.config.width, self.config.height
        depth_m = (
            np.full((h, w), np.nan, dtype=np.float32)
            if self.config.depth_enabled
            else None
        )
        # Horizon shifts with pitch
        pitch = drone_state.orientation_rpy_rad[1]
        focal = (w * 0.5) / math.tan(math.radians(self.config.fov_deg * 0.5))
        horizon_y = int(max(0, min(h, h * 0.5 + math.tan(pitch) * focal)))

        img = np.zeros((h, w, 3), dtype=np.float32)
        # Sky & ground backgrounds
        img[:horizon_y, :, :] = np.array([95.0, 145.0, 200.0], dtype=np.float32)
        img[horizon_y:, :, :] = np.array([62.0, 82.0, 62.0], dtype=np.float32)

        # Depth-sort objects far-to-near
        projected: list[tuple[float, SceneObject, int, int, int, int]] = []
        for obj in self.scene_objects:
            proj = self._project_object(obj, drone_state)
            if proj is not None:
                x1, y1, x2, y2, depth = proj
                projected.append((depth, obj, x1, y1, x2, y2))
        projected.sort(key=lambda item: item[0], reverse=True)

        fog_color = np.array([155.0, 165.0, 175.0], dtype=np.float32)
        vis = max(0.15, min(1.0, self.config.visibility))

        for depth, obj, x1, y1, x2, y2 in projected:
            if (
                self.config.object_dropout_probability > 0.0
                and self._rng.random() < self.config.object_dropout_probability
            ):
                continue
            # Atmospheric attenuation by visibility & range
            atten = math.exp(-(1.0 - vis) * depth * 0.22)
            base_col = np.array(obj.color_rgb, dtype=np.float32)
            col = atten * base_col + (1.0 - atten) * fog_color

            if obj.shape == "ellipse":
                yy, xx = np.ogrid[y1 : y2 + 1, x1 : x2 + 1]
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                rx = max(1.0, 0.5 * (x2 - x1 + 1))
                ry = max(1.0, 0.5 * (y2 - y1 + 1))
                mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
                patch = img[y1 : y2 + 1, x1 : x2 + 1]
                patch[mask] = col
                if depth_m is not None:
                    depth_m[y1 : y2 + 1, x1 : x2 + 1][mask] = depth
            else:
                img[y1 : y2 + 1, x1 : x2 + 1] = col
                if depth_m is not None:
                    depth_m[y1 : y2 + 1, x1 : x2 + 1] = depth

        # Apply brightness & sensor noise
        img = img * max(0.15, min(1.6, self.config.brightness))
        if self.config.noise_std > 0.0:
            noise = self._rng.normal(0.0, self.config.noise_std, size=img.shape)
            img = img + noise

        if depth_m is not None:
            valid_depth = np.isfinite(depth_m)
            if self.config.depth_noise_std_m > 0.0 and valid_depth.any():
                depth_noise = self._depth_rng.normal(
                    0.0,
                    self.config.depth_noise_std_m,
                    size=depth_m.shape,
                ).astype(np.float32)
                depth_m[valid_depth] += depth_noise[valid_depth]
                depth_m[valid_depth] = np.maximum(depth_m[valid_depth], 0.01)
            if self.config.depth_dropout_probability > 0.0:
                drop_mask = (
                    self._depth_rng.random(depth_m.shape)
                    < self.config.depth_dropout_probability
                )
                depth_m[drop_mask] = np.nan

        img_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
        return CameraFrame(
            frame_id=self._frame_id,
            timestamp=ts,
            image_rgb=img_u8,
            fov_deg=self.config.fov_deg,
            is_simulated=True,
            valid=True,
            depth_m=depth_m,
            depth_noise_std_m=(
                self.config.depth_noise_std_m if depth_m is not None else None
            ),
        )
