"""Scene camera rendering and optional previews using Newton sensors."""

from __future__ import annotations

import math
import os
import sys
import uuid
import warnings
from typing import Any

import numpy as np

DEFAULT_LIGHT_DIRECTION = (0.0, -0.15, -1.0)


class NewtonSceneCamera:
    """Raytraced scene camera with an optional world-space directional light.

    ``light_direction=None`` retains ambient-only rendering. Passing
    ``"default"`` / ``"auto"`` or a finite nonzero 3-vector enables Newton's
    default white directional light; ``light_shadows`` defaults to false. This
    is independent of lights authored in imported MJCF assets.
    """

    def __init__(self, scene: Any, config: dict):
        self.scene = scene
        self.transforms = None
        self.set_pose(
            pos=config.get("pos", (0.0, -2.0, 1.0)),
            lookat=config.get("lookat", (0.0, 0.0, 0.5)),
            up=config.get("up", (0.0, 0.0, 1.0)),
        )
        self.light_direction = None
        self.light_shadows = bool(config.get("light_shadows", False))
        raw_direction = config.get("light_direction")
        if raw_direction is not None:
            if isinstance(raw_direction, str):
                preset = raw_direction.strip().lower()
                if preset not in ("default", "auto"):
                    raise ValueError(
                        "Newton camera light_direction must be 'default', 'auto', or three finite values"
                    )
                direction = np.asarray(DEFAULT_LIGHT_DIRECTION, dtype=np.float64)
            else:
                direction = self._vector(config, "light_direction", ())
            scale = float(np.max(np.abs(direction)))
            if scale == 0:
                raise ValueError("Newton camera light_direction must be nonzero")
            # Scale before normalizing to avoid overflow/underflow for finite inputs.
            direction /= scale
            self.light_direction = direction / np.linalg.norm(direction)
        res = config.get("res", (320, 240))
        if len(res) != 2 or any(int(v) != v or v <= 0 for v in res):
            raise ValueError("Newton camera res must contain two positive integers")
        self.width, self.height = map(int, res)
        self.fov = float(config.get("fov", 60.0))
        self.near = float(config.get("near", 0.05))
        self.far = float(config.get("far", 100.0))
        if not math.isfinite(self.fov) or not 0 < self.fov < 180:
            raise ValueError("Newton camera fov must be between 0 and 180 degrees")
        if not (math.isfinite(self.far) and 0 < self.near < self.far):
            raise ValueError(
                "Newton camera clipping planes must satisfy 0 < near < far"
            )
        self.gui = bool(config.get("GUI", False))
        self._window_title = f"Unisis - Newton Camera {uuid.uuid4().hex[:8]}"
        if config.get("debug", False):
            self._window_title += " (debug)"
        self._windows: set[str] = set()
        self.close()

    @staticmethod
    def _vector(config: dict, key: str, default: tuple) -> np.ndarray:
        value = np.asarray(config.get(key, default), dtype=np.float64)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError(f"Newton camera {key} must contain three finite values")
        return value.copy()

    def set_pose(self, *, pos: Any, lookat: Any, up: Any = (0.0, 0.0, 1.0)) -> None:
        """Update a world-frame camera pose without rebuilding its renderer.

        Like Genesis and MuJoCo cameras, local -Z looks forward and +Y is up.
        Callers can compose a robot-link camera mount into these world vectors.
        """
        values = {"pos": pos, "lookat": lookat, "up": up}
        position, target, vertical = (
            self._vector(values, key, ()) for key in ("pos", "lookat", "up")
        )
        forward = target - position
        if np.linalg.norm(forward) < 1e-8:
            raise ValueError("Newton camera pos and lookat must differ")
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, vertical)
        if np.linalg.norm(right) < 1e-8:
            raise ValueError("Newton camera up must not be parallel to its view")
        right /= np.linalg.norm(right)
        rotation = np.column_stack((right, np.cross(right, forward), -forward))
        # Validate before changing any part of an already initialized camera.
        self.pos, self.rotation = position, rotation
        if self.transforms is not None:
            self.transforms.assign(self._transform_data())

    def _transform_data(self) -> np.ndarray:
        import warp as wp

        quaternion = wp.quat_from_matrix(wp.mat33(self.rotation.astype(np.float32)))
        return np.asarray([list(self.pos) + list(quaternion)], dtype=np.float32)

    def close(self) -> None:
        if self._windows:
            import cv2

            for title in self._windows:
                try:
                    cv2.destroyWindow(title)
                except cv2.error:
                    pass  # The user may already have closed the preview.
            cv2.waitKey(1)
            self._windows.clear()
        self.sensor = None
        self.rays = None
        self.transforms = None
        self.color = None
        self.depth = None

    def _initialize(self) -> None:
        import warp as wp
        from newton.sensors import SensorCamera

        model = self.scene.model
        sensor = SensorCamera(model)
        sensor.default_render_config.enable_textures = True
        if self.light_direction is not None:
            sensor.default_render_config.enable_shadows = self.light_shadows
            sensor.create_default_light(
                enable_shadows=self.light_shadows,
                direction=wp.vec3f(*self.light_direction),
            )
        sensor.default_clear_data.clear_depth = -1.0
        rays = SensorCamera.compute_camera_rays_pinhole(
            self.width,
            self.height,
            fov=math.radians(self.fov),
            device=model.device,
        )
        # Start rays on the near plane so clipped foreground geometry cannot
        # occlude valid surfaces behind it. SensorCamera forward_depth_image
        # already includes this per-ray origin offset along the optical axis.
        ray_data = rays.numpy()
        directions = ray_data[..., 1, :]
        ray_data[..., 0, :] = directions * (self.near / -directions[..., 2, None])
        rays.assign(ray_data)
        sensor.default_render_config.max_distance = float(
            (self.far - self.near) / np.min(-directions[..., 2])
        )
        self.transforms = wp.array(
            self._transform_data(),
            dtype=wp.transform,
            device=model.device,
        )
        self.rays = rays
        self.color = sensor.allocate_image_color(1, self.width, self.height)
        # Forward depth also supplies the far-plane mask for RGB-only cameras.
        self.depth = sensor.allocate_image_depth_forward(1, self.width, self.height)
        self.sensor = sensor

    def _show_preview(self, rgb: np.ndarray, depth: np.ndarray | None) -> None:
        import cv2

        if not cv2.currentUIFramework() or (
            sys.platform.startswith("linux")
            and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        ):
            warnings.warn(
                "Newton camera GUI requested but no display is available; "
                "frames are still returned without a preview window.",
                UserWarning,
                stacklevel=2,
            )
            self.gui = False
            return
        images = {"RGB": np.ascontiguousarray(rgb[..., ::-1])}
        if depth is not None:
            low, high = float(depth.min()), float(depth.max())
            images["DEPTH"] = (
                (1.0 - (depth - low) / max(high - low, 1e-6)) * 255
            ).astype(np.uint8)
        for channel, image in images.items():
            title = f"{self._window_title} [{channel}]"
            cv2.imshow(title, image)
            self._windows.add(title)
        cv2.waitKey(1)

    def render(self, want_depth: bool) -> dict:
        scene = self.scene
        if not scene._built or scene.model is None or scene.state_0 is None:
            raise RuntimeError("Newton scene must be built before rendering a camera")
        if self.sensor is None:
            self._initialize()
        scene.model.bvh_refit_shapes(scene.state_0)
        scene.model.bvh_refit_particles(scene.state_0)
        self.sensor.update(
            scene.state_0,
            self.transforms,
            self.rays,
            color_image=self.color,
            forward_depth_image=self.depth,
        )
        packed = self.color.numpy()[0]
        rgb = np.stack(
            [(packed >> shift) & 0xFF for shift in (0, 8, 16)], axis=-1
        ).astype(np.uint8)
        raw_depth = self.depth.numpy()[0]
        depth = raw_depth.copy()
        invalid = (raw_depth < 0) | (depth > self.far)
        rgb[invalid] = 0
        depth[invalid] = self.far
        if self.gui:
            self._show_preview(rgb, depth if want_depth else None)
        return {"rgb": rgb, "depth": depth if want_depth else None}
