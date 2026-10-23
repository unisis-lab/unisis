"""Scene camera rendering and optional previews using Newton 1.6 sensors."""

from __future__ import annotations

import math
import os
import sys
import uuid
import warnings
from typing import Any

import numpy as np


class NewtonSceneCamera:
    def __init__(self, scene: Any, config: dict):
        self.scene = scene
        self.pos = self._vector(config, "pos", (0.0, -2.0, 1.0))
        lookat = self._vector(config, "lookat", (0.0, 0.0, 0.5))
        up = self._vector(config, "up", (0.0, 0.0, 1.0))
        forward = lookat - self.pos
        if np.linalg.norm(forward) < 1e-8:
            raise ValueError("Newton camera pos and lookat must differ")
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        if np.linalg.norm(right) < 1e-8:
            raise ValueError("Newton camera up must not be parallel to its view")
        right /= np.linalg.norm(right)
        self.rotation = np.column_stack((right, np.cross(right, forward), -forward))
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
        return value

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
        from newton.sensors import SensorTiledCamera

        model = self.scene.model
        sensor = SensorTiledCamera(model)
        sensor.default_render_config.enable_textures = True
        sensor.default_clear_data.clear_depth = -1.0
        rays = sensor.utils.compute_camera_rays_pinhole(
            self.width, self.height, camera_fovs=math.radians(self.fov)
        )
        # Start rays on the near plane so clipped foreground geometry cannot
        # occlude valid surfaces behind it. Newton depth is relative to this origin.
        ray_data = rays.numpy()
        directions = ray_data[..., 1, :]
        ray_data[..., 0, :] = directions * (self.near / -directions[..., 2, None])
        rays.assign(ray_data)
        sensor.default_render_config.max_distance = float(
            (self.far - self.near) / np.min(-directions[..., 2])
        )
        rotation = wp.quat_from_matrix(wp.mat33(self.rotation.astype(np.float32)))
        self.transforms = wp.array(
            [[wp.transform(wp.vec3(*self.pos), rotation)]],
            dtype=wp.transform,
            device=model.device,
        )
        self.rays = rays
        self.color = sensor.utils.create_color_image_output(self.width, self.height)
        # Forward depth also supplies the far-plane mask for RGB-only cameras.
        self.depth = sensor.utils.create_forward_depth_image_output(
            self.width, self.height
        )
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
        packed = self.color.numpy()[0, 0]
        rgb = np.stack(
            [(packed >> shift) & 0xFF for shift in (0, 8, 16)], axis=-1
        ).astype(np.uint8)
        raw_depth = self.depth.numpy()[0, 0]
        depth = raw_depth + self.near
        invalid = (raw_depth < 0) | (depth > self.far)
        rgb[invalid] = 0
        depth[invalid] = self.far
        if self.gui:
            self._show_preview(rgb, depth if want_depth else None)
        return {"rgb": rgb, "depth": depth if want_depth else None}
