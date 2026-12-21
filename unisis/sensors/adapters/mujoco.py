"""MuJoCo / libero_mujoco RGB camera / tactile adapters."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional

import numpy as np

from unisis.sensors.compat import (
    UnisisNoopSensor,
    empty_camera_output,
    empty_tactile_output,
)

logger = logging.getLogger(__name__)


class _MuJoCoSceneCamera:
    """Lazy-initialized MuJoCo offscreen scene camera."""

    def __init__(self, scene: Any, config: Dict[str, Any]) -> None:
        self.scene = scene
        self.config = dict(config or {})
        self._renderer: Any = None
        self._mjv_cam: Any = None
        if hasattr(scene, "_scene_cameras") and isinstance(scene._scene_cameras, list):
            scene._scene_cameras.append(self)

    def _apply_pose_to_cam(self, cam: Any, pos: Any, lookat: Any) -> None:
        p = np.asarray(pos, dtype=float)
        tgt = np.asarray(lookat, dtype=float)
        dist = float(np.linalg.norm(p - tgt))
        cam.lookat[:] = tgt[:3]
        cam.distance = max(dist, 1e-3)
        if dist > 1e-6:
            # MuJoCo free camera convention: azimuth in deg from +X toward +Y,
            # elevation in deg from XY plane toward +Z (camera looks from pos to lookat).
            to_target = tgt - p
            xy = math.hypot(float(to_target[0]), float(to_target[1]))
            cam.azimuth = math.degrees(math.atan2(float(to_target[1]), float(to_target[0])))
            cam.elevation = math.degrees(math.atan2(float(to_target[2]), xy))

    def set_pose(
        self,
        *,
        pos: Any = None,
        lookat: Any = None,
        up: Any = None,
    ) -> None:
        del up
        if pos is not None:
            self.config["pos"] = list(pos)
        if lookat is not None:
            self.config["lookat"] = list(lookat)
        if self._mjv_cam is not None:
            self._apply_pose_to_cam(
                self._mjv_cam,
                self.config.get("pos", (2.0, -2.0, 1.2)),
                self.config.get("lookat", (0.0, 0.0, 0.3)),
            )

    def close(self) -> None:
        if self._renderer is not None and hasattr(self._renderer, "close"):
            try:
                self._renderer.close()
            except Exception as exc:
                logger.debug("MuJoCo Renderer.close() ignored: %s", exc)
        self._renderer = None
        self._mjv_cam = None

    def _ensure_renderer(self) -> tuple[Any, Any]:
        import mujoco

        model = getattr(self.scene, "model", None)
        if model is None:
            return None, None
        res = self.config.get("res") or (640, 480)
        width, height = int(res[0]), int(res[1])
        if self._renderer is None:
            # Ensure model offscreen framebuffer is large enough
            if getattr(model.vis.global_, "offwidth", 0) < width:
                model.vis.global_.offwidth = width
            if getattr(model.vis.global_, "offheight", 0) < height:
                model.vis.global_.offheight = height
            self._renderer = mujoco.Renderer(model, height=height, width=width)
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(model, cam)
            self._apply_pose_to_cam(
                cam,
                self.config.get("pos", (2.0, -2.0, 1.2)),
                self.config.get("lookat", (0.0, 0.0, 0.3)),
            )
            self._mjv_cam = cam
        return self._renderer, self._mjv_cam

    def render(self) -> Dict[str, Any]:
        data = getattr(self.scene, "data", None)
        if data is None:
            return empty_camera_output()
        try:
            renderer, cam = self._ensure_renderer()
            if renderer is None or cam is None:
                return empty_camera_output()
            outputs = {
                str(o).lower()
                for o in (self.config.get("output") or self.config.get("outputs") or ["rgb"])
            }
            model = getattr(self.scene, "model", None)
            fov = self.config.get("fov")
            prev_fovy = None
            if model is not None and fov is not None:
                prev_fovy = float(model.vis.global_.fovy)
                model.vis.global_.fovy = float(fov)
            try:
                renderer.update_scene(data, camera=cam)
                rgb = renderer.render().copy()
                depth = None
                if "depth" in outputs:
                    renderer.enable_depth_rendering()
                    try:
                        depth = renderer.render().copy()
                    finally:
                        renderer.disable_depth_rendering()
            finally:
                if model is not None and prev_fovy is not None:
                    model.vis.global_.fovy = prev_fovy
            return {
                "rgb": rgb,
                "depth": depth,
                "segmentation": None,
                "normal": None,
            }
        except Exception as exc:
            logger.warning("MuJoCo offscreen scene camera render failed: %s", exc)
            return empty_camera_output()


def create_entity_camera(
    scene: Any,
    entity: Any,
    config: Dict[str, Any],
    *,
    entity_idx: Optional[int] = None,
    link_idx_local: Optional[int] = None,
    gs: Any = None,
) -> Any:
    """No-op entity camera; Unisis still stores a handle for Unity / YAML."""
    del scene, entity, config, entity_idx, link_idx_local, gs
    return UnisisNoopSensor(
        kind="entity_camera", reason="mujoco entity camera unsupported"
    )


def read_entity_camera(backend_sensor: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    del backend_sensor, config
    return empty_camera_output()


def create_scene_camera(scene: Any, config: Dict[str, Any]) -> Any:
    return _MuJoCoSceneCamera(scene, config)


def read_scene_camera(backend_camera: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    del config
    if isinstance(backend_camera, _MuJoCoSceneCamera):
        return backend_camera.render()
    return empty_camera_output()


def create_entity_tactile(
    scene: Any,
    entity: Any,
    config: Dict[str, Any],
    *,
    entity_idx: Optional[int] = None,
    link_idx_local: Optional[int] = None,
    gs: Any = None,
) -> Any:
    del scene, entity, config, entity_idx, link_idx_local, gs
    raise NotImplementedError(
        "MuJoCo tactile probes are not implemented; use Genesis. "
        "MuJoCo contact forces are not equivalent to contact-depth probe measurements."
    )


def read_entity_tactile(backend_sensor: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    del backend_sensor, config
    return empty_tactile_output()
