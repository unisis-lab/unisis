"""Capture multi-view RGB images and write manifest files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from unisis.engine.config import FrameSource
from unisis.synthesis import UnisisBaseEnv
from unisis.synthesis.agent.vision.types import (
    VisionCaptureItem,
    VisionCaptureManifest,
    VisionCaptureRequest,
    VisionViewSpec,
)


def _sanitize_for_path(value: str) -> str:
    out = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)
    return out.strip("_") or "capture"


def _set_camera_pose(backend_camera: Any, spec: VisionViewSpec) -> None:
    method = getattr(backend_camera, "set_pose", None)
    if not callable(method):
        raise NotImplementedError("Camera backend does not support set_pose")
    method(
        pos=tuple(float(x) for x in spec.pos),
        lookat=tuple(float(x) for x in spec.lookat),
        up=tuple(float(x) for x in spec.up),
    )


def _update_camera_config(config: dict[str, Any], spec: VisionViewSpec) -> None:
    config["pos"] = tuple(float(x) for x in spec.pos)
    config["lookat"] = tuple(float(x) for x in spec.lookat)
    config["up"] = tuple(float(x) for x in spec.up)


def _ensure_scene_camera_handle(env: UnisisBaseEnv) -> str:
    handle = getattr(env, "_recording_camera_handle", None)
    if isinstance(handle, str) and handle:
        return handle
    raise RuntimeError(
        "Recording camera handle is unavailable. Add it explicitly, e.g. "
        "BaseEnvConfig(add_recording_camera=True) or "
        "load_scene_from_yaml(create_recording_camera=True)."
    )


def _capture_rgb_array(env: UnisisBaseEnv, handle_id: str) -> np.ndarray:
    output = env.sim.get_sensor_output(handle_id, source=FrameSource.PHYSICS)
    rgb = output.get("rgb")
    if rgb is None:
        raise RuntimeError("Camera output did not contain rgb frame.")
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise RuntimeError(f"Unexpected rgb frame shape: {arr.shape}.")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr[:, :, :3]


def _write_png(path: Path, rgb: np.ndarray) -> tuple[int, int]:
    image = Image.fromarray(rgb)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return int(rgb.shape[1]), int(rgb.shape[0])


def capture_views(
    env: UnisisBaseEnv,
    request: VisionCaptureRequest,
) -> VisionCaptureManifest:
    """Capture multiple views using the existing recording scene camera."""
    manifest = VisionCaptureManifest.from_request(request)
    request.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        handle_id = _ensure_scene_camera_handle(env)
    except Exception as exc:
        manifest.errors.append(str(exc))
        return manifest

    for spec in request.views:
        item = VisionCaptureItem(
            view_id=spec.view_id,
            view_kind=spec.view_kind,
            camera_handle=handle_id,
            camera_config=spec.camera_config(),
            context=dict(spec.context),
            ok=False,
        )
        try:
            sensor = env.sim.get_sensor(handle_id)
            if sensor.kind != "scene_camera":
                raise RuntimeError(
                    f"Camera handle {handle_id} is not a scene camera (kind={sensor.kind})."
                )
            if (
                tuple(spec.res) != tuple(sensor.config.get("res", (320, 240)))
                or spec.fov != float(sensor.config.get("fov", 60.0))
                or spec.gui != bool(sensor.config.get("GUI", False))
                or tuple(spec.output) != ("rgb",)
            ):
                raise ValueError(
                    "Multi-view RGB capture requires the camera's existing resolution, "
                    "field of view and GUI setting; configure them when creating the camera"
                )
            _set_camera_pose(sensor.backend_obj, spec)
            _update_camera_config(sensor.config, spec)
            item.context["camera_move_method"] = "set_pose"

            rgb = _capture_rgb_array(env, handle_id)
            if rgb.shape[:2] != (spec.res[1], spec.res[0]):
                raise ValueError("Camera output dimensions differ from its configured resolution")
            filename = f"{_sanitize_for_path(request.run_id)}_{request.phase}_{_sanitize_for_path(spec.view_id)}.png"
            image_path = request.output_dir / filename
            width, height = _write_png(image_path, rgb)
            item.image_path = str(image_path)
            item.width = width
            item.height = height
            item.ok = True
        except Exception as exc:
            item.error = str(exc)
            manifest.errors.append(f"{spec.view_id}: {exc}")
        manifest.captures.append(item)
    return manifest


def write_manifest_json(manifest: VisionCaptureManifest, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, ensure_ascii=False, indent=2)
    return output_path
