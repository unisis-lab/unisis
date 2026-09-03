"""Capture multi-view RGB images and write manifest files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from unisis.engine.config import FrameSource
from unisis.synthesis.agent.vision.types import (
    VisionCaptureItem,
    VisionCaptureManifest,
    VisionCaptureRequest,
    VisionViewSpec,
)
from unisis.synthesis.utils import UnisisBaseEnv


def _sanitize_for_path(value: str) -> str:
    out = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)
    return out.strip("_") or "capture"


def _camera_stored_tuple(
    env: UnisisBaseEnv, handle_id: str
) -> tuple[Any, dict[str, Any], str]:
    stored = getattr(env.sim, "_sensor_handles", {}).get(handle_id)
    if stored is None:
        raise KeyError(f"Unknown camera handle: {handle_id}")
    backend_obj, config = stored[0], stored[1]
    kind = stored[2] if len(stored) > 2 else "entity_sensor"
    return backend_obj, config, str(kind)


def _try_set_camera_pose(backend_camera: Any, spec: VisionViewSpec) -> str:
    pos = tuple(float(x) for x in spec.pos)
    lookat = tuple(float(x) for x in spec.lookat)
    up = tuple(float(x) for x in spec.up)
    # Genesis set_pose is keyword-only: set_pose(transform=None, pos=None, lookat=None, up=None).
    # Positional calls always fail (transform + pos both set triggers an exception), so we use
    # keyword variants first and keep positional variants only as fallback for other backends.
    attempts = (
        ("set_pose", (), {"pos": pos, "lookat": lookat, "up": up}),
        ("set_pose", (), {"pos": pos, "lookat": lookat}),
        ("set_pose", (pos, lookat, up), {}),
        ("set_pose", (pos, lookat), {}),
        ("set_transform", (), {"pos": pos, "lookat": lookat, "up": up}),
        ("set_transform", (pos, lookat, up), {}),
        ("set_pos", (pos,), {}),
    )
    for method_name, args, kwargs in attempts:
        method = getattr(backend_camera, method_name, None)
        if method is None:
            continue
        try:
            method(*args, **kwargs)
            return method_name
        except Exception:
            continue
    return ""


def _update_camera_config(config: dict[str, Any], spec: VisionViewSpec) -> None:
    config["pos"] = tuple(float(x) for x in spec.pos)
    config["lookat"] = tuple(float(x) for x in spec.lookat)
    config["up"] = tuple(float(x) for x in spec.up)
    config["res"] = tuple(int(x) for x in spec.res)
    config["fov"] = float(spec.fov)
    config["output"] = tuple(str(x) for x in spec.output)
    config["GUI"] = bool(spec.gui)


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
    image = Image.fromarray(rgb, mode="RGB")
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
            backend_camera, camera_config, kind = _camera_stored_tuple(env, handle_id)
            if kind != "scene_camera":
                raise RuntimeError(
                    f"Camera handle {handle_id} is not a scene camera (kind={kind})."
                )
            _update_camera_config(camera_config, spec)
            move_method = _try_set_camera_pose(backend_camera, spec)
            if not move_method:
                item.context.setdefault(
                    "warning",
                    "backend camera pose update method unavailable; output may reuse prior viewpoint.",
                )
            else:
                item.context["camera_move_method"] = move_method

            rgb = _capture_rgb_array(env, handle_id)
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
