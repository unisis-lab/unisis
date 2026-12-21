"""Unmodified camera screenshots shared by example entrypoints."""

from pathlib import Path

import numpy as np


def add_camera(sim, pos, lookat):
    return sim.add_scene_camera({
        "pos": pos, "lookat": lookat, "res": (1280, 960),
        "fov": 42, "GUI": False, "output": ("rgb",),
    })


def save_camera(sim, handle, path, *, source="physics"):
    from PIL import Image

    from unisis.engine.config import FrameSource

    frame_source = FrameSource(source)
    rgb = np.asarray(sim.get_sensor_output(handle, source=frame_source, timeout_s=30)["rgb"])
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not np.isfinite(rgb).all():
        raise RuntimeError(f"Invalid screenshot: {rgb.shape}")
    if rgb.dtype != np.uint8:
        rgb = (rgb.clip(0, 1) * 255).astype(np.uint8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)
    print(f"Saved original {frame_source.value} render: {path}")
