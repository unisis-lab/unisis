"""LIBERO kitchen scene on Unisis MuJoCo (CPU + interactive viewer or headless).

Default scene: libero_spatial pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate.

From repo root::

    .venv/bin/python examples/synthesis/libero/libero_mujoco_demo.py --headless --steps 10
    uv run mjpython examples/synthesis/libero/libero_mujoco_demo.py

On macOS interactive viewer mode re-execs under ``mjpython`` before launching the Cocoa viewer.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml

from unisis import Unisis
from unisis.engine.config import CameraConfig, Device, SimOptionsConfig
from unisis.engine.mujoco_engine import ensure_mjpython_macos
from unisis.validation.scene import resolve_asset_path_preset, resolve_entity_mesh_file

_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_SCENE = (
    _ROOT
    / "examples/synthesis/scene_yaml/libero/libero_spatial/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate.yaml"
)


def _load_entities(scene_path: Path) -> tuple[list[dict], dict]:
    doc = yaml.safe_load(scene_path.read_text(encoding="utf-8")) or {}
    bundle_dir = scene_path.parent
    entities: list[dict] = []
    for cfg in doc.get("entities") or []:
        if not isinstance(cfg, dict):
            continue
        resolved = dict(cfg)
        preset = resolved.pop("file_preset", None)
        if preset:
            resolved["file"] = resolve_asset_path_preset(str(preset), project_root=_ROOT)
        fp = resolved.get("file")
        if isinstance(fp, str) and not Path(fp).expanduser().is_absolute():
            found = resolve_entity_mesh_file(bundle_dir, fp)
            if found is None:
                raise FileNotFoundError(
                    f"Entity {resolved.get('id')!r}: cannot resolve file={fp!r} "
                    f"from {bundle_dir}"
                )
            resolved["file"] = str(found)
        entities.append(resolved)
    return entities, doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        type=Path,
        default=_DEFAULT_SCENE,
        help="Path to a LIBERO scene YAML file.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without launching the MuJoCo passive viewer.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Step count in headless mode (0 runs until viewer closes in viewer mode).",
    )
    args = parser.parse_args()

    show_viewer = not bool(args.headless)
    if show_viewer:
        ensure_mjpython_macos()

    scene_path = args.scene.expanduser().resolve()
    if not scene_path.is_file():
        raise SystemExit(f"Scene YAML not found: {scene_path}")

    entities, doc = _load_entities(scene_path)
    meta = doc.get("metadata") or {}
    cam = doc.get("camera") or {}
    sim_opt = doc.get("sim_options") or {}
    dt = float(sim_opt.get("dt", 0.002))

    print(f"scene={scene_path.name} entities={len(entities)}", flush=True)
    print(f"language={meta.get('language', '')}", flush=True)
    print(f"backend=mujoco device=cpu viewer={'on' if show_viewer else 'off'}", flush=True)

    sim = Unisis(backend="mujoco", service=None, device=Device.CPU)
    sim.initialize()
    for cfg in entities:
        sim.add_entity(dict(cfg))

    sim.create_scene(
        auto_build=True,
        camera=CameraConfig(
            camera_pos=tuple(cam.get("camera_pos", (1.5, -1.5, 1.2))),
            camera_lookat=tuple(cam.get("camera_lookat", (0.0, 0.0, 0.9))),
            camera_fov=float(cam.get("camera_fov", 45)),
            max_FPS=int(cam.get("max_FPS", 30)),
        ),
        sim_options=SimOptionsConfig(
            dt=dt,
            gravity=tuple(sim_opt.get("gravity", (0.0, 0.0, -9.81))),
        ),
        show_viewer=show_viewer,
        enable_unity_sync=False,
    )

    steps = int(args.steps)
    try:
        if not show_viewer:
            n_steps = steps if steps > 0 else 10
            for _ in range(n_steps):
                sim.step()
            print(f"completed_steps={n_steps}", flush=True)
        else:
            step_idx = 0
            while sim.is_interactive_viewer_running():
                sim.step()
                step_idx += 1
                if steps > 0 and step_idx >= steps:
                    break
                time.sleep(min(dt, 0.01))
    finally:
        sim.close_scene()


if __name__ == "__main__":
    main()
