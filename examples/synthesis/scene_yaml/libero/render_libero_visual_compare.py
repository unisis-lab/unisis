from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BDDL_ROOT = REPO_ROOT / "assets" / "libero" / "bddl_files"
YAML_ROOT = REPO_ROOT / "examples" / "synthesis" / "scene_yaml" / "libero"
OUTPUT_ROOT = REPO_ROOT / "output" / "libero_visual_compare"


def mirrored_genesis_camera_from_mujoco(
    *,
    xpos: Iterable[float],
    xmat: Iterable[Iterable[float]],
    fovy: float,
) -> dict[str, Any]:
    """Convert a MuJoCo camera pose in LIBERO axes to a Genesis scene camera."""
    pos = _mirror_y(np.asarray(tuple(xpos), dtype=np.float64))
    rot = np.asarray(tuple(tuple(row) for row in xmat), dtype=np.float64).reshape(3, 3)
    forward = _mirror_y(-rot[:, 2])
    up = _mirror_y(rot[:, 1])
    lookat = pos + forward
    return {
        "pos": _rounded_list(pos),
        "lookat": _rounded_list(lookat),
        "up": _rounded_list(up),
        "fov": float(fovy),
    }


def render_visual_compare(
    *,
    suite: str,
    scene: str,
    libero_root: Path,
    yaml_root: Path = YAML_ROOT,
    output_root: Path = OUTPUT_ROOT,
    resolution: int = 512,
    settle_steps: int = 5,
) -> Path:
    scene_stem = Path(scene).stem
    _ensure_libero_importable(libero_root)
    config_dir = _write_libero_config(libero_root)

    old_config = os.environ.get("LIBERO_CONFIG_PATH")
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    try:
        original_image, camera = _render_original_libero(
            suite=suite,
            scene_stem=scene_stem,
            resolution=resolution,
            settle_steps=settle_steps,
        )
    finally:
        if old_config is None:
            os.environ.pop("LIBERO_CONFIG_PATH", None)
        else:
            os.environ["LIBERO_CONFIG_PATH"] = old_config

    original_path = output_root / "original" / suite / f"{scene_stem}.png"
    migrated_path = output_root / "migrated_agentview" / suite / f"{scene_stem}.png"
    side_by_side_path = output_root / "side_by_side_agentview_flipped" / suite / f"{scene_stem}.png"
    _save_image(original_image, original_path)
    _render_migrated_genesis_subprocess(
        yaml_path=yaml_root / suite / f"{scene_stem}.yaml",
        camera=camera,
        output_path=migrated_path,
        resolution=resolution,
    )
    migrated_image = Image.open(migrated_path).convert("RGB")
    _save_side_by_side(
        original_image,
        ImageOps.mirror(migrated_image),
        side_by_side_path,
        left_label="Original LIBERO agentview",
        right_label="Migrated Genesis agentview, display-flipped",
    )
    return side_by_side_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render visual side-by-side comparisons between original LIBERO and migrated Genesis scenes."
    )
    parser.add_argument("--suite", choices=("libero_90", "libero_goal", "libero_spatial"))
    parser.add_argument("--scene", help="Scene filename with or without .bddl/.yaml suffix.")
    parser.add_argument(
        "--libero-root",
        type=Path,
        default=Path(os.environ.get("LIBERO_SOURCE_ROOT", "")),
        help="Path to a checked-out LIBERO source tree, e.g. /tmp/libero-src.",
    )
    parser.add_argument("--yaml-root", type=Path, default=YAML_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--internal-render-migrated", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--internal-yaml-path", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--internal-camera-json", help=argparse.SUPPRESS)
    parser.add_argument("--internal-output-path", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.internal_render_migrated:
        if (
            args.internal_yaml_path is None
            or args.internal_camera_json is None
            or args.internal_output_path is None
        ):
            parser.error("internal migrated render requires yaml path, camera json, and output path.")
        image = _render_migrated_genesis(
            yaml_path=args.internal_yaml_path,
            camera=json.loads(args.internal_camera_json),
            resolution=args.resolution,
        )
        _save_image(image, args.internal_output_path)
        print(args.internal_output_path.resolve())
        return

    if not str(args.libero_root):
        parser.error("--libero-root or LIBERO_SOURCE_ROOT is required.")
    if args.suite is None or args.scene is None:
        parser.error("--suite and --scene are required.")
    output = render_visual_compare(
        suite=args.suite,
        scene=args.scene,
        libero_root=args.libero_root.expanduser().resolve(),
        yaml_root=args.yaml_root,
        output_root=args.output_root,
        resolution=args.resolution,
    )
    print(output.resolve())


def _render_original_libero(
    *,
    suite: str,
    scene_stem: str,
    resolution: int,
    settle_steps: int,
) -> tuple[Image.Image, dict[str, Any]]:
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    benchmark_instance = benchmark.get_benchmark_dict()[suite]()
    task_id = _task_id_for_scene(benchmark_instance, scene_stem)
    task = benchmark_instance.get_task(task_id)
    bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    init_states_file = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    init_states = torch.load(init_states_file, weights_only=False)

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_file),
        camera_heights=resolution,
        camera_widths=resolution,
    )
    try:
        env.seed(0)
        env.reset()
        obs = env.set_init_state(init_states[0])
        for _ in range(settle_steps):
            obs, _, _, _ = env.step([0.0] * 7)

        sim = env.env.sim
        camera_id = sim.model.camera_name2id("agentview")
        camera = mirrored_genesis_camera_from_mujoco(
            xpos=sim.data.cam_xpos[camera_id],
            xmat=sim.data.cam_xmat[camera_id].reshape(3, 3),
            fovy=float(sim.model.cam_fovy[camera_id]),
        )
        return Image.fromarray(obs["agentview_image"][::-1]).convert("RGB"), camera
    finally:
        env.close()


def _render_migrated_genesis(
    *,
    yaml_path: Path,
    camera: dict[str, Any],
    resolution: int,
) -> Image.Image:
    from examples.synthesis.libero.libero_common import load_libero_scene_spec
    from unisis.engine.config import Device
    from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv

    spec = load_libero_scene_spec(yaml_path)
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=False,
            enable_unity_sync=False,
            auto_add_ground=False,
            recording_camera_res=(resolution, resolution),
            recording_camera_pos=tuple(camera["pos"]),
            recording_camera_lookat=tuple(camera["lookat"]),
            recording_camera_fov=float(camera["fov"]),
        )
    )
    try:
        env.load_scene_from_yaml(yaml_path, auto_build=True)
        if spec.pre_task_settle_steps > 0:
            env.step(spec.pre_task_settle_steps)
        frame = env.sim.get_sensor_output(env._recording_camera_handle)
        return Image.fromarray(frame["rgb"]).convert("RGB")
    finally:
        env.close()


def _render_migrated_genesis_subprocess(
    *,
    yaml_path: Path,
    camera: dict[str, Any],
    output_path: Path,
    resolution: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--internal-render-migrated",
            "--internal-yaml-path",
            str(yaml_path),
            "--internal-camera-json",
            json.dumps(camera),
            "--internal-output-path",
            str(output_path),
            "--resolution",
            str(resolution),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )


def _save_side_by_side(
    left: Image.Image,
    right: Image.Image,
    output_path: Path,
    *,
    left_label: str,
    right_label: str,
) -> None:
    width, height = left.size
    canvas = Image.new("RGB", (width * 2, height + 44), "white")
    canvas.paste(left, (0, 44))
    canvas.paste(right, (width, 44))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), left_label, fill=(0, 0, 0))
    draw.text((width + 16, 14), right_label, fill=(0, 0, 0))
    draw.line((width, 0, width, height + 44), fill=(40, 40, 40), width=2)
    _save_image(canvas, output_path)


def _save_image(image: Image.Image, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def _task_id_for_scene(benchmark_instance: Any, scene_stem: str) -> int:
    for task_id in range(benchmark_instance.n_tasks):
        task = benchmark_instance.get_task(task_id)
        if Path(task.bddl_file).stem == scene_stem:
            return task_id
    raise ValueError(f"Could not find LIBERO task for scene {scene_stem!r}.")


def _write_libero_config(libero_root: Path) -> Path:
    if not (libero_root / "libero" / "libero").is_dir():
        raise FileNotFoundError(
            f"{libero_root} does not look like a LIBERO source tree; expected libero/libero."
        )
    config_dir = Path(tempfile.mkdtemp(prefix="unisis-libero-config-"))
    config = {
        "benchmark_root": str(libero_root / "libero" / "libero"),
        "bddl_files": str(BDDL_ROOT),
        "init_states": str(libero_root / "libero" / "libero" / "init_files"),
        "datasets": str(libero_root / "datasets"),
        "assets": str(REPO_ROOT / "assets" / "libero" / "assets"),
    }
    (config_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_dir


def _ensure_libero_importable(libero_root: Path) -> None:
    root = str(libero_root)
    if root not in sys.path:
        sys.path.insert(0, root)


def _mirror_y(vec: np.ndarray) -> np.ndarray:
    mirrored = np.array(vec, dtype=np.float64, copy=True)
    mirrored[1] *= -1.0
    return mirrored


def _rounded_list(values: np.ndarray) -> list[float]:
    return [round(float(value), 6) for value in values.tolist()]


if __name__ == "__main__":
    main()
