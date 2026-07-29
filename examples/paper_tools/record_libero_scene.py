"""Render a LIBERO scene as a ray-traced MP4 without executing task actions.

The source can be either a LIBERO task ``*.yaml.py`` script or its scene YAML.
The scene is settled before recording, and the camera matches the canonical
fixture-aware LIBERO agentview used by the dataset recorder.

Example:
    uv run python examples/paper_tools/record_libero_scene.py \
        examples/synthesis/libero/libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.yaml.py \
        --output output/Paper/libero_scenes/kitchen.mp4
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.paper_tools.record_libero_task import LiberoVideoEnv
from examples.synthesis.libero.libero_common import load_libero_scene_spec
from examples.synthesis.libero.record_libero_dataset import (
    libero_agentview_camera_for_fixtures,
    load_task_module,
    resolve_repo_path,
)
from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv

DEFAULT_OUTPUT_DIR = Path("output") / "Paper" / "libero_scenes"


class LiberoSceneVideoEnv(LiberoVideoEnv):
    """LIBERO video environment with explicit recording start control."""

    def load_scene_from_yaml(self, yaml_path: str | Path, **kwargs: Any) -> Any:
        kwargs["create_recording_camera"] = True
        return UnisisBaseEnv.load_scene_from_yaml(self, yaml_path, **kwargs)

    def start_video_recording(self) -> None:
        self._start_video_recording()


def _source_stem(source: Path) -> str:
    name = source.name
    if name.endswith(".yaml.py"):
        return name[: -len(".yaml.py")]
    if name.endswith(".yaml"):
        return name[: -len(".yaml")]
    if name.endswith(".py"):
        return name[:-3]
    return source.stem


def _default_output_path(source: Path, output_dir: Path) -> Path:
    suite = source.parent.name or "libero"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_dir / suite / f"{_source_stem(source)}_{timestamp}.mp4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render a settled LIBERO scene without executing task actions. "
            "Genesis RayTracer is enabled by default."
        )
    )
    parser.add_argument(
        "source",
        type=Path,
        help="LIBERO task *.yaml.py script or scene *.yaml file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output MP4 path. A timestamped path is generated when omitted.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Root used for the generated path when --output is omitted.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Recorded simulation duration in seconds. Defaults to 3.",
    )
    parser.add_argument("--fps", type=float, default=60.0, help="Video frame rate.")
    parser.add_argument(
        "--resolution",
        type=int,
        nargs=2,
        default=(1280, 720),
        metavar=("WIDTH", "HEIGHT"),
        help="Recording resolution.",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=None,
        help=(
            "Pre-recording settling duration. Defaults to scene metadata "
            "pre_task_settle_steps."
        ),
    )
    parser.add_argument(
        "--camera-pos",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Override the canonical LIBERO agentview camera position.",
    )
    parser.add_argument(
        "--camera-lookat",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Override the canonical LIBERO agentview look-at point.",
    )
    parser.add_argument(
        "--camera-up",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Override the canonical LIBERO agentview up vector.",
    )
    parser.add_argument(
        "--camera-fov",
        type=float,
        default=None,
        help="Override the canonical LIBERO agentview FOV.",
    )
    parser.add_argument(
        "--ray-tracer",
        "--RayTracer",
        dest="ray_tracer",
        action="store_true",
        default=True,
        help="Use Genesis RayTracer (default).",
    )
    parser.add_argument(
        "--no-ray-tracer",
        dest="ray_tracer",
        action="store_false",
        help="Use the rasterizer instead of Genesis RayTracer.",
    )
    parser.add_argument(
        "--shadows",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable camera shadows. Defaults to enabled.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Genesis random seed.")
    parser.add_argument("-v", "--vis", action="store_true", help="Show the viewer.")
    args = parser.parse_args()

    source = resolve_repo_path(args.source)
    if not source.is_file():
        parser.error(f"source not found: {args.source}")
    if not (source.name.endswith(".yaml") or source.name.endswith(".yaml.py")):
        parser.error("source must be a LIBERO *.yaml or *.yaml.py file")
    if args.duration <= 0:
        parser.error("--duration must be positive")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if any(value <= 0 for value in args.resolution):
        parser.error("--resolution values must be positive")
    if args.settle_steps is not None and args.settle_steps < 0:
        parser.error("--settle-steps must be non-negative")
    return args


def _resolve_scene_yaml(source: Path) -> Path:
    if source.name.endswith(".yaml.py"):
        task_module = load_task_module(source)
        return resolve_repo_path(getattr(task_module, "SCENE_YAML"))
    return source


def main() -> None:
    args = parse_args()
    source = resolve_repo_path(args.source)
    scene_yaml = _resolve_scene_yaml(source)
    scene_spec = load_libero_scene_spec(scene_yaml)
    libero_camera = libero_agentview_camera_for_fixtures(scene_spec.fixture_ids)

    args.camera_pos = tuple(args.camera_pos or libero_camera["pos"])
    args.camera_lookat = tuple(args.camera_lookat or libero_camera["lookat"])
    args.camera_up = tuple(args.camera_up or libero_camera["up"])
    args.camera_fov = float(
        args.camera_fov if args.camera_fov is not None else libero_camera["fov"]
    )
    args.output = resolve_repo_path(
        args.output
        if args.output is not None
        else _default_output_path(source, args.output_dir)
    )
    args.add_ground = False
    args.ground_texture = None
    LiberoSceneVideoEnv.recording_args = args
    LiberoSceneVideoEnv.recording_camera_up = args.camera_up

    settle_steps = (
        args.settle_steps
        if args.settle_steps is not None
        else scene_spec.pre_task_settle_steps
    )
    env = LiberoSceneVideoEnv(
        BaseEnvConfig(
            device=Device.GPU if args.ray_tracer else Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": args.seed},
            genesis_vis_options_kwargs={"shadow": bool(args.shadows)},
            show_viewer=args.vis,
            enable_unity_sync=False,
            auto_add_ground=False,
            recording_camera_pos=args.camera_pos,
            recording_camera_lookat=args.camera_lookat,
            recording_camera_fov=args.camera_fov,
            recording_camera_res=tuple(args.resolution),
            recording_fps=args.fps,
        )
    )

    try:
        print(f"[paper libero scene] source: {source}")
        print(f"[paper libero scene] scene: {scene_yaml}")
        print(f"[paper libero scene] output: {args.output}")
        print(
            "[paper libero scene] camera: "
            f"pos={args.camera_pos}, lookat={args.camera_lookat}, "
            f"up={args.camera_up}, fov={args.camera_fov}"
        )
        print(
            "[paper libero scene] renderer: "
            f"{'raytracer' if args.ray_tracer else 'rasterizer'}"
        )

        env.load_scene_from_yaml(scene_yaml, auto_build=True)
        if settle_steps > 0:
            env.step(settle_steps)

        env.start_video_recording()
        simulation_steps = math.ceil(args.duration / env.get_sim_dt_seconds())
        for _ in range(simulation_steps):
            env.step()
    finally:
        env.close()


if __name__ == "__main__":
    main()
