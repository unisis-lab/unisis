"""Run one LIBERO task script and record a paper-quality MP4.

The recorder uses Genesis RayTracer by default and selects the same canonical
LIBERO agentview camera as ``record_libero_dataset.py``.

Example:
    uv run python examples/paper_tools/record_libero_task.py \
        examples/synthesis/libero/libero_object/pick_up_the_ketchup_and_place_it_in_the_basket.yaml.py

Override the default output path or disable ray tracing:
    uv run python examples/paper_tools/record_libero_task.py <task.yaml.py> \
        --output output/Paper/libero_videos/task.mp4 \
        --no-ray-tracer
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.paper_tools.record_agent_script import AgentVideoEnv
from examples.synthesis.libero.libero_common import load_libero_scene_spec
from examples.synthesis.libero.record_libero_dataset import (
    libero_agentview_camera_for_fixtures,
    load_task_module,
    resolve_repo_path,
)
from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig
from unisis.synthesis.utils.libero_goal_checker import LiberoGoalChecker

DEFAULT_OUTPUT_DIR = Path("output") / "Paper" / "libero_videos"


class LiberoVideoEnv(AgentVideoEnv):
    """Paper recorder that preserves LIBERO agentview's camera up vector."""

    recording_camera_up: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def _get_recording_camera_config(self) -> dict[str, Any]:
        config = super()._get_recording_camera_config()
        config["up"] = self.recording_camera_up
        return config


def _task_name(task_script: Path) -> str:
    name = task_script.name
    if name.endswith(".yaml.py"):
        return name[: -len(".yaml.py")]
    if name.endswith(".py"):
        return name[:-3]
    return task_script.stem


def _default_output_path(task_script: Path, output_dir: Path) -> Path:
    suite = task_script.parent.name or "libero"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_dir / suite / f"{_task_name(task_script)}_{timestamp}.mp4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Record one LIBERO task from the canonical LIBERO agentview camera. "
            "Genesis RayTracer is enabled by default."
        )
    )
    parser.add_argument(
        "task_script",
        type=Path,
        help="LIBERO task script defining SCENE_YAML and run_task(env).",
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
        help="Root used for the generated output path when --output is omitted.",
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
            "Pre-task settling duration. Defaults to task "
            "PRE_TASK_SETTLE_STEPS, then scene metadata."
        ),
    )
    parser.add_argument(
        "--post-task-steps",
        type=int,
        default=10,
        help="Post-task duration recorded before evaluating the LIBERO goal.",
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
        "--camera-fov",
        type=float,
        default=None,
        help="Override the canonical LIBERO agentview FOV.",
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

    if args.fps <= 0:
        parser.error("--fps must be positive")
    if any(value <= 0 for value in args.resolution):
        parser.error("--resolution values must be positive")
    if args.settle_steps is not None and args.settle_steps < 0:
        parser.error("--settle-steps must be non-negative")
    if args.post_task_steps < 0:
        parser.error("--post-task-steps must be non-negative")
    if not resolve_repo_path(args.task_script).is_file():
        parser.error(f"task script not found: {args.task_script}")
    return args


def main() -> None:
    args = parse_args()
    task_script = resolve_repo_path(args.task_script)
    task_module = load_task_module(task_script)
    scene_yaml_path = resolve_repo_path(getattr(task_module, "SCENE_YAML"))
    scene_spec = load_libero_scene_spec(scene_yaml_path)
    libero_camera = libero_agentview_camera_for_fixtures(scene_spec.fixture_ids)

    # Supplying these values prevents AgentVideoEnv from falling back to the
    # scene YAML camera; the dataset recorder uses this same fixture-aware view.
    args.camera_pos = tuple(args.camera_pos or libero_camera["pos"])
    args.camera_lookat = tuple(args.camera_lookat or libero_camera["lookat"])
    args.camera_fov = float(
        args.camera_fov if args.camera_fov is not None else libero_camera["fov"]
    )
    args.camera_up = tuple(args.camera_up or libero_camera["up"])
    args.output = resolve_repo_path(
        args.output
        if args.output is not None
        else _default_output_path(task_script, args.output_dir)
    )

    # AgentVideoEnv expects these recording options even though LIBERO scenes do
    # not need an automatically generated ground plane.
    args.add_ground = False
    args.ground_texture = None
    LiberoVideoEnv.recording_args = args
    LiberoVideoEnv.recording_camera_up = args.camera_up

    settle_steps = (
        args.settle_steps
        if args.settle_steps is not None
        else int(
            getattr(
                task_module,
                "PRE_TASK_SETTLE_STEPS",
                scene_spec.pre_task_settle_steps,
            )
        )
    )
    checker = LiberoGoalChecker.from_scene_yaml(scene_yaml_path)
    env = LiberoVideoEnv(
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
        print(f"[paper libero] task: {task_script}")
        print(f"[paper libero] scene: {scene_yaml_path}")
        print(f"[paper libero] output: {args.output}")
        print(
            "[paper libero] camera: "
            f"pos={args.camera_pos}, lookat={args.camera_lookat}, "
            f"up={args.camera_up}, fov={args.camera_fov}"
        )
        print(
            f"[paper libero] renderer: "
            f"{'raytracer' if args.ray_tracer else 'rasterizer'}"
        )

        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        if settle_steps > 0:
            env.step(settle_steps)
        task_module.run_task(env)
        if args.post_task_steps > 0:
            env.step(args.post_task_steps)

        result = checker.evaluate(env)
        print(f"[paper libero] success: {result.success}")
        for predicate in result.predicate_results:
            print(f"[paper libero] {predicate.expression}: {predicate.success}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
