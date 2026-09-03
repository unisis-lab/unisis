from __future__ import annotations

"""
Record one LIBERO task script to an mp4 file.

Example:
    uv run python examples/synthesis/libero/record_task_run.py \
        examples/synthesis/libero/libero_object/pick_up_the_ketchup_and_place_it_in_the_basket.yaml.py

With recording options:
    uv run python examples/synthesis/libero/record_task_run.py \
        examples/synthesis/libero/libero_object/pick_up_the_ketchup_and_place_it_in_the_basket.yaml.py \
        --camera-pos 2.0 0.0 2.5 \
        --camera-lookat 0.0 0.0 0.8 \
        --camera-res 1280 720 \
        --record-fps 60

This script builds the environment itself and calls task_module.run_task(env).
It requires the task script to define SCENE_YAML and run_task(env).
"""

import argparse
import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType

from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv
from unisis.synthesis.utils.libero_goal_checker import LiberoGoalChecker

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = Path("output") / "libero_task_recordings"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record one LIBERO task run.")
    parser.add_argument(
        "task_script",
        type=Path,
        help="Path to a LIBERO task script defining SCENE_YAML and run_task(env).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output mp4 path. Defaults to output/libero_task_recordings/<task>_<timestamp>.mp4.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory used when --output is omitted.",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=None,
        help="Steps before running the task. Defaults to task PRE_TASK_SETTLE_STEPS or 200.",
    )
    parser.add_argument(
        "--post-task-steps",
        type=int,
        default=10,
        help="Steps after run_task(env) before checking success and stopping recording.",
    )
    parser.add_argument(
        "--camera-pos",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Recording camera position.",
    )
    parser.add_argument(
        "--camera-lookat",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Recording camera lookat point.",
    )
    parser.add_argument(
        "--camera-fov",
        type=float,
        default=None,
        help="Recording camera field of view.",
    )
    parser.add_argument(
        "--camera-res",
        type=int,
        nargs=2,
        default=(1280, 720),
        metavar=("WIDTH", "HEIGHT"),
        help="Recording resolution.",
    )
    parser.add_argument(
        "--record-fps",
        type=float,
        default=None,
        help="Output video FPS. Defaults to the environment recording FPS.",
    )
    parser.add_argument(
        "--vis",
        action="store_true",
        help="Enable viewer while recording.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Genesis random seed.",
    )
    return parser.parse_args()


def resolve_repo_path(path: str | Path) -> Path:
    resolved_path = Path(path).expanduser()
    if not resolved_path.is_absolute():
        resolved_path = REPO_ROOT / resolved_path
    return resolved_path.resolve()


def load_task_module(task_script: Path) -> ModuleType:
    module_name = f"_libero_record_task_{task_script.stem.replace('.', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, task_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load task script: {task_script}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    if not hasattr(module, "SCENE_YAML"):
        raise AttributeError(f"{task_script} does not define SCENE_YAML.")
    if not callable(getattr(module, "run_task", None)):
        raise AttributeError(f"{task_script} does not define callable run_task(env).")
    return module


def task_output_stem(task_script: Path) -> str:
    stem = task_script.name
    if stem.endswith(".py"):
        stem = stem[:-3]
    return stem.replace(".", "_")


def default_output_path(task_script: Path, output_dir: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_dir / f"{task_output_stem(task_script)}_{timestamp}.mp4"


def build_env(task_module: ModuleType, args: argparse.Namespace) -> UnisisBaseEnv:
    camera_pos = args.camera_pos or getattr(task_module, "CAMERA_POS", None)
    camera_lookat = args.camera_lookat or getattr(task_module, "CAMERA_LOOKAT", None)
    camera_fov = args.camera_fov or getattr(task_module, "CAMERA_FOV", None)
    return UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": args.seed} if args.seed is not None else {},
            show_viewer=args.vis,
            enable_unity_sync=False,
            auto_add_ground=False,
            recording_camera_pos=tuple(camera_pos) if camera_pos is not None else None,
            recording_camera_lookat=(
                tuple(camera_lookat) if camera_lookat is not None else None
            ),
            recording_camera_fov=camera_fov,
            recording_camera_res=tuple(args.camera_res),
        )
    )


def main() -> None:
    args = parse_args()
    if args.settle_steps is not None and args.settle_steps < 0:
        raise ValueError("--settle-steps must be non-negative.")
    if args.post_task_steps < 0:
        raise ValueError("--post-task-steps must be non-negative.")
    if args.record_fps is not None and args.record_fps <= 0.0:
        raise ValueError("--record-fps must be positive.")
    if args.camera_res[0] <= 0 or args.camera_res[1] <= 0:
        raise ValueError("--camera-res values must be positive.")

    task_script = resolve_repo_path(args.task_script)
    task_module = load_task_module(task_script)
    scene_yaml_path = resolve_repo_path(getattr(task_module, "SCENE_YAML"))
    output_path = (
        resolve_repo_path(args.output)
        if args.output is not None
        else resolve_repo_path(default_output_path(task_script, args.output_dir))
    )
    settle_steps = (
        args.settle_steps
        if args.settle_steps is not None
        else int(getattr(task_module, "PRE_TASK_SETTLE_STEPS", 200))
    )

    checker = LiberoGoalChecker.from_scene_yaml(scene_yaml_path)
    env = build_env(task_module, args)
    recording_started = False
    try:
        print(f"[libero record] task: {task_script}")
        print(f"[libero record] scene: {scene_yaml_path}")
        print(f"[libero record] output: {output_path}")
        print(f"[libero record] goal: {checker.problem.goal}")

        env.load_scene_from_yaml(
            scene_yaml_path, auto_build=True, create_recording_camera=True
        )
        env.start_recording()
        recording_started = True

        if settle_steps > 0:
            env.step(settle_steps)
        task_module.run_task(env)
        if args.post_task_steps > 0:
            env.step(args.post_task_steps)

        result = checker.evaluate(env, draw_debug_regions=True)
        print(f"[libero record] success: {result.success}")
        for predicate in result.predicate_results:
            print(f"[libero record] {predicate.expression}: {predicate.success}")
    finally:
        if recording_started:
            env.stop_recording(output_path, fps=args.record_fps)
            print(f"[libero record] saved video: {output_path}")
        env.close()


if __name__ == "__main__":
    main()
