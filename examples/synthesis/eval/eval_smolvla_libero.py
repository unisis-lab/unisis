"""
Evaluate a LeRobot policy on LIBERO tasks in Unisis synthesis scenes.

Usage:
    uv run python examples/synthesis/eval/eval_smolvla_libero.py \
      --policy.path=./outputs/train/smolvla_libero_batch64_10k/checkpoints/100000/pretrained_model \
      --policy.device=cuda \
      --policy.empty-cameras=1 \
      --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
      --eval.n-episodes=10 \
      --seed=42 \
      --rename-map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
      --output-dir=./outputs/eval/smolvla_libero_batch64_10k_1
"""

from __future__ import annotations

import os

os.environ.setdefault("UNISIS_DISABLE_UNITY", "1")

import argparse
import importlib.util
import multiprocessing as mp
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.synthesis.eval.eval_common import (  # noqa: E402
    DEFAULT_CAMERA_RES,
    DEFAULT_NUM_STEPS_WAIT,
    DEFAULT_RENAME_MAP,
    DEFAULT_REPLAY_HZ,
    ActionDebugConfig,
    CameraPreviewConfig,
    EpisodeResult,
    PolicyBundle,
    TaskEvalResult,
    TaskSpec,
    aggregate_eval_results,
    evaluate_task,
    parse_rename_map,
    resolve_repo_path,
    write_eval_info,
)
from examples.synthesis.libero.libero_common import load_libero_scene_spec  # noqa: E402

SUPPORTED_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)
LIBERO_TASK_ROOT = REPO_ROOT / "examples" / "synthesis" / "libero"


def parse_int_list(raw: str | None) -> list[int] | None:
    if raw is None or raw.strip() == "":
        return None
    values: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value < 0:
            raise argparse.ArgumentTypeError("task ids must be non-negative")
        values.append(value)
    return values or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a LeRobot policy on LIBERO synthesis scenes."
    )
    parser.add_argument(
        "--policy.path",
        "--policy-path",
        dest="policy_path",
        required=True,
        help="Local or Hub pretrained policy path.",
    )
    parser.add_argument(
        "--policy.device",
        "--policy-device",
        dest="policy_device",
        default="cuda",
        help="Policy device, e.g. cuda or cpu.",
    )
    parser.add_argument(
        "--policy.empty-cameras",
        "--policy-empty-cameras",
        dest="policy_empty_cameras",
        type=int,
        default=None,
        help="Override policy empty_cameras (SmolVLA LIBERO typically uses 1).",
    )
    parser.add_argument(
        "--policy.chunk-size",
        "--policy-chunk-size",
        dest="policy_chunk_size",
        type=int,
        default=None,
        help="Override policy chunk_size. Defaults to the checkpoint config.",
    )
    parser.add_argument(
        "--policy.n-action-steps",
        "--policy-n-action-steps",
        dest="policy_n_action_steps",
        type=int,
        default=None,
        help="Override policy n_action_steps. Defaults to the checkpoint config.",
    )
    parser.add_argument(
        "--env.task",
        "--env-task",
        dest="env_task",
        default=",".join(SUPPORTED_SUITES),
        help="Comma-separated LIBERO suites to evaluate.",
    )
    parser.add_argument(
        "--env.task-ids",
        "--env-task-ids",
        dest="env_task_ids",
        type=parse_int_list,
        default=None,
        help="Optional 0-based task indices within each suite.",
    )
    parser.add_argument(
        "--env.max-parallel-tasks",
        "--env-max-parallel-tasks",
        dest="env_max_parallel_tasks",
        type=int,
        default=1,
        help="Maximum number of tasks to evaluate in parallel.",
    )
    parser.add_argument(
        "--eval.n-episodes",
        "--eval-n-episodes",
        dest="eval_n_episodes",
        type=int,
        default=10,
        help="Number of episodes per task.",
    )
    parser.add_argument(
        "--eval.batch-size",
        "--eval-batch-size",
        dest="eval_batch_size",
        type=int,
        default=1,
        help="Reserved for lerobot-eval compatibility; must remain 1 for Genesis.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Shared random seed for Genesis and policy/model inference.",
    )
    parser.add_argument(
        "--rename-map",
        default=None,
        help="JSON rename map for policy observation keys.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for eval_info.json and logs.",
    )
    parser.add_argument(
        "--task-script",
        type=Path,
        default=None,
        help="Evaluate a single task script instead of full suites.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override per-episode step horizon.",
    )
    parser.add_argument(
        "--num-steps-wait",
        type=int,
        default=DEFAULT_NUM_STEPS_WAIT,
        help="No-op control steps after settle before policy rollout.",
    )
    parser.add_argument(
        "--replay-hz",
        type=float,
        default=DEFAULT_REPLAY_HZ,
        help=(
            "Policy control frequency in Hz. Official LIBERO rollouts use a "
            f"20 Hz control loop by default; adjust only when the recorded action "
            "semantics require a different execution rate."
        ),
    )
    parser.add_argument(
        "--camera-res",
        type=int,
        nargs=2,
        default=DEFAULT_CAMERA_RES,
        metavar=("WIDTH", "HEIGHT"),
        help="Policy camera resolution.",
    )
    parser.add_argument(
        "--vis",
        action="store_true",
        help="Enable the simulator viewer.",
    )
    parser.add_argument(
        "--libero-y-flip",
        action="store_true",
        help="Apply legacy LIBERO Y-axis action flip in ReplayEnv.",
    )
    parser.add_argument(
        "--no-early-stop",
        action="store_true",
        help="Disable early stopping when the goal becomes satisfied.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load policy and processors from local files only.",
    )
    parser.add_argument(
        "--debug-actions",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Print postprocessed policy actions during rollout. "
            "Defaults to on when --task-script is used."
        ),
    )
    parser.add_argument(
        "--debug-actions-interval",
        type=int,
        default=1,
        help="Print every N action steps when --debug-actions is enabled.",
    )
    parser.add_argument(
        "--debug-actions-limit",
        type=int,
        default=500,
        help="Maximum number of rollout steps to print per episode.",
    )
    parser.add_argument(
        "--show-cameras",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Show a live OpenCV window with front and wrist camera views. "
            "Defaults to on when --task-script is used."
        ),
    )
    parser.add_argument(
        "--show-cameras-interval",
        type=int,
        default=1,
        help="Refresh the camera preview every N rollout steps.",
    )
    parser.add_argument(
        "--show-cameras-scale",
        type=int,
        default=2,
        help="Upscale factor for the camera preview window.",
    )
    parser.add_argument(
        "--record-cameras",
        action="store_true",
        help="Record side-by-side front and wrist OpenCV camera output to mp4.",
    )
    parser.add_argument(
        "--record-cameras-dir",
        type=Path,
        default=None,
        help=(
            "Directory for per-episode camera mp4 files. Defaults to output-dir/videos."
        ),
    )
    parser.add_argument(
        "--record-cameras-fps",
        type=float,
        default=None,
        help=(
            "Recorded mp4 fps. Defaults to replay-hz divided by show-cameras-interval."
        ),
    )
    parser.add_argument(
        "--progress-log-interval",
        type=int,
        default=50,
        help="Print rollout progress every N steps (0 disables).",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.eval_n_episodes < 1:
        raise ValueError("--eval.n-episodes must be at least 1.")
    if args.eval_batch_size != 1:
        raise ValueError("Genesis evaluation only supports --eval.batch-size=1.")
    if args.env_max_parallel_tasks < 1:
        raise ValueError("--env.max-parallel-tasks must be at least 1.")
    if args.policy_chunk_size is not None and args.policy_chunk_size < 1:
        raise ValueError("--policy.chunk-size must be at least 1 when provided.")
    if args.policy_n_action_steps is not None and args.policy_n_action_steps < 1:
        raise ValueError("--policy.n-action-steps must be at least 1 when provided.")
    if (
        args.policy_chunk_size is not None
        and args.policy_n_action_steps is not None
        and args.policy_n_action_steps > args.policy_chunk_size
    ):
        raise ValueError("--policy.n-action-steps must be <= --policy.chunk-size.")
    if args.num_steps_wait < 0:
        raise ValueError("--num-steps-wait must be non-negative.")
    if args.replay_hz <= 0.0:
        raise ValueError("--replay-hz must be positive.")
    if args.camera_res[0] <= 0 or args.camera_res[1] <= 0:
        raise ValueError("--camera-res values must be positive.")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be at least 1 when provided.")
    if args.debug_actions_interval < 1:
        raise ValueError("--debug-actions-interval must be at least 1.")
    if args.debug_actions_limit < 1:
        raise ValueError("--debug-actions-limit must be at least 1.")
    if args.show_cameras_interval < 1:
        raise ValueError("--show-cameras-interval must be at least 1.")
    if args.show_cameras_scale < 1:
        raise ValueError("--show-cameras-scale must be at least 1.")
    if args.record_cameras_fps is not None and args.record_cameras_fps <= 0.0:
        raise ValueError("--record-cameras-fps must be positive when provided.")
    if args.progress_log_interval < 0:
        raise ValueError("--progress-log-interval must be non-negative.")
    if args.show_cameras and args.env_max_parallel_tasks > 1:
        raise ValueError(
            "--show-cameras requires --env.max-parallel-tasks=1 "
            "(OpenCV preview is not supported in worker processes)."
        )


def build_action_debug_config(args: argparse.Namespace) -> ActionDebugConfig:
    enabled = args.debug_actions
    if enabled is None:
        enabled = args.task_script is not None
    return ActionDebugConfig(
        enabled=enabled,
        interval=args.debug_actions_interval,
        limit=args.debug_actions_limit,
    )


def build_camera_preview_config(args: argparse.Namespace) -> CameraPreviewConfig:
    enabled = args.show_cameras
    if enabled is None:
        enabled = args.task_script is not None
    video_dir = None
    if args.record_cameras:
        video_dir = resolve_repo_path(
            args.record_cameras_dir or args.output_dir / "videos",
            repo_root=REPO_ROOT,
        )
    video_fps = args.record_cameras_fps
    if video_fps is None:
        video_fps = args.replay_hz / float(args.show_cameras_interval)
    return CameraPreviewConfig(
        enabled=enabled,
        interval=args.show_cameras_interval,
        scale=args.show_cameras_scale,
        record_video=args.record_cameras,
        video_dir=video_dir,
        video_fps=video_fps,
    )


def load_task_module(task_script: Path) -> ModuleType:
    module_name = (
        f"_libero_policy_eval_{abs(hash(task_script))}_"
        f"{task_script.stem.replace('.', '_')}"
    )
    spec = importlib.util.spec_from_file_location(module_name, task_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load task script: {task_script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "SCENE_YAML"):
        raise AttributeError(f"{task_script} does not define SCENE_YAML.")
    return module


def task_spec_from_script(task_script: Path, *, suite: str | None = None) -> TaskSpec:
    module = load_task_module(task_script)
    scene_yaml = resolve_repo_path(getattr(module, "SCENE_YAML"), repo_root=REPO_ROOT)
    scene_spec = load_libero_scene_spec(scene_yaml)
    inferred_suite = suite or task_script.parent.name
    settle_steps = int(
        getattr(
            module,
            "PRE_TASK_SETTLE_STEPS",
            scene_spec.pre_task_settle_steps,
        )
    )
    return TaskSpec(
        suite=inferred_suite,
        task_script=task_script.resolve(),
        scene_yaml=scene_yaml,
        task_text=scene_spec.language,
        pre_task_settle_steps=settle_steps,
    )


def discover_tasks(
    suites: list[str],
    *,
    task_ids: list[int] | None,
    single_task_script: Path | None,
) -> list[TaskSpec]:
    if single_task_script is not None:
        return [task_spec_from_script(single_task_script.resolve())]

    tasks: list[TaskSpec] = []
    for suite in suites:
        if suite not in SUPPORTED_SUITES:
            raise ValueError(
                f"Unsupported suite {suite!r}. Supported: {', '.join(SUPPORTED_SUITES)}"
            )
        suite_dir = LIBERO_TASK_ROOT / suite
        if not suite_dir.is_dir():
            raise FileNotFoundError(f"Suite directory not found: {suite_dir}")
        scripts = sorted(suite_dir.glob("*.yaml.py"))
        if task_ids is not None:
            selected: list[Path] = []
            for task_id in task_ids:
                if task_id >= len(scripts):
                    raise IndexError(
                        f"Task id {task_id} is out of range for suite {suite!r} "
                        f"({len(scripts)} tasks)."
                    )
                selected.append(scripts[task_id])
            scripts = selected
        for script in scripts:
            tasks.append(task_spec_from_script(script, suite=suite))
    return tasks


def _worker_evaluate_task(payload: dict[str, Any]) -> dict[str, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    # Parallel mode reseeds each task worker before loading its policy. This differs
    # from single-process mode, where one RNG stream is shared across all tasks.
    if payload["seed"] is not None:
        from lerobot.utils.random_utils import set_seed

        set_seed(payload["seed"])
        print(
            f"[eval] random seed={payload['seed']} (Genesis and policy/model; worker)"
        )
    task_payload = payload["task"]
    task = TaskSpec(
        suite=task_payload["suite"],
        task_script=Path(task_payload["task_script"]),
        scene_yaml=Path(task_payload["scene_yaml"]),
        task_text=task_payload["task_text"],
        pre_task_settle_steps=task_payload["pre_task_settle_steps"],
    )
    policy_bundle = PolicyBundle.load(
        policy_path=payload["policy_path"],
        device=payload["policy_device"],
        rename_map=payload["rename_map"],
        empty_cameras=payload["policy_empty_cameras"],
        chunk_size=payload["policy_chunk_size"],
        n_action_steps=payload["policy_n_action_steps"],
        local_files_only=payload["local_files_only"],
    )
    result = evaluate_task(
        task,
        policy_bundle,
        n_episodes=payload["eval_n_episodes"],
        max_steps=payload["max_steps"],
        num_steps_wait=payload["num_steps_wait"],
        replay_hz=payload["replay_hz"],
        show_viewer=payload["show_viewer"],
        camera_res=tuple(payload["camera_res"]),
        libero_y_flip=payload["libero_y_flip"],
        early_stop_on_success=payload["early_stop_on_success"],
        action_debug=ActionDebugConfig(
            enabled=bool(payload.get("debug_actions")),
            interval=int(payload.get("debug_actions_interval", 1)),
            limit=int(payload.get("debug_actions_limit", 500)),
        ),
        camera_preview_config=CameraPreviewConfig(
            enabled=bool(payload.get("show_cameras")),
            interval=int(payload.get("show_cameras_interval", 1)),
            scale=int(payload.get("show_cameras_scale", 2)),
            record_video=bool(payload.get("record_cameras")),
            video_dir=(
                Path(payload["record_cameras_dir"])
                if payload.get("record_cameras_dir") is not None
                else None
            ),
            video_fps=float(payload.get("record_cameras_fps", DEFAULT_REPLAY_HZ)),
        ),
        progress_log_interval=int(payload.get("progress_log_interval", 50)),
        seed=payload["seed"],
    )
    return {
        "suite": result.suite,
        "task_name": result.task_name,
        "task_script": str(result.task_script),
        "scene_yaml": str(result.scene_yaml),
        "task_text": result.task_text,
        "episodes": [
            {
                "episode_index": episode.episode_index,
                "success": episode.success,
                "steps": episode.steps,
                "error": episode.error,
                "video_path": episode.video_path,
            }
            for episode in result.episodes
        ],
    }


def run_tasks(args: argparse.Namespace, tasks: list[TaskSpec]) -> list[TaskEvalResult]:
    rename_map = (
        parse_rename_map(args.rename_map)
        if args.rename_map is not None
        else dict(DEFAULT_RENAME_MAP)
    )
    worker_payload = {
        "policy_path": str(resolve_repo_path(args.policy_path, repo_root=REPO_ROOT)),
        "policy_device": args.policy_device,
        "rename_map": rename_map,
        "policy_empty_cameras": args.policy_empty_cameras,
        "policy_chunk_size": args.policy_chunk_size,
        "policy_n_action_steps": args.policy_n_action_steps,
        "local_files_only": args.local_files_only,
        "seed": args.seed,
        "eval_n_episodes": args.eval_n_episodes,
        "max_steps": args.max_steps,
        "num_steps_wait": args.num_steps_wait,
        "replay_hz": args.replay_hz,
        "show_viewer": args.vis,
        "camera_res": list(args.camera_res),
        "libero_y_flip": args.libero_y_flip,
        "early_stop_on_success": not args.no_early_stop,
        "debug_actions": (
            args.debug_actions
            if args.debug_actions is not None
            else args.task_script is not None
        ),
        "debug_actions_interval": args.debug_actions_interval,
        "debug_actions_limit": args.debug_actions_limit,
        "show_cameras": (
            args.show_cameras
            if args.show_cameras is not None
            else args.task_script is not None
        ),
        "show_cameras_interval": args.show_cameras_interval,
        "show_cameras_scale": args.show_cameras_scale,
        "record_cameras": args.record_cameras,
        "record_cameras_dir": (
            str(
                resolve_repo_path(
                    args.record_cameras_dir or args.output_dir / "videos",
                    repo_root=REPO_ROOT,
                )
            )
            if args.record_cameras
            else None
        ),
        "record_cameras_fps": (
            args.record_cameras_fps
            if args.record_cameras_fps is not None
            else args.replay_hz / float(args.show_cameras_interval)
        ),
        "progress_log_interval": args.progress_log_interval,
    }

    action_debug = build_action_debug_config(args)
    camera_preview_config = build_camera_preview_config(args)

    if args.env_max_parallel_tasks == 1:
        # Seed once for the whole run. Tasks reuse this policy and advance the same
        # RNG stream, so a task's random state depends on earlier task rollouts.
        if args.seed is not None:
            from lerobot.utils.random_utils import set_seed

            set_seed(args.seed)
            print(f"[eval] random seed={args.seed} (Genesis and policy/model)")
        policy_bundle = PolicyBundle.load(
            policy_path=worker_payload["policy_path"],
            device=worker_payload["policy_device"],
            rename_map=rename_map,
            empty_cameras=args.policy_empty_cameras,
            chunk_size=args.policy_chunk_size,
            n_action_steps=args.policy_n_action_steps,
            local_files_only=args.local_files_only,
        )
        results: list[TaskEvalResult] = []
        for task in tasks:
            print(
                f"[eval] starting {task.suite}/{task.task_script.name} "
                f"({args.eval_n_episodes} episodes)"
            )
            result = evaluate_task(
                task,
                policy_bundle,
                n_episodes=args.eval_n_episodes,
                max_steps=args.max_steps,
                num_steps_wait=args.num_steps_wait,
                replay_hz=args.replay_hz,
                show_viewer=args.vis,
                camera_res=tuple(args.camera_res),
                libero_y_flip=args.libero_y_flip,
                early_stop_on_success=not args.no_early_stop,
                action_debug=action_debug,
                camera_preview_config=camera_preview_config,
                progress_log_interval=args.progress_log_interval,
                seed=args.seed,
            )
            print(
                f"[eval] finished {task.suite}/{task.task_script.name}: "
                f"pc_success={result.pc_success:.3f}"
            )
            results.append(result)
        return results

    mp_ctx = mp.get_context("spawn")
    payloads = [
        {
            **worker_payload,
            "task": {
                "suite": task.suite,
                "task_script": str(task.task_script),
                "scene_yaml": str(task.scene_yaml),
                "task_text": task.task_text,
                "pre_task_settle_steps": task.pre_task_settle_steps,
            },
        }
        for task in tasks
    ]
    results = []
    with mp_ctx.Pool(processes=args.env_max_parallel_tasks) as pool:
        for payload, raw_result in zip(
            tasks, pool.map(_worker_evaluate_task, payloads)
        ):
            episodes = [
                EpisodeResult(
                    episode_index=episode["episode_index"],
                    success=episode["success"],
                    steps=episode["steps"],
                    error=episode["error"],
                    video_path=episode.get("video_path"),
                )
                for episode in raw_result["episodes"]
            ]
            result = TaskEvalResult(
                suite=raw_result["suite"],
                task_name=raw_result["task_name"],
                task_script=Path(raw_result["task_script"]),
                scene_yaml=Path(raw_result["scene_yaml"]),
                task_text=raw_result["task_text"],
                episodes=episodes,
            )
            print(
                f"[eval] finished {payload.suite}/{payload.task_script.name}: "
                f"pc_success={result.pc_success:.3f}"
            )
            results.append(result)
    return results


def print_summary(task_results: list[TaskEvalResult]) -> None:
    aggregated = aggregate_eval_results(task_results)
    print("[eval] ===== summary =====")
    print(
        "[eval] overall pc_success="
        f"{aggregated['overall']['pc_success']:.3f} "
        f"({aggregated['overall']['successes']}/{aggregated['overall']['episodes']})"
    )
    for suite, stats in sorted(aggregated["per_suite"].items()):
        print(
            f"[eval] {suite}: pc_success={stats['pc_success']:.3f} "
            f"({stats['successes']}/{stats['episodes']})"
        )
    for task_key, stats in sorted(aggregated["per_task"].items()):
        print(f"[eval] {task_key}: pc_success={stats['pc_success']:.3f}")
    print("[eval] ===================")


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)

    suites = [item.strip() for item in args.env_task.split(",") if item.strip()]
    single_task_script = (
        resolve_repo_path(args.task_script, repo_root=REPO_ROOT)
        if args.task_script is not None
        else None
    )
    tasks = discover_tasks(
        suites,
        task_ids=args.env_task_ids,
        single_task_script=single_task_script,
    )
    if not tasks:
        raise RuntimeError("No LIBERO tasks selected for evaluation.")

    rename_map = (
        parse_rename_map(args.rename_map)
        if args.rename_map is not None
        else dict(DEFAULT_RENAME_MAP)
    )
    camera_preview_config = build_camera_preview_config(args)
    task_results = run_tasks(args, tasks)
    aggregated = aggregate_eval_results(task_results)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "policy_path": str(
                resolve_repo_path(args.policy_path, repo_root=REPO_ROOT)
            ),
            "policy_device": args.policy_device,
            "policy_empty_cameras": args.policy_empty_cameras,
            "policy_chunk_size": args.policy_chunk_size,
            "policy_n_action_steps": args.policy_n_action_steps,
            "env_task": suites,
            "env_task_ids": args.env_task_ids,
            "eval_n_episodes": args.eval_n_episodes,
            "seed": args.seed,
            "rename_map": rename_map,
            "max_steps": args.max_steps,
            "num_steps_wait": args.num_steps_wait,
            "replay_hz": args.replay_hz,
            "camera_res": list(args.camera_res),
            "libero_y_flip": args.libero_y_flip,
            "early_stop_on_success": not args.no_early_stop,
            "show_cameras": camera_preview_config.enabled,
            "show_cameras_interval": args.show_cameras_interval,
            "show_cameras_scale": args.show_cameras_scale,
            "record_cameras": args.record_cameras,
            "record_cameras_dir": (
                str(camera_preview_config.video_dir)
                if camera_preview_config.video_dir is not None
                else None
            ),
            "record_cameras_fps": camera_preview_config.video_fps,
            "progress_log_interval": args.progress_log_interval,
        },
        **aggregated,
    }
    output_path = write_eval_info(
        resolve_repo_path(args.output_dir, repo_root=REPO_ROOT), payload
    )
    print_summary(task_results)
    print(f"[eval] wrote {output_path}")


if __name__ == "__main__":
    main()
