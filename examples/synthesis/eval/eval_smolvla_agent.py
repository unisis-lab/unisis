"""Evaluate a SmolVLA/LeRobot policy on one Agent-generated task.

The Agent script is used only as task metadata: this evaluator reads
``SCENE_YAML``, ``TASK_TEXT``, ``PRE_STEPS``, and optionally ``SUBTASKS_JSON``.
It does not execute the Agent-generated primitive plan. Policy actions drive the
robot through ``ReplayEnv`` using the same observation/action preprocessing as
``eval_smolvla_libero.py``.

Typical command (run from the repository root):

    uv run python examples/synthesis/eval/eval_smolvla_agent.py \
        --policy.path=./output/train/smolvla/pretrained_model \
        --policy.device=cpu \
        --policy.empty-cameras=1 \
        --task-script \
          output/new_generate_scene/002_living_room/agent/<run_id>/latest.py \
        --eval.n-episodes=10 \
        --max-steps=500 \
        --replay-hz=10 \
        --camera-pos 2.0346 -0.0174 2.3629 \
        --camera-lookat 1.2970 -0.0111 1.6876 \
        --camera-fov 40 \
        --output-dir=./output/eval/002_living_room

Agent completion checking is enabled by default. During rollout it calls
``evaluate_final_subtasks`` every 10 policy action steps and stops early on
success. It checks once more after rollout and performs only Agent subtask
checks (no primitive checks and no LIBERO goal check). Disable it with:

    --no-check-agent

When checking is disabled, episodes still run and videos can still be recorded,
but ``success`` and ``pc_success`` are written as JSON ``null``. Legacy Agent
scripts without ``SUBTASKS_JSON`` can be evaluated with ``--no-check-agent`` or
repaired first:

    uv run python examples/synthesis/agent/repair_agent_script_subtasks.py \
        path/to/legacy.py

The Agent scene does not define the policy's main camera. ``--camera-pos`` and
``--camera-lookat`` are therefore required. A wrist camera is attached to the
robot automatically. The default policy image resolution is 256x256.
"""

from __future__ import annotations

import os

os.environ.setdefault("UNISIS_DISABLE_UNITY", "1")

import argparse
import ast
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.synthesis.eval.eval_common import (  # noqa: E402
    DEFAULT_CAMERA_RES,
    DEFAULT_NUM_STEPS_WAIT,
    DEFAULT_RENAME_MAP,
    DEFAULT_REPLAY_HZ,
    ActionDebugConfig,
    CameraPreview,
    CameraPreviewConfig,
    PolicyBundle,
    PolicyEvalEnv,
    parse_rename_map,
    resolve_repo_path,
    write_eval_info,
)
from unisis.engine.config import Device  # noqa: E402
from unisis.synthesis.agent import evaluate_final_subtasks  # noqa: E402
from unisis.synthesis.utils import BaseEnvConfig  # noqa: E402

DEFAULT_MAX_STEPS = 500


@dataclass(frozen=True)
class AgentTaskSpec:
    task_script: Path
    scene_yaml: Path
    task_text: str
    pre_task_settle_steps: int
    subtasks: list[dict[str, Any]]


@dataclass
class AgentEpisodeResult:
    episode_index: int
    success: bool | None
    steps: int
    error: str | None = None
    video_path: str | None = None
    final_evaluation: dict[str, Any] | None = None


@dataclass
class AgentTaskEvalResult:
    task: AgentTaskSpec
    episodes: list[AgentEpisodeResult] = field(default_factory=list)

    @property
    def pc_success(self) -> float | None:
        checked = [episode for episode in self.episodes if episode.success is not None]
        if not checked:
            return None
        return sum(bool(episode.success) for episode in checked) / len(checked)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a LeRobot policy on one Agent-generated task."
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
        help="Override policy empty_cameras.",
    )
    parser.add_argument(
        "--policy.chunk-size",
        "--policy-chunk-size",
        dest="policy_chunk_size",
        type=int,
        default=None,
        help="Override policy chunk_size.",
    )
    parser.add_argument(
        "--policy.n-action-steps",
        "--policy-n-action-steps",
        dest="policy_n_action_steps",
        type=int,
        default=None,
        help="Override policy n_action_steps.",
    )
    parser.add_argument(
        "--task-script",
        "--agent-script",
        dest="task_script",
        type=Path,
        required=True,
        help="Agent-generated latest.py or repaired script.",
    )
    parser.add_argument(
        "--task-text",
        default=None,
        help="Override TASK_TEXT from the Agent script.",
    )
    parser.add_argument(
        "--eval.n-episodes",
        "--eval-n-episodes",
        dest="eval_n_episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes. Defaults to 10.",
    )
    parser.add_argument(
        "--eval.batch-size",
        "--eval-batch-size",
        dest="eval_batch_size",
        type=int,
        default=1,
        help="Compatibility option; Genesis evaluation requires 1.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help=f"Policy steps per episode. Defaults to {DEFAULT_MAX_STEPS}.",
    )
    parser.add_argument(
        "--num-steps-wait",
        type=int,
        default=DEFAULT_NUM_STEPS_WAIT,
        help=(
            "Arm-still, gripper-open action steps after reset/settle. Defaults to 10."
        ),
    )
    parser.add_argument(
        "--replay-hz",
        type=float,
        default=DEFAULT_REPLAY_HZ,
        help="Policy control frequency in Hz. Defaults to 20.",
    )
    parser.add_argument(
        "--camera-pos",
        type=float,
        nargs=3,
        required=True,
        metavar=("X", "Y", "Z"),
        help="Front policy camera world position.",
    )
    parser.add_argument(
        "--camera-lookat",
        type=float,
        nargs=3,
        required=True,
        metavar=("X", "Y", "Z"),
        help="Front policy camera world look-at point.",
    )
    parser.add_argument(
        "--camera-fov",
        type=float,
        default=40.0,
        help="Front policy camera field of view. Defaults to 40 degrees.",
    )
    parser.add_argument(
        "--camera-res",
        type=int,
        nargs=2,
        default=DEFAULT_CAMERA_RES,
        metavar=("WIDTH", "HEIGHT"),
        help="Policy image resolution. Defaults to 256 256.",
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
        help="Directory for eval_info.json and optional videos.",
    )
    parser.add_argument(
        "--check-agent",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run periodic early-stop checks during rollout and a final Agent "
            "subtask check afterward."
        ),
    )
    parser.add_argument(
        "--agent-check-settle-steps",
        type=int,
        default=0,
        help=(
            "Simulation settle steps before the final Agent check only. Defaults to 0."
        ),
    )
    parser.add_argument(
        "--early-stop-check-interval",
        type=int,
        default=10,
        help=(
            "Check Agent success every N executed policy action steps and stop "
            "early on success. Defaults to 10."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Shared random seed for Genesis and policy/model inference.",
    )
    parser.add_argument(
        "--vis",
        action="store_true",
        help="Enable the Genesis viewer.",
    )
    parser.add_argument(
        "--add-floor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add a ground plane when the scene YAML does not contain one (default: on).",
    )
    parser.add_argument(
        "--libero-y-flip",
        action="store_true",
        help="Apply the legacy ReplayEnv Y-axis action flip.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load policy and processors from local files only.",
    )
    parser.add_argument(
        "--debug-actions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Print postprocessed policy actions during rollout.",
    )
    parser.add_argument(
        "--debug-actions-interval",
        type=int,
        default=1,
        help="Print every N action steps.",
    )
    parser.add_argument(
        "--debug-actions-limit",
        type=int,
        default=500,
        help="Maximum action steps to print per episode.",
    )
    parser.add_argument(
        "--show-cameras",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show a live OpenCV front/wrist preview.",
    )
    parser.add_argument(
        "--show-cameras-interval",
        type=int,
        default=1,
        help="Refresh camera preview every N policy steps.",
    )
    parser.add_argument(
        "--show-cameras-scale",
        type=int,
        default=2,
        help="Camera preview upscale factor.",
    )
    parser.add_argument(
        "--record-cameras",
        action="store_true",
        help="Record front/wrist camera panels to MP4.",
    )
    parser.add_argument(
        "--record-cameras-dir",
        type=Path,
        default=None,
        help="Video root. Defaults to <output-dir>/videos.",
    )
    parser.add_argument(
        "--record-cameras-fps",
        type=float,
        default=None,
        help="MP4 fps. Defaults to replay-hz / preview interval.",
    )
    parser.add_argument(
        "--progress-log-interval",
        type=int,
        default=50,
        help="Print rollout progress every N steps; 0 disables.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.eval_n_episodes < 1:
        raise ValueError("--eval.n-episodes must be at least 1.")
    if args.eval_batch_size != 1:
        raise ValueError("Genesis evaluation only supports --eval.batch-size=1.")
    if args.max_steps < 1:
        raise ValueError("--max-steps must be at least 1.")
    if args.num_steps_wait < 0:
        raise ValueError("--num-steps-wait must be non-negative.")
    if args.replay_hz <= 0.0:
        raise ValueError("--replay-hz must be positive.")
    if args.camera_res[0] <= 0 or args.camera_res[1] <= 0:
        raise ValueError("--camera-res values must be positive.")
    if not 0.0 < args.camera_fov < 180.0:
        raise ValueError("--camera-fov must be between 0 and 180 degrees.")
    if args.agent_check_settle_steps < 0:
        raise ValueError("--agent-check-settle-steps must be non-negative.")
    if args.early_stop_check_interval < 1:
        raise ValueError("--early-stop-check-interval must be at least 1.")
    if args.policy_chunk_size is not None and args.policy_chunk_size < 1:
        raise ValueError("--policy.chunk-size must be at least 1.")
    if args.policy_n_action_steps is not None and args.policy_n_action_steps < 1:
        raise ValueError("--policy.n-action-steps must be at least 1.")
    if (
        args.policy_chunk_size is not None
        and args.policy_n_action_steps is not None
        and args.policy_n_action_steps > args.policy_chunk_size
    ):
        raise ValueError("--policy.n-action-steps must be <= --policy.chunk-size.")
    for name in (
        "debug_actions_interval",
        "debug_actions_limit",
        "show_cameras_interval",
        "show_cameras_scale",
    ):
        if int(getattr(args, name)) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be at least 1.")
    if args.record_cameras_fps is not None and args.record_cameras_fps <= 0.0:
        raise ValueError("--record-cameras-fps must be positive.")
    if args.progress_log_interval < 0:
        raise ValueError("--progress-log-interval must be non-negative.")


def read_literal_constants(script_path: Path) -> dict[str, Any]:
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    constants: dict[str, Any] = {}
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if node.value is None:
            continue
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            try:
                constants[target.id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
    if "SCENE_YAML" not in constants:
        raise ValueError(f"{script_path} does not define literal SCENE_YAML.")
    return constants


def resolve_agent_scene_path(scene_reference: str | Path, script_path: Path) -> Path:
    reference = Path(scene_reference).expanduser()
    candidates = [reference] if reference.is_absolute() else []
    if not reference.is_absolute():
        candidates.extend((script_path.parent / reference, REPO_ROOT / reference))
    candidates.extend(parent / reference.name for parent in script_path.parent.parents)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not resolve scene YAML {scene_reference!r} from {script_path}."
    )


def resolve_policy_path(path: str | Path) -> Path:
    resolved = resolve_repo_path(path, repo_root=REPO_ROOT)
    if (resolved / "config.json").is_file():
        return resolved
    pretrained_model = resolved / "pretrained_model"
    if (pretrained_model / "config.json").is_file():
        print(
            f"[eval] resolved checkpoint directory {resolved} to {pretrained_model}",
            flush=True,
        )
        return pretrained_model
    return resolved


def load_agent_task(
    script_path: Path,
    *,
    task_text_override: str | None,
    require_subtasks: bool,
) -> AgentTaskSpec:
    constants = read_literal_constants(script_path)
    scene_yaml = resolve_agent_scene_path(constants["SCENE_YAML"], script_path)
    task_text = str(
        task_text_override or constants.get("TASK_TEXT") or script_path.stem
    )
    subtasks: list[dict[str, Any]] = []
    raw_subtasks = constants.get("SUBTASKS_JSON")
    if raw_subtasks is not None:
        parsed = (
            json.loads(raw_subtasks) if isinstance(raw_subtasks, str) else raw_subtasks
        )
        if not isinstance(parsed, list) or not all(
            isinstance(subtask, dict) for subtask in parsed
        ):
            raise ValueError("SUBTASKS_JSON must contain a JSON list of objects.")
        subtasks = parsed
    if require_subtasks and not subtasks:
        raise ValueError(
            f"{script_path} does not contain usable SUBTASKS_JSON. Repair it with: "
            "uv run python examples/synthesis/agent/"
            f"repair_agent_script_subtasks.py {script_path}"
        )
    return AgentTaskSpec(
        task_script=script_path,
        scene_yaml=scene_yaml,
        task_text=task_text,
        pre_task_settle_steps=int(constants.get("PRE_STEPS", 100)),
        subtasks=subtasks,
    )


def build_agent_camera_configs(
    *,
    camera_pos: tuple[float, float, float],
    camera_lookat: tuple[float, float, float],
    camera_fov: float,
    camera_res: tuple[int, int],
) -> list[dict[str, Any]]:
    return [
        {
            "key": "front",
            "kind": "scene",
            "pos": camera_pos,
            "lookat": camera_lookat,
            "res": camera_res,
            "fov": camera_fov,
            "output": ("rgb",),
            "shadow": False,
        },
        {
            "key": "wrist",
            "kind": "entity",
            "link": "auto",
            "res": camera_res,
            "up": (1.0, 0.0, 0.0),
            "shadow": False,
        },
    ]


def build_agent_policy_eval_env(
    task: AgentTaskSpec,
    *,
    camera_pos: tuple[float, float, float],
    camera_lookat: tuple[float, float, float],
    camera_fov: float,
    camera_res: tuple[int, int],
    replay_hz: float,
    show_viewer: bool,
    libero_y_flip: bool,
    add_floor: bool,
    seed: int | None,
) -> PolicyEvalEnv:
    camera_configs = build_agent_camera_configs(
        camera_pos=camera_pos,
        camera_lookat=camera_lookat,
        camera_fov=camera_fov,
        camera_res=camera_res,
    )
    env = PolicyEvalEnv(
        BaseEnvConfig(
            backend="genesis",
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": seed} if seed is not None else {},
            genesis_vis_options_kwargs={"shadow": False},
            show_viewer=show_viewer,
            enable_unity_sync=False,
            auto_add_ground=add_floor,
            recording_camera_pos=camera_pos,
            recording_camera_lookat=camera_lookat,
            recording_camera_fov=camera_fov,
            recording_camera_res=camera_res,
            dataset_camera_configs=camera_configs,
        ),
        scene_yaml_path=task.scene_yaml,
        camera_res=camera_res,
        libero_y_flip=libero_y_flip,
    )
    env.load_scene_from_yaml(
        task.scene_yaml,
        auto_build=False,
        load_sensors=False,
        create_recording_camera=False,
    )
    env.attach_policy_cameras()
    env.build_for_policy_eval(replay_hz=replay_hz)
    return env


def build_preview_config(args: argparse.Namespace) -> CameraPreviewConfig:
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
        enabled=args.show_cameras,
        interval=args.show_cameras_interval,
        scale=args.show_cameras_scale,
        record_video=args.record_cameras,
        video_dir=video_dir,
        video_fps=video_fps,
    )


def log_action(
    action: np.ndarray,
    *,
    episode_index: int,
    step_index: int,
    config: ActionDebugConfig,
) -> None:
    if not config.enabled or step_index >= config.limit:
        return
    if step_index % config.interval != 0:
        return
    print(
        f"[eval][action] episode={episode_index} step={step_index} "
        f"action={np.array2string(action, precision=5, suppress_small=True)}",
        flush=True,
    )


def run_episode(
    env: PolicyEvalEnv,
    policy_bundle: PolicyBundle,
    task: AgentTaskSpec,
    *,
    episode_index: int,
    max_steps: int,
    num_steps_wait: int,
    check_agent: bool,
    agent_check_settle_steps: int,
    early_stop_check_interval: int,
    action_debug: ActionDebugConfig,
    preview: CameraPreview,
    progress_log_interval: int,
) -> AgentEpisodeResult:
    policy_bundle.policy.reset()
    env.reset_episode(
        settle_steps=task.pre_task_settle_steps,
        num_steps_wait=num_steps_wait,
    )
    print(
        f"[eval] episode={episode_index} rollout max_steps={max_steps} "
        f"task={task.task_text!r}",
        flush=True,
    )

    steps = 0
    last_observation: dict[str, Any] | None = None
    try:
        for step_index in range(max_steps):
            raw_observation = env.get_raw_observation()
            last_observation = raw_observation
            batch = policy_bundle.prepare_batch(raw_observation, task.task_text)
            infer_result = policy_bundle.infer(batch)
            action = infer_result.action
            if infer_result.re_inferred:
                print(
                    f"[eval][chunk] episode={episode_index} step={step_index} re-infer",
                    flush=True,
                )
            log_action(
                action,
                episode_index=episode_index,
                step_index=step_index,
                config=action_debug,
            )
            preview.show(
                front_rgb=raw_observation["pixels"]["image"],
                wrist_rgb=raw_observation["pixels"]["image2"],
                episode_index=episode_index,
                step_index=step_index,
                action=action,
            )
            env.step_action(action, sync_reference=infer_result.re_inferred)
            steps = step_index + 1
            if progress_log_interval > 0 and steps % progress_log_interval == 0:
                print(
                    f"[eval][progress] episode={episode_index} "
                    f"step={steps}/{max_steps}",
                    flush=True,
                )
            if check_agent and steps % early_stop_check_interval == 0:
                early_evaluation = evaluate_final_subtasks(
                    env,
                    subtasks=task.subtasks,
                    settle_steps=0,
                )
                early_success = bool(early_evaluation["success"])
                print(
                    f"[eval][agent-check][early] episode={episode_index} "
                    f"step={steps} "
                    f"passed={early_evaluation['passed']}/"
                    f"{early_evaluation['total']} success={early_success}",
                    flush=True,
                )
                if early_success:
                    break

        final_evaluation = None
        success = None
        if check_agent:
            final_evaluation = evaluate_final_subtasks(
                env,
                subtasks=task.subtasks,
                settle_steps=agent_check_settle_steps,
            )
            success = bool(final_evaluation["success"])
            print(
                f"[eval][agent-check] episode={episode_index} "
                f"passed={final_evaluation['passed']}/{final_evaluation['total']} "
                f"success={success}",
                flush=True,
            )
            for subtask_result in final_evaluation["subtasks"]:
                evaluation = subtask_result["evaluation"]
                status = "PASS" if subtask_result["success"] else "FAIL"
                print(
                    f"[eval][agent-check][{status}] "
                    f"subtask={subtask_result['index']} "
                    f"action={subtask_result['action']} "
                    f"reason={evaluation.get('reason')}",
                    flush=True,
                )

        if last_observation is not None:
            final_observation = env.get_raw_observation()
            preview.show(
                front_rgb=final_observation["pixels"]["image"],
                wrist_rgb=final_observation["pixels"]["image2"],
                episode_index=episode_index,
                step_index=steps,
                success=success,
            )
        return AgentEpisodeResult(
            episode_index=episode_index,
            success=success,
            steps=steps,
            final_evaluation=final_evaluation,
        )
    except Exception as exc:
        error = str(exc)
        print(
            f"[eval] episode={episode_index} failed at step={steps}: {error}",
            flush=True,
        )
        return AgentEpisodeResult(
            episode_index=episode_index,
            success=False if check_agent else None,
            steps=steps,
            error=error,
        )


def evaluate_task(
    task: AgentTaskSpec,
    policy_bundle: PolicyBundle,
    args: argparse.Namespace,
) -> AgentTaskEvalResult:
    env = build_agent_policy_eval_env(
        task,
        camera_pos=tuple(args.camera_pos),
        camera_lookat=tuple(args.camera_lookat),
        camera_fov=args.camera_fov,
        camera_res=tuple(args.camera_res),
        replay_hz=args.replay_hz,
        show_viewer=args.vis,
        libero_y_flip=args.libero_y_flip,
        add_floor=args.add_floor,
        seed=args.seed,
    )
    preview = CameraPreview(build_preview_config(args))
    action_debug = ActionDebugConfig(
        enabled=args.debug_actions,
        interval=args.debug_actions_interval,
        limit=args.debug_actions_limit,
    )
    result = AgentTaskEvalResult(task=task)
    try:
        for episode_index in range(args.eval_n_episodes):
            preview.start_episode(
                suite="agent",
                task_name=task.task_script.stem,
                episode_index=episode_index,
            )
            try:
                episode = run_episode(
                    env,
                    policy_bundle,
                    task,
                    episode_index=episode_index,
                    max_steps=args.max_steps,
                    num_steps_wait=args.num_steps_wait,
                    check_agent=args.check_agent,
                    agent_check_settle_steps=args.agent_check_settle_steps,
                    early_stop_check_interval=args.early_stop_check_interval,
                    action_debug=action_debug,
                    preview=preview,
                    progress_log_interval=args.progress_log_interval,
                )
            finally:
                video_path = preview.finish_episode()
            episode.video_path = video_path
            result.episodes.append(episode)
            print(
                f"[eval] episode={episode_index} steps={episode.steps} "
                f"success={episode.success} error={episode.error}",
                flush=True,
            )
    finally:
        preview.close()
        env.close()
    return result


def build_output_payload(
    result: AgentTaskEvalResult,
    args: argparse.Namespace,
    *,
    rename_map: dict[str, str],
) -> dict[str, Any]:
    checked = [episode for episode in result.episodes if episode.success is not None]
    successes = sum(bool(episode.success) for episode in checked)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "policy_path": str(
                resolve_repo_path(args.policy_path, repo_root=REPO_ROOT)
            ),
            "policy_device": args.policy_device,
            "policy_empty_cameras": args.policy_empty_cameras,
            "policy_chunk_size": args.policy_chunk_size,
            "policy_n_action_steps": args.policy_n_action_steps,
            "task_script": str(result.task.task_script),
            "scene_yaml": str(result.task.scene_yaml),
            "task_text": result.task.task_text,
            "eval_n_episodes": args.eval_n_episodes,
            "max_steps": args.max_steps,
            "num_steps_wait": args.num_steps_wait,
            "replay_hz": args.replay_hz,
            "camera_pos": list(args.camera_pos),
            "camera_lookat": list(args.camera_lookat),
            "camera_fov": args.camera_fov,
            "camera_res": list(args.camera_res),
            "rename_map": rename_map,
            "check_agent": args.check_agent,
            "agent_check_settle_steps": args.agent_check_settle_steps,
            "early_stop_check_interval": args.early_stop_check_interval,
            "libero_y_flip": args.libero_y_flip,
            "add_floor": args.add_floor,
            "seed": args.seed,
            "record_cameras": args.record_cameras,
        },
        "overall": {
            "pc_success": result.pc_success,
            "successes": successes if checked else None,
            "checked_episodes": len(checked),
            "episodes": len(result.episodes),
        },
        "episodes": [
            {
                "episode_index": episode.episode_index,
                "success": episode.success,
                "steps": episode.steps,
                "error": episode.error,
                "video_path": episode.video_path,
                "final_evaluation": episode.final_evaluation,
            }
            for episode in result.episodes
        ],
    }


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)
    if args.seed is not None:
        from lerobot.utils.random_utils import set_seed

        set_seed(args.seed)
        print(f"[eval] random seed={args.seed} (Genesis and policy/model)")
    script_path = resolve_repo_path(args.task_script, repo_root=REPO_ROOT)
    if not script_path.is_file():
        raise FileNotFoundError(f"Agent task script not found: {script_path}")
    task = load_agent_task(
        script_path,
        task_text_override=args.task_text,
        require_subtasks=args.check_agent,
    )
    rename_map = (
        parse_rename_map(args.rename_map)
        if args.rename_map is not None
        else dict(DEFAULT_RENAME_MAP)
    )
    policy_path = resolve_policy_path(args.policy_path)
    args.policy_path = str(policy_path)
    policy_bundle = PolicyBundle.load(
        policy_path=policy_path,
        device=args.policy_device,
        rename_map=rename_map,
        empty_cameras=args.policy_empty_cameras,
        chunk_size=args.policy_chunk_size,
        n_action_steps=args.policy_n_action_steps,
        local_files_only=args.local_files_only,
    )

    print(f"[eval] script={task.task_script}")
    print(f"[eval] scene={task.scene_yaml}")
    print(f"[eval] task={task.task_text}")
    print(f"[eval] check_agent={args.check_agent}")
    result = evaluate_task(task, policy_bundle, args)
    payload = build_output_payload(result, args, rename_map=rename_map)
    output_path = write_eval_info(
        resolve_repo_path(args.output_dir, repo_root=REPO_ROOT),
        payload,
    )
    if result.pc_success is None:
        print("[eval] pc_success=unavailable (Agent check disabled)")
    else:
        print(
            f"[eval] pc_success={result.pc_success:.3f} "
            f"({payload['overall']['successes']}/"
            f"{payload['overall']['checked_episodes']})"
        )
    print(f"[eval] wrote {output_path}")


if __name__ == "__main__":
    main()
