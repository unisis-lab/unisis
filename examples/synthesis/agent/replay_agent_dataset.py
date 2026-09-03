"""Replay an Agent LeRobot dataset in the Agent task's original scene.

Basic replay (the first recorded episode):

    uv run python examples/synthesis/agent/replay_agent_dataset.py \
        path/to/latest_repaired.py \
        --root output/agent_datasets/record_data/002_living_room \
        --episode-index 0 \
        --vis

Replay the Nth episode whose dataset task matches the Agent script's
``TASK_TEXT`` (useful when one dataset contains multiple tasks):

    uv run python examples/synthesis/agent/replay_agent_dataset.py \
        path/to/latest_repaired.py \
        --root output/agent_datasets/record_data/agent_tasks \
        --task-episode-index 0

Run the reusable Agent final-state subtask check after replay:

    uv run python examples/synthesis/agent/replay_agent_dataset.py \
        path/to/latest_repaired.py \
        --root output/agent_datasets/record_data/agent_tasks \
        --episode-index 0 \
        --check-agent \
        --agent-check-settle-steps 10

Behavior:

- Reads ``SCENE_YAML``, ``TASK_TEXT`` and optional ``SUBTASKS_JSON`` from the
  generated Agent script without executing that script.
- Rebuilds the referenced Genesis scene and replays the selected episode's 7D
  end-effector delta actions at ``--replay-hz`` (10 Hz by default, matching the
  Agent recorder default).
- Skips the episode's first historical action by default, matching the recorder
  and ``ReplayEnv`` alignment convention. Pass ``--include-initial-action`` to
  execute it explicitly.
- ``--check-agent`` checks only the final state of the saved Agent subtasks. It
  requires ``SUBTASKS_JSON``; legacy scripts can first be repaired with
  ``repair_agent_script_subtasks.py``.
- Camera images stored in the LeRobot dataset are not used for control replay.
  ``--vis`` enables the Genesis simulator viewer.

The standard Agent recorder stores ``--repo-id record_data/002_living_room``
under ``output/agent_datasets/record_data/002_living_room``. ``--repo-id`` is
normally inferred from the final two components of ``--root`` and only needs to
be supplied for a non-standard dataset directory layout.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from unisis.engine.config import Device
from unisis.synthesis.agent import evaluate_final_subtasks
from unisis.synthesis.utils import BaseEnvConfig, ReplayEnv

BACKEND = "genesis"
DEFAULT_REPLAY_HZ = 10.0
PROGRESS_INTERVAL = 25


@dataclass(frozen=True)
class AgentReplayInputs:
    task_script: Path
    scene_yaml: Path
    task_text: str
    subtasks: list[dict[str, Any]]
    repo_id: str
    dataset_root: Path


@dataclass(frozen=True)
class EpisodeRange:
    episode_index: int
    start_index: int
    end_index: int
    action_start_index: int

    @property
    def total_actions(self) -> int:
        return self.end_index - self.action_start_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay a recorded Agent LeRobot dataset in Unisis."
    )
    parser.add_argument(
        "script",
        type=Path,
        help="Agent-generated Python script that defines SCENE_YAML.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help=(
            "Local LeRobot dataset root, e.g. "
            "output/agent_datasets/record_data/002_living_room."
        ),
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help=(
            "LeRobot repo id. Defaults to <root-parent>/<root-name>, e.g. "
            "record_data/002_living_room."
        ),
    )

    episode_group = parser.add_mutually_exclusive_group(required=True)
    episode_group.add_argument(
        "--episode-index",
        type=int,
        help="Global episode index to replay.",
    )
    episode_group.add_argument(
        "--task-episode-index",
        type=int,
        help=(
            "Replay the Nth episode whose task metadata matches the Agent "
            "script's TASK_TEXT."
        ),
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of episode frames to consider.",
    )
    parser.add_argument(
        "--replay-hz",
        type=float,
        default=DEFAULT_REPLAY_HZ,
        help="Action replay frequency. Defaults to the Agent recorder's 10 Hz.",
    )
    parser.add_argument(
        "--vis",
        action="store_true",
        help="Enable the Genesis simulator viewer.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional Genesis random seed.",
    )
    parser.add_argument(
        "--add-floor",
        action="store_true",
        help="Add the BaseEnv fallback ground in addition to the scene YAML.",
    )
    parser.add_argument(
        "--load-yaml-sensors",
        action="store_true",
        help="Load sensors declared by the scene YAML.",
    )
    parser.add_argument(
        "--include-initial-action",
        action="store_true",
        help="Execute frame 0 action instead of treating it as historical.",
    )
    parser.add_argument(
        "--libero-y-flip",
        action="store_true",
        help="Apply the optional legacy LIBERO Y-axis action flip.",
    )
    parser.add_argument(
        "--gripper-force-threshold",
        type=float,
        default=0.012,
        help=(
            "Close and apply grasp force when the replayed gripper action is "
            "at or below this threshold."
        ),
    )
    parser.add_argument(
        "--disable-grasp-force",
        action="store_true",
        help="Disable continuous grasp force for replayed close actions.",
    )
    parser.add_argument(
        "--check-agent",
        action="store_true",
        help="Run final-state Agent subtask checks after replay.",
    )
    parser.add_argument(
        "--agent-check-settle-steps",
        type=int,
        default=10,
        help="Simulation settle steps before final-state Agent checks.",
    )
    return parser.parse_args()


def resolve_repo_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    return resolved.resolve()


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


def parse_subtasks(raw_subtasks: Any, *, script_path: Path) -> list[dict[str, Any]]:
    if raw_subtasks is None:
        return []
    parsed = json.loads(raw_subtasks) if isinstance(raw_subtasks, str) else raw_subtasks
    if not isinstance(parsed, list) or not all(
        isinstance(subtask, dict) for subtask in parsed
    ):
        raise ValueError(
            f"{script_path}: SUBTASKS_JSON must be a JSON list of objects."
        )
    return parsed


def infer_repo_id_from_root(dataset_root: Path) -> str:
    if not dataset_root.name or dataset_root.parent == dataset_root:
        raise ValueError(f"Cannot infer repo id from dataset root: {dataset_root}")
    return f"{dataset_root.parent.name}/{dataset_root.name}"


def resolve_inputs(args: argparse.Namespace) -> AgentReplayInputs:
    task_script = resolve_repo_path(args.script)
    if not task_script.is_file():
        raise FileNotFoundError(f"Agent script not found: {task_script}")

    constants = read_literal_constants(task_script)
    scene_yaml = resolve_agent_scene_path(constants["SCENE_YAML"], task_script)
    task_text = str(constants.get("TASK_TEXT") or task_script.stem)
    subtasks = parse_subtasks(constants.get("SUBTASKS_JSON"), script_path=task_script)
    if args.check_agent and not subtasks:
        raise ValueError(
            f"{task_script} does not contain usable SUBTASKS_JSON. Repair it with: "
            "uv run python examples/synthesis/agent/"
            f"repair_agent_script_subtasks.py {task_script}"
        )

    dataset_root = resolve_repo_path(args.root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    repo_id = args.repo_id or infer_repo_id_from_root(dataset_root)
    return AgentReplayInputs(
        task_script=task_script,
        scene_yaml=scene_yaml,
        task_text=task_text,
        subtasks=subtasks,
        repo_id=repo_id,
        dataset_root=dataset_root,
    )


def validate_args(args: argparse.Namespace) -> None:
    if args.episode_index is not None and args.episode_index < 0:
        raise ValueError("--episode-index must be non-negative.")
    if args.task_episode_index is not None and args.task_episode_index < 0:
        raise ValueError("--task-episode-index must be non-negative.")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be at least 1 when provided.")
    if args.replay_hz <= 0.0:
        raise ValueError("--replay-hz must be positive.")
    if args.gripper_force_threshold < 0.0:
        raise ValueError("--gripper-force-threshold must be non-negative.")
    if args.agent_check_settle_steps < 0:
        raise ValueError("--agent-check-settle-steps must be non-negative.")


def _load_lerobot_dataset(repo_id: str, root: Path) -> Any:
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError(
            "LeRobot is required to replay this dataset. Install the project "
            "dependencies that provide lerobot, then rerun this script."
        ) from exc
    return LeRobotDataset(repo_id, root=root)


def _episode_bounds(dataset: Any, episode_index: int) -> tuple[int, int]:
    episodes = dataset.meta.episodes
    try:
        start = int(episodes["dataset_from_index"][episode_index])
        end = int(episodes["dataset_to_index"][episode_index])
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(
            "Could not resolve episode bounds from dataset.meta.episodes. "
            "Expected 'dataset_from_index' and 'dataset_to_index' entries."
        ) from exc
    if end <= start:
        raise RuntimeError(
            f"Episode {episode_index} has an empty frame range: {start}..{end}."
        )
    return start, end


def _normalize_episode_tasks(value: object) -> list[str]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return [str(value)]


def _dataset_column_names(episodes: object) -> set[str]:
    names = getattr(episodes, "column_names", None)
    if names is not None:
        return set(names)
    if hasattr(episodes, "features"):
        return set(getattr(episodes, "features"))
    return set()


def _resolve_matching_task_episode(
    dataset: object,
    *,
    task_text: str,
    task_episode_index: int,
) -> int:
    episodes = getattr(getattr(dataset, "meta", None), "episodes", None)
    if episodes is None:
        raise RuntimeError("Dataset metadata does not contain episodes.")

    column_names = _dataset_column_names(episodes)
    if "tasks" not in column_names:
        raise RuntimeError(
            "Dataset episode metadata does not contain a 'tasks' column. "
            "Use --episode-index instead."
        )

    task_rows = episodes["tasks"]
    episode_indices = (
        episodes["episode_index"]
        if "episode_index" in column_names
        else range(len(task_rows))
    )
    matches: list[int] = []
    for episode_index, episode_tasks in zip(episode_indices, task_rows, strict=False):
        if task_text in _normalize_episode_tasks(episode_tasks):
            matches.append(int(episode_index))

    if task_episode_index >= len(matches):
        raise RuntimeError(
            "Could not find matching Agent task episode. "
            f"task={task_text!r} requested_task_episode_index={task_episode_index} "
            f"matches={matches}"
        )
    return matches[task_episode_index]


def resolve_episode_range(
    dataset: object,
    args: argparse.Namespace,
    task_text: str,
) -> EpisodeRange:
    episode_index = int(args.episode_index) if args.episode_index is not None else 0
    if args.task_episode_index is not None:
        episode_index = _resolve_matching_task_episode(
            dataset,
            task_text=task_text,
            task_episode_index=args.task_episode_index,
        )

    start_index, end_index = _episode_bounds(dataset, episode_index)
    if args.max_frames is not None:
        end_index = min(end_index, start_index + args.max_frames)

    action_start_index = start_index if args.include_initial_action else start_index + 1
    if action_start_index >= end_index:
        raise RuntimeError(
            "No replayable actions remain after skipping the initial historical action."
        )
    return EpisodeRange(
        episode_index=episode_index,
        start_index=start_index,
        end_index=end_index,
        action_start_index=action_start_index,
    )


def create_replay_env(args: argparse.Namespace, scene_yaml: Path) -> ReplayEnv:
    return ReplayEnv(
        config=BaseEnvConfig(
            backend=BACKEND,
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": args.seed} if args.seed is not None else {},
            genesis_vis_options_kwargs={"shadow": False},
            show_viewer=args.vis,
            enable_unity_sync=False,
            auto_add_ground=args.add_floor,
        ),
        scene_yaml_path=scene_yaml,
        libero_y_flip=args.libero_y_flip,
        gripper_force_threshold=args.gripper_force_threshold,
        hold_grasp_force=not args.disable_grasp_force,
    )


def prepare_env(
    env: ReplayEnv,
    args: argparse.Namespace,
    scene_yaml: Path,
) -> None:
    env.load_scene_from_yaml(
        scene_yaml,
        auto_build=True,
        load_sensors=args.load_yaml_sensors,
        create_recording_camera=False,
    )
    env.sync_action_state()
    env.configure_action_frequency(replay_hz=args.replay_hz)
    if not args.include_initial_action:
        env.align_to_first_recorded_frame()


def replay_actions(
    dataset: object,
    env: ReplayEnv,
    episode_range: EpisodeRange,
) -> None:
    for local_index, frame_index in enumerate(
        range(episode_range.action_start_index, episode_range.end_index)
    ):
        frame = dict(dataset[frame_index])
        if "action" not in frame:
            raise KeyError("Dataset frame does not contain an 'action' field.")
        env.step_action(frame["action"])
        if local_index == 0 or (local_index + 1) % PROGRESS_INTERVAL == 0:
            print(
                "[replay_agent_dataset] "
                f"executed={local_index + 1}/{episode_range.total_actions}",
                flush=True,
            )


def print_agent_check(result: dict[str, Any]) -> None:
    print(
        "[replay_agent_dataset] "
        f"agent_success={result['success']} "
        f"passed={result['passed']}/{result['total']}",
        flush=True,
    )
    for subtask in result["subtasks"]:
        print(
            "[replay_agent_dataset] "
            f"subtask={subtask['index']} "
            f"id={subtask['id']} "
            f"success={subtask['success']} "
            f"instruction={subtask['instruction']!r}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    validate_args(args)
    inputs = resolve_inputs(args)

    dataset = _load_lerobot_dataset(inputs.repo_id, inputs.dataset_root)
    episode_range = resolve_episode_range(dataset, args, inputs.task_text)

    print(f"[replay_agent_dataset] script={inputs.task_script}", flush=True)
    print(f"[replay_agent_dataset] scene={inputs.scene_yaml}", flush=True)
    print(
        "[replay_agent_dataset] "
        f"repo_id={inputs.repo_id} "
        f"episode={episode_range.episode_index} "
        f"actions={episode_range.total_actions}",
        flush=True,
    )

    env = create_replay_env(args, inputs.scene_yaml)
    try:
        prepare_env(env, args, inputs.scene_yaml)
        replay_actions(dataset, env, episode_range)

        if args.check_agent:
            result = evaluate_final_subtasks(
                env,
                subtasks=inputs.subtasks,
                settle_steps=args.agent_check_settle_steps,
            )
            print_agent_check(result)
            if not result["success"]:
                raise RuntimeError(
                    "Agent final-state subtask check failed after replay."
                )

        print("[replay_agent_dataset] Replay complete", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
