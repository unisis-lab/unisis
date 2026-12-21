"""
Replay a LIBERO LeRobot dataset recorded by record_libero_dataset.py.

Replay demo:
    uv run python examples/synthesis/libero/replay_libero_dataset.py \
        --scene-yaml examples/synthesis/scene_yaml/libero/libero_object/pick_up_the_ketchup_and_place_it_in_the_basket.yaml \
        --root outputs/libero_datasets/record_data/libero \
        --task-episode-index 0 \
        --check-goal

Arguments:
    --scene-yaml: LIBERO scene YAML used to rebuild the replay environment.
    --root: Local LeRobot dataset root, e.g. outputs/libero_datasets/record_data/libero.
    --episode-index: Replay a global episode index.
    --task-episode-index: Replay the Nth episode whose task matches --scene-yaml.
    --replay-hz: Action replay frequency.
    --check-goal: Run the LIBERO goal checker after replay.

Preview one recorded episode with the official LeRobot viewer:
    .venv/bin/lerobot-dataset-viz \
        --repo-id record_data/libero \
        --root outputs/libero_datasets/record_data/libero \
        --mode local \
        --episode-index 0 \
        --num-workers 0
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.synthesis.libero.libero_common import load_libero_scene_spec
from examples.synthesis.libero.record_libero_dataset import resolve_repo_path
from unisis.engine.data.recording.replay import (
    episode_bounds as _episode_bounds,
)
from unisis.engine.data.recording.replay import (
    load_dataset as _load_lerobot_dataset,
)
from unisis.engine.data.recording.replay import (
    matching_task_episode as _resolve_matching_task_episode,
)
from unisis.synthesis import BaseEnvConfig, ReplayEnv
from unisis.synthesis.libero_goal_checker import check_libero_success

BACKEND = "genesis"
DEFAULT_REPLAY_HZ = 50.0
PROGRESS_INTERVAL = 25


@dataclass(frozen=True)
class ReplayInputs:
    scene_yaml: Path
    repo_id: str
    dataset_root: Path
    task_text: str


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
        description="Replay a recorded LIBERO LeRobot dataset in Unisis."
    )
    parser.add_argument(
        "--scene-yaml",
        type=Path,
        required=True,
        help="Scene YAML to replay.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help=(
            "Local LeRobot dataset root, "
            "e.g. outputs/libero_datasets/record_data/libero."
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
        default=None,
        help=(
            "Replay the Nth episode whose task text matches --scene-yaml. "
            "Use this for shared multi-task LIBERO datasets."
        ),
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of dataset frames to replay.",
    )
    parser.add_argument(
        "--replay-hz",
        type=float,
        default=DEFAULT_REPLAY_HZ,
        help="Replay action frequency.",
    )
    parser.add_argument(
        "--vis",
        action="store_true",
        help="Enable the simulator viewer.",
    )
    parser.add_argument(
        "--include-initial-action",
        action="store_true",
        help="Also execute frame 0 action instead of treating it as historical.",
    )
    parser.add_argument(
        "--libero-y-flip",
        action="store_true",
        help="Apply the legacy LIBERO Y-axis action flip before replaying actions.",
    )
    parser.add_argument(
        "--gripper-force-threshold",
        type=float,
        default=0.012,
        help="Close and apply grasp force when replayed gripper opening is at or below this value.",
    )
    parser.add_argument(
        "--disable-grasp-force",
        action="store_true",
        help="Disable continuous grasp force when replayed gripper actions close.",
    )
    parser.add_argument(
        "--check-goal",
        action="store_true",
        help="Evaluate the LIBERO goal after replay and fail if it is not satisfied.",
    )
    return parser.parse_args()


def infer_repo_id_from_root(dataset_root: Path) -> str:
    if dataset_root.name == "" or dataset_root.parent == dataset_root:
        raise ValueError(f"Cannot infer repo id from dataset root: {dataset_root}")
    return f"{dataset_root.parent.name}/{dataset_root.name}"


def resolve_inputs(args: argparse.Namespace) -> ReplayInputs:
    scene_yaml = resolve_repo_path(args.scene_yaml)
    scene_spec = load_libero_scene_spec(scene_yaml)
    task_text = scene_spec.language
    if not task_text:
        raise ValueError(
            f"Scene YAML does not define a LIBERO language task: {scene_yaml}"
        )

    dataset_root = resolve_repo_path(args.root)
    repo_id = infer_repo_id_from_root(dataset_root)
    return ReplayInputs(
        scene_yaml=scene_yaml,
        repo_id=repo_id,
        dataset_root=dataset_root,
        task_text=task_text,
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
            show_viewer=args.vis,
            enable_unity_sync=False,
            auto_add_ground=False,
            recording_camera_res=(320, 240),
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
        load_sensors=False,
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
    actions = dataset.select_columns("action")
    for local_index, frame_index in enumerate(
        range(episode_range.action_start_index, episode_range.end_index)
    ):
        frame = dict(actions[frame_index])
        if "action" not in frame:
            raise KeyError("Dataset frame does not contain an 'action' field.")
        env.step_action(frame["action"])
        if local_index == 0 or (local_index + 1) % PROGRESS_INTERVAL == 0:
            print(
                "[replay_libero_dataset] "
                f"Executed {local_index + 1}/{episode_range.total_actions} actions"
            )


def main() -> None:
    args = parse_args()
    validate_args(args)
    inputs = resolve_inputs(args)

    dataset = _load_lerobot_dataset(inputs.repo_id, inputs.dataset_root)
    episode_range = resolve_episode_range(dataset, args, inputs.task_text)

    env = create_replay_env(args, inputs.scene_yaml)
    try:
        prepare_env(env, args, inputs.scene_yaml)
        print(
            "[replay_libero_dataset] "
            f"repo_id={inputs.repo_id} "
            f"episode={episode_range.episode_index} "
            f"actions={episode_range.total_actions}"
        )
        replay_actions(dataset, env, episode_range)

        if args.check_goal:
            success = check_libero_success(env, scene_yaml=inputs.scene_yaml)
            print(f"[replay_libero_dataset] goal_success={success}")
            if not success:
                raise RuntimeError("LIBERO goal check failed after replay.")

        print("[replay_libero_dataset] Replay complete")
    finally:
        env.close()


if __name__ == "__main__":
    main()
