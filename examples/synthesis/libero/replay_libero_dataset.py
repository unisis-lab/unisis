"""
Replay a LIBERO LeRobot dataset recorded by record_libero_dataset.py.

Usage:
    uv run python examples/synthesis/libero/replay_libero_dataset.py \
        examples/synthesis/libero/libero_object/pick_up_the_ketchup_and_place_it_in_the_basket.yaml.py \
        --output-dir output/libero_datasets \
        --episode-index 0

Replay one recorded episode and only check action playback:
    uv run python examples/synthesis/libero/replay_libero_dataset.py <task_yaml.py> \
        --output-dir <dataset_root> \
        --episode-index <episode_index>

Replay the first matching episode for one task inside a shared LIBERO dataset:
    uv run python examples/synthesis/libero/replay_libero_dataset.py <task_yaml.py> \
        --output-dir <dataset_root> \
        --repo-id record_data/libero \
        --task-episode-index 0

Replay one recorded episode and fail if the LIBERO goal checker fails:
    uv run python examples/synthesis/libero/replay_libero_dataset.py <task_yaml.py> \
        --output-dir <dataset_root> \
        --episode-index <episode_index> \
        --check-goal

Preview one recorded episode with the official LeRobot viewer:
    .venv/bin/lerobot-dataset-viz \
        --repo-id record_data/libero \
        --root <dataset_root>/record_data/libero \
        --mode local \
        --episode-index <episode_index> \
        --num-workers 0

Example:
    .venv/bin/lerobot-dataset-viz \
        --repo-id record_data/libero_object_pick_up_the_ketchup_and_place_it_in_the_basket \
        --root output/libero_datasets/record_data/libero_object_pick_up_the_ketchup_and_place_it_in_the_basket \
        --mode local \
        --episode-index 0 \
        --num-workers 0
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.synthesis.libero.libero_common import load_libero_scene_spec
from examples.synthesis.libero.record_libero_dataset import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_REPO_NAMESPACE,
    default_repo_id,
    resolve_repo_path,
)
from examples.synthesis.recorder.replay_cube_dataset import (
    DEFAULT_REPLAY_HZ,
    CubeReplayEnv,
    _episode_bounds,
    _load_lerobot_dataset,
)
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv
from unisis.synthesis.utils.libero_goal_checker import check_libero_success

BACKEND = "genesis"


class LiberoReplayEnv(CubeReplayEnv):
    """CubeReplayEnv action semantics with LIBERO-friendly environment config."""

    def __init__(
        self,
        *,
        scene_yaml_path: str | Path,
        show_viewer: bool = False,
        action_substeps: int | None = None,
        libero_y_flip: bool = False,
        gripper_force_threshold: float = 0.012,
        hold_grasp_force: bool = True,
    ) -> None:
        UnisisBaseEnv.__init__(
            self,
            BaseEnvConfig(
                backend=BACKEND,
                show_viewer=show_viewer,
                enable_unity_sync=False,
                auto_add_ground=False,
                recording_camera_res=(320, 240),
            ),
        )
        if action_substeps is not None and action_substeps < 1:
            raise ValueError("action_substeps must be at least 1.")

        self.scene_yaml_path = Path(scene_yaml_path).resolve()
        self.action_substeps = (
            int(action_substeps) if action_substeps is not None else 1
        )
        self.libero_y_flip = bool(libero_y_flip)
        if gripper_force_threshold < 0.0:
            raise ValueError("gripper_force_threshold must be non-negative.")
        self.gripper_force_threshold = float(gripper_force_threshold)
        self.hold_grasp_force = bool(hold_grasp_force)
        self._action_reference_ee_pos: np.ndarray | None = None
        self._action_reference_ee_quat: np.ndarray | None = None
        self._action_reference_gripper_opening: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay a recorded LIBERO LeRobot dataset in Unisis."
    )
    parser.add_argument(
        "task_script",
        nargs="?",
        type=Path,
        help="Path to the LIBERO task script used for recording.",
    )
    parser.add_argument(
        "--scene-yaml",
        type=Path,
        default=None,
        help="Scene YAML to replay. Required when task_script is omitted.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="LeRobot dataset repo id. Defaults to the task-derived repo id.",
    )
    parser.add_argument(
        "--repo-namespace",
        type=str,
        default=DEFAULT_REPO_NAMESPACE,
        help="Namespace used when deriving --repo-id from task_script.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Local LeRobot dataset root. Defaults to <output-dir>/<repo-id>.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Dataset output root used when --root is omitted.",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=0,
        help="Global episode index to replay.",
    )
    parser.add_argument(
        "--task-episode-index",
        type=int,
        default=None,
        help=(
            "Replay the Nth episode whose task text matches task_script. "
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
        "--action-substeps",
        type=int,
        default=None,
        help="Simulation steps after each recorded action. Defaults from replay Hz.",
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
    parser.add_argument(
        "--load-yaml-sensors",
        action="store_true",
        help="Also load sensors declared by the LIBERO scene YAML.",
    )
    return parser.parse_args()


def load_task_module(task_script: Path) -> ModuleType:
    module_name = f"_libero_dataset_replay_{abs(hash(task_script))}_{task_script.stem.replace('.', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, task_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load task script: {task_script}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "SCENE_YAML"):
        raise AttributeError(f"{task_script} does not define SCENE_YAML.")
    return module


def resolve_inputs(args: argparse.Namespace) -> tuple[Path, str, Path, str | None]:
    task_script = resolve_repo_path(args.task_script) if args.task_script else None
    if task_script is None and args.scene_yaml is None:
        raise ValueError("Provide task_script or --scene-yaml.")

    task_text = None
    if task_script is not None:
        task_module = load_task_module(task_script)
        scene_yaml = resolve_repo_path(getattr(task_module, "SCENE_YAML"))
        scene_spec = load_libero_scene_spec(scene_yaml)
        task_text = scene_spec.language or str(getattr(task_module, "TASK", ""))
        repo_id = args.repo_id or default_repo_id(task_script, args.repo_namespace)
    else:
        scene_yaml = resolve_repo_path(args.scene_yaml)
        if args.repo_id is None:
            raise ValueError("--repo-id is required when task_script is omitted.")
        repo_id = args.repo_id

    dataset_root = (
        resolve_repo_path(args.root)
        if args.root is not None
        else resolve_repo_path(args.output_dir) / repo_id
    )
    return scene_yaml, repo_id, dataset_root, task_text


def validate_args(args: argparse.Namespace) -> None:
    if args.episode_index < 0:
        raise ValueError("--episode-index must be non-negative.")
    if args.task_episode_index is not None and args.task_episode_index < 0:
        raise ValueError("--task-episode-index must be non-negative.")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be at least 1 when provided.")
    if args.action_substeps is not None and args.action_substeps < 1:
        raise ValueError("--action-substeps must be at least 1 when provided.")
    if args.replay_hz <= 0.0:
        raise ValueError("--replay-hz must be positive.")
    if args.gripper_force_threshold < 0.0:
        raise ValueError("--gripper-force-threshold must be non-negative.")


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
            "Dataset episode metadata does not contain a 'tasks' column."
        )

    task_rows = episodes["tasks"]
    if "episode_index" in column_names:
        episode_indices = episodes["episode_index"]
    else:
        episode_indices = range(len(task_rows))

    matches: list[int] = []
    for episode_index, episode_tasks in zip(episode_indices, task_rows, strict=False):
        if task_text in _normalize_episode_tasks(episode_tasks):
            matches.append(int(episode_index))

    if task_episode_index >= len(matches):
        raise RuntimeError(
            "Could not find matching task episode. "
            f"task={task_text!r} requested_task_episode_index={task_episode_index} "
            f"matches={matches}"
        )
    return matches[task_episode_index]


def main() -> None:
    args = parse_args()
    validate_args(args)
    scene_yaml, repo_id, dataset_root, task_text = resolve_inputs(args)

    dataset = _load_lerobot_dataset(repo_id, dataset_root)
    episode_index = args.episode_index
    if args.task_episode_index is not None:
        if task_text is None:
            raise ValueError("--task-episode-index requires task_script.")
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

    env = LiberoReplayEnv(
        scene_yaml_path=scene_yaml,
        show_viewer=args.vis,
        action_substeps=args.action_substeps,
        libero_y_flip=args.libero_y_flip,
        gripper_force_threshold=args.gripper_force_threshold,
        hold_grasp_force=not args.disable_grasp_force,
    )
    try:
        env.load_scene_from_yaml(
            scene_yaml,
            auto_build=True,
            load_sensors=args.load_yaml_sensors,
            create_recording_camera=False,
        )
        env.sync_action_state()
        env.configure_action_frequency(
            replay_hz=args.replay_hz,
            action_substeps=args.action_substeps,
        )
        if not args.include_initial_action:
            env.align_to_first_recorded_frame()

        total_actions = end_index - action_start_index
        print(
            "[replay_libero_dataset] "
            f"repo_id={repo_id} episode={episode_index} actions={total_actions}"
        )
        for local_index, frame_index in enumerate(range(action_start_index, end_index)):
            frame = dict(dataset[frame_index])
            if "action" not in frame:
                raise KeyError("Dataset frame does not contain an 'action' field.")
            env.step_action(frame["action"])
            if local_index == 0 or (local_index + 1) % 25 == 0:
                print(
                    "[replay_libero_dataset] "
                    f"Executed {local_index + 1}/{total_actions} actions"
                )

        if args.check_goal:
            success = check_libero_success(env, scene_yaml=scene_yaml)
            print(f"[replay_libero_dataset] goal_success={success}")
            if not success:
                raise RuntimeError("LIBERO goal check failed after replay.")

        print("[replay_libero_dataset] Replay complete")
    finally:
        env.close()


if __name__ == "__main__":
    main()
