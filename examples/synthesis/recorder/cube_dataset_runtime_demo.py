from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from unisis.synthesis.utils import close_gripper, grasp_object, move_to_pose

try:
    from examples.synthesis.recorder.dataset_runtime_manager import (
        DatasetRuntimeManager,
    )
except ImportError:
    from dataset_runtime_manager import DatasetRuntimeManager


def _project_root() -> Path:
    return _PROJECT_ROOT


def run_cube_grasp_episode(
    env,
    *,
    settle_steps: int = 500,
    post_grasp_steps: int = 500,
) -> None:
    env.step(settle_steps)
    grasp_object(env, "cube")
    close_gripper(env)
    move_to_pose(env, position=(0.4, 0.2, 0.5), grasped_object_name="cube")
    move_to_pose(env, position=(0.2, -0.2, 0.4), grasped_object_name="cube")
    env.step(post_grasp_steps)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record or replay the cube dataset through DatasetRuntimeManager."
    )
    parser.add_argument(
        "--mode",
        choices=("record", "replay"),
        default="record",
        help="Run a recording or replay demo.",
    )
    parser.add_argument(
        "--scene-id",
        type=str,
        default="cube_recording",
        help="Scene id used for yaml lookup and dataset path construction.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(_project_root() / "output"),
        help="Root directory for recorded datasets.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes to record.",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=0,
        help="Episode index to replay.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable the simulator viewer.",
    )
    args = parser.parse_args()

    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1.")
    if args.episode_index < 0:
        raise ValueError("--episode-index must be non-negative.")

    manager = DatasetRuntimeManager(
        output_dir=args.output_dir,
        repo_namespace="record_data",
        scene_yaml_dirs=[
            _project_root() / "examples" / "synthesis" / "scene_yaml",
            _project_root() / "output" / "lab",
        ],
        show_viewer=not args.headless,
    )
    print(manager.list_dataset())
    print(manager.list_episode(args.scene_id))

    try:
        if args.mode == "record":
            manager.start_recording(args.scene_id)
            for episode_idx in range(args.episodes):
                if episode_idx > 0:
                    num_frames = manager.next_episode(
                        args.scene_id,
                        episode=episode_idx,
                    )
                    print(
                        "[cube_dataset_runtime_demo] "
                        f"Episode {episode_idx - 1} recorded {num_frames} frames"
                    )
                run_cube_grasp_episode(manager.env)

            dataset_path = manager.stop_recording(args.scene_id)
            print(f"[cube_dataset_runtime_demo] Dataset saved to: {dataset_path}")
            return
        else:
            num_actions = manager.replay(args.scene_id, args.episode_index)
            print(
                "[cube_dataset_runtime_demo] "
                f"Replayed episode {args.episode_index} with {num_actions} actions"
            )
    finally:
        manager.close()


if __name__ == "__main__":
    main()
