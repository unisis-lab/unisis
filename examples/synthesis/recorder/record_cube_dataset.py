from __future__ import annotations

import argparse
from pathlib import Path

from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_to_pose,
)


class CubeRecordingEnv(UnisisBaseEnv):
    """Minimal synthesis environment for dataset recording."""

    def __init__(
        self,
        *,
        scene_yaml_path: str | Path | None = None,
        output_dir: str | Path | None = None,
        repo_id: str = "unisis/cube_demo",
        task: str = "Use the Franka arm to grasp the cube",
        backend: str = "genesis",
    ) -> None:
        project_root = _project_root()
        super().__init__(
            BaseEnvConfig(
                backend=backend,
                show_viewer=True,
                auto_add_ground=True,
                recording_camera_res=(320, 240),
                dataset_output_dir=str(output_dir or project_root / "output"),
                dataset_repo_id=repo_id,
                dataset_task=task,
                dataset_fps=30,
            )
        )
        self.scene_yaml_path = Path(scene_yaml_path or _default_scene_yaml()).resolve()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_scene_yaml() -> Path:
    return (
        _project_root()
        / "examples"
        / "synthesis"
        / "scene_yaml"
        / "cube_recording.yaml"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record a Franka cube grasp as a LeRobot dataset through UnisisBaseEnv."
    )
    parser.add_argument(
        "--scene-yaml",
        type=str,
        default=str(_default_scene_yaml()),
        help="Path to the cube scene YAML file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(_project_root() / "output"),
        help="Root directory for the recorded dataset.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="record_data/cube_demo",
        help="Dataset repo id used by the LeRobot backend.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Number of grasp episodes to record into the same dataset.",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=500,
        help="Warmup simulation time in milliseconds before grasping.",
    )
    parser.add_argument(
        "--post-grasp-steps",
        type=int,
        default=500,
        help="Simulation time in milliseconds to record after the final move.",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1.")

    env = CubeRecordingEnv(
        scene_yaml_path=args.scene_yaml,
        output_dir=args.output_dir,
        repo_id=args.repo_id,
    )
    try:
        env.load_scene_from_yaml(env.scene_yaml_path, auto_build=False)

        episode_frame_counts: list[int] = []
        for episode_idx in range(args.episodes):
            if episode_idx == 0:
                env.start_dataset_recording(episode=episode_idx)
            else:
                env.sim.reset_scene()
                env.start_dataset_recording_episode(episode=episode_idx)

            env.step(args.settle_steps)

            grasp_object(env, "cube")

            close_gripper(env)

            move_to_pose(env, position=(0.4, 0.2, 0.5), grasped_object_name="cube")

            move_to_pose(env, position=(0.2, -0.2, 0.4), grasped_object_name="cube")
            env.step(args.post_grasp_steps)

            episode_frame_counts.append(env.stop_dataset_recording_episode())
            print(
                "[record_cube_dataset] "
                f"Episode {episode_idx} recorded {episode_frame_counts[-1]} frames"
            )

        dataset_path = env.finalize_dataset_recording()
        print(f"[record_cube_dataset] Recorded {sum(episode_frame_counts)} frames")
        print(f"[record_cube_dataset] Dataset saved to: {dataset_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()


"""
python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id record_data/cube_demo  \
  --root output/record_data/cube_demo \
  --episode-index 0 \
  --mode local \
  --num-workers 0 \
  --tolerance-s 10 \
  --display-compressed-images
"""
