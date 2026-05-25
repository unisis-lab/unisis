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
        show_viewer: bool = False,
    ) -> None:
        project_root = _project_root()
        super().__init__(
            BaseEnvConfig(
                backend=backend,
                show_viewer=show_viewer,
                auto_add_ground=True,
                recording_camera_res=(320, 240),
                dataset_output_dir=str(output_dir or project_root / "output"),
                dataset_repo_id=repo_id,
                dataset_task=task,
                dataset_fps=30,
                dataset_camera_configs=_dataset_camera_configs(show_viewer),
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


def _dataset_camera_configs(show_viewer: bool) -> list[dict]:
    # Wrist camera coordinates are in the Franka hand-link local frame:
    # - pos/lookat come from the BaseEnv wrist defaults and set the optical axis.
    #   Franka's grasp direction is local +Z, so the camera looks from z=0.05
    #   toward z=0.2.
    # - up sets which local direction appears at the top of the image. With a
    #   +Z optical axis, valid roll directions live in the local XY plane.
    #   From up=(0,-1,0), up=(0,1,0) is a 180-degree roll, while up=(±1,0,0)
    #   is a 90-degree roll. This demo currently uses up=(1,0,0).
    wrist_camera = {
        "key": "wrist",
        "kind": "entity",
        "link": "auto",
        "up": (1.0, 0.0, 0.0),
    }
    if show_viewer:
        # Temporary workaround for Genesis attached camera sensors with viewer mode:
        # when the Genesis viewer is active, link-attached RasterizerCamera sensors
        # reuse the viewer rasterizer and can render at the viewer size (720x540)
        # even if the sensor was configured as 320x240. Genesis allocates the
        # sensor cache from config["res"], then tries to write the viewer-sized
        # frame into it, causing a tensor shape mismatch. Keep this example usable
        # by aligning the wrist-camera cache with the viewer render size.
        #
        # TODO: Fix this in unisis/engine/genesis_engine.py by making attached
        # camera sensors robust to viewer-rasterizer output size, or by forcing
        # attached recorder cameras to use an independent offscreen renderer.
        wrist_camera["res"] = (720, 540)
    return [
        {"key": "front", "kind": "scene"},
        wrist_camera,
        # Top camera looks down world -Z. Setting up=+X rotates the top-down
        # image 90 degrees relative to Genesis' default world-up orientation.
        {"key": "top", "kind": "scene", "up": (1.0, 0.0, 0.0)},
    ]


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
        default=1,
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
    parser.add_argument(
        "--show-viewer",
        action="store_true",
        help="Show the Genesis viewer while recording.",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1.")

    env = CubeRecordingEnv(
        scene_yaml_path=args.scene_yaml,
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        show_viewer=args.show_viewer,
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
