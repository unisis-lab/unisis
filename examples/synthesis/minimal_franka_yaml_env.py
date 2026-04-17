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


class MinimalFrankaYamlEnv(UnisisBaseEnv):
    """Minimal synthesis env that loads its scene from YAML."""

    def __init__(
        self,
        *,
        scene_yaml_path: str | Path | None = None,
        show_viewer: bool = True,
        genesis_logging_level: str | None = "info",
    ) -> None:
        super().__init__(
            BaseEnvConfig(
                show_viewer=show_viewer,
                auto_add_ground=True,
            )
        )
        self.scene_yaml_path = Path(scene_yaml_path or _default_scene_yaml()).resolve()
        self.genesis_logging_level = genesis_logging_level

    def initialize(self) -> None:
        if self._initialized:
            return
        self.sim.initialize(logging_level=self.genesis_logging_level)
        self._initialized = True


def _default_scene_yaml() -> Path:
    return Path(__file__).resolve().with_name("minimal_franka_scene.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimal Franka synthesis env loaded from a scene YAML."
    )
    parser.add_argument(
        "--scene-yaml",
        type=str,
        default=str(_default_scene_yaml()),
        help="Path to the scene YAML file.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Genesis viewer.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Number of simulation steps to run after reset.",
    )
    parser.add_argument(
        "--genesis-log-level",
        default="warning",
        choices=["debug", "info", "warning", "error", "critical", "none"],
        help="Genesis logging level. Use 'none' to disable Genesis logs.",
    )
    args = parser.parse_args()

    genesis_logging_level = (
        None if args.genesis_log_level == "none" else args.genesis_log_level
    )

    env = MinimalFrankaYamlEnv(
        scene_yaml_path=args.scene_yaml,
        show_viewer=True,
        genesis_logging_level=genesis_logging_level,
    )
    try:
        env.load_scene_from_yaml(
            env.scene_yaml_path,
            project_root=str(env.scene_yaml_path.parents[2]),
            auto_build=True,
        )
        env.step(500)
        grasp_object(env, "tube")
        close_gripper(env)
        move_to_pose(env, position=(0.4, 0.2, 0.5), grasped_object_name="tube")
        move_to_pose(env, position=(0.2, -0.2, 0.4), grasped_object_name="tube")
        env.step(args.steps)
    finally:
        env.close()


if __name__ == "__main__":
    main()
