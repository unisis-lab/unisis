from __future__ import annotations

import argparse

from unisis.synthesis.utils import (
    BaseEnvConfig,
    GenesisFrankaAdapter,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_to_pose,
)


class MinimalFrankaEnv(UnisisBaseEnv):
    """Minimal synthesis env with only a Franka robot for debugging."""

    def __init__(
        self,
        *,
        show_viewer: bool = True,
        genesis_logging_level: str | None = "info",
    ) -> None:
        super().__init__(
            BaseEnvConfig(
                show_viewer=show_viewer,
                auto_add_ground=True,
            )
        )
        self.robot = None
        self.genesis_logging_level = genesis_logging_level

    def initialize(self) -> None:
        """Initialize Genesis with visible logging for debugging."""
        if self._initialized:
            return
        self.sim.initialize(logging_level=self.genesis_logging_level)
        self._initialized = True

    def setup_robots(self) -> None:
        self.robot = self.add_robot(
            {
                "type": "mjcf",
                "name": "franka",
                "file": "xml/franka_emika_panda/panda.xml",
                "position": [0.0, 0.0, 0.0],
            },
            adapter_cls=GenesisFrankaAdapter,
        )

    def setup_entities(self) -> None:
        table = self.add_entity(
            {
                "type": "box",
                "name": "cube",
                "size": [0.5, 0.8, 0.2],
                "position": [0.5, 0.0, 0.11],
                "surface_color": [0.35, 0.55, 0.85],
            }
        )
        self.cube = self.add_entity(
            {
                "type": "box",
                "name": "cube",
                "size": [0.05, 0.05, 0.05],
                "position": [0.3, 0.1, 0.35],
                "surface_color": [0.95, 0.45, 0.15],
            }
        )
        # self.tube = self.add_entity(
        #     {
        #         "type": "mesh",
        #         "name": "tube",
        #         "file": "assets/mesh_resource/lab/test_tube.glb",
        #         "position": [0.3, 0.1, 0.35],
        #     }
        # )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimal Franka-only synthesis env for debugging."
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
        help="Simulation time in milliseconds to run after reset.",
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

    with MinimalFrankaEnv(
        show_viewer=not args.headless,
        genesis_logging_level=genesis_logging_level,
    ) as env:
        env.step(500)
        # move_to_pose(env, position=(0.5, 0.2, 0.5))
        grasp_object(env, "cube")
        close_gripper(env)
        # TODO: fix sudden jump in the first move_to_pose call, likely due to pathplan failure from the grasp pose
        move_to_pose(env, position=(0.4, 0.2, 0.5), grasped_object_name="cube")
        move_to_pose(env, position=(0.2, -0.2, 0.4), grasped_object_name="cube")
        env.step(args.steps)


if __name__ == "__main__":
    main()
