from __future__ import annotations

import argparse

from unisis.synthesis.utils import BaseEnvConfig, FrankaAdapter, UnisisBaseEnv
from unisis.synthesis.utils.api import grasp_object


class GraspCubeEnv(UnisisBaseEnv):
    def __init__(self, *, show_viewer: bool = True) -> None:
        super().__init__(
            BaseEnvConfig(
                show_viewer=show_viewer,
                auto_add_ground=True,
            )
        )
        self.robot = None
        self.cube = None

    def setup_robots(self) -> None:
        self.robot = self.add_robot(
            {
                "type": "mjcf",
                "name": "franka",
                "file": "xml/franka_emika_panda/panda.xml",
                "position": [0.0, 0.0, 0.0],
            },
            adapter_cls=FrankaAdapter,
        )

    def setup_entities(self) -> None:
        self.cube = self.add_entity(
            {
                "type": "box",
                "name": "cube",
                "size": [0.05, 0.05, 0.05],
                "position": [0.5, 0.0, 0.025],
            }
        )


def run_subtask(env: UnisisBaseEnv) -> None:
    grasp_object(env, "cube")


def main() -> None:
    parser = argparse.ArgumentParser(description="Grasp-cube llm_sim example.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Genesis viewer.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=300,
        help="Number of simulation steps before and after grasping.",
    )
    args = parser.parse_args()

    print("Running grasp_cube_example with base env + synthesis APIs...")
    with GraspCubeEnv(show_viewer=not args.headless) as env:
        env.step(args.steps)
        run_subtask(env)
        env.step(args.steps)
    print("grasp_cube_example finished.")


if __name__ == "__main__":
    main()
