from __future__ import annotations

import argparse

from unisis.synthesis.utils import (
    BaseEnvConfig,
    FrankaAdapter,
    UnisisBaseEnv,
    grasp_object,
)


class MinimalFrankaEnv(UnisisBaseEnv):
    """Minimal synthesis env with only a Franka robot for debugging."""

    def __init__(self, *, show_viewer: bool = True) -> None:
        super().__init__(
            BaseEnvConfig(
                show_viewer=show_viewer,
                auto_add_ground=True,
            )
        )
        self.robot = None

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
        table = self.add_entity(
            {
                "type": "box",
                "name": "cube",
                "size": [0.5, 0.8, 0.2],
                "position": [0.5, 0.0, 0.11],
            }
        )
        self.cube = self.add_entity(
            {
                "type": "box",
                "name": "cube",
                "size": [0.05, 0.05, 0.05],
                "position": [0.3, 0.1, 0.35],
            }
        )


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
        help="Number of simulation steps to run after reset.",
    )
    args = parser.parse_args()

    with MinimalFrankaEnv(show_viewer=not args.headless) as env:
        env.step(100)
        grasp_object(env, "cube")
        env.step(args.steps)


if __name__ == "__main__":
    main()
