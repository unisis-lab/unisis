from __future__ import annotations

import argparse

import numpy as np

from unisis.synthesis.utils import (
    BaseEnvConfig,
    GenesisFrankaAdapter,
    UnisisBaseEnv,
    move_joint_pose,
    move_joint_relative_pose,
)

FRANKA_DEFAULT_QPOS = [
    0.0,
    -0.161,
    0.0,
    -2.444,
    0.0,
    2.227,
    0.785,
    0.04,
    0.04,
]


class MinimalFrankaJointEnv(UnisisBaseEnv):
    """Minimal Franka-only env for joint-space primitive debugging."""

    def __init__(
        self,
        *,
        show_viewer: bool = True,
        genesis_logging_level: str | None = "warning",
    ) -> None:
        super().__init__(
            BaseEnvConfig(
                show_viewer=show_viewer,
                auto_add_ground=True,
            )
        )
        self.genesis_logging_level = genesis_logging_level

    def initialize(self) -> None:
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
            adapter_kwargs={"default_qpos": FRANKA_DEFAULT_QPOS},
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimal Franka demo for move_joint_pose primitives."
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--hold-ms", type=int, default=1000)
    parser.add_argument(
        "--genesis-log-level",
        default="warning",
        choices=["debug", "info", "warning", "error", "critical", "none"],
    )
    args = parser.parse_args()

    genesis_logging_level = (
        None if args.genesis_log_level == "none" else args.genesis_log_level
    )

    with MinimalFrankaJointEnv(
        show_viewer=not args.headless,
        genesis_logging_level=genesis_logging_level,
    ) as env:
        env.step(200)
        move_joint_pose(env, {"joint7": 0.5}, num_waypoints=20)
        move_joint_relative_pose(env, {"joint7": np.deg2rad(945.0)}, num_waypoints=20)
        env.step(args.hold_ms)


if __name__ == "__main__":
    main()
