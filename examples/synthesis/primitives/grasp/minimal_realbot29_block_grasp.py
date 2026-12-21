"""Realbot29 block-grasping example.

Not runnable yet: loading the full robot URDF in Genesis uses too much memory.
The lightweight right-arm model and adapter still need simulation validation and calibration.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis import (
    BaseEnvConfig,
    GenesisRealbot29Adapter,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
REALBOT29_URDF = (
    REPO_ROOT / "outputs" / "realbots2" / "urdf" / "realbots29_right_arm_genesis.urdf"
)

BLOCK_SIZE = [0.04, 0.04, 0.04]
BLOCK_POSITION = [-0.20, 0.40, 0.545]


class MinimalRealbot29BlockGraspEnv(UnisisBaseEnv):
    """Minimal Realbot29 right-arm scene with a table and one block."""

    def __init__(
        self,
        *,
        show_viewer: bool = True,
        genesis_logging_level: str | None = "warning",
    ) -> None:
        super().__init__(
            BaseEnvConfig(
                device=Device.CPU,
                genesis_precision="32",
                show_viewer=show_viewer,
                auto_add_ground=True,
                enable_unity_sync=False,
                dt=0.002,
                camera_pos=(1.8, -1.8, 1.5),
                camera_lookat=(-0.15, 0.25, 0.65),
                camera_fov=35.0,
            )
        )
        self.genesis_logging_level = genesis_logging_level

    def initialize(self) -> None:
        if self._initialized:
            return
        self.sim.initialize(logging_level=self.genesis_logging_level)
        self._initialized = True

    def setup_robots(self) -> None:
        if not REALBOT29_URDF.is_file():
            raise FileNotFoundError(
                f"Genesis-compatible Realbot29 URDF not found: {REALBOT29_URDF}"
            )

        self.robot = self.add_robot(
            {
                "type": "urdf",
                "name": "realbot29",
                "file": str(REALBOT29_URDF),
                "position": [0.0, 0.0, 0.0],
                "fixed": True,
                "gravity_compensation": 1.0,
                "decimate": True,
                "decimate_face_num": 500,
                "convexify": False,
                "merge_fixed_links": True,
                "links_to_keep": [GenesisRealbot29Adapter.DEFAULT_EE_LINK_NAME],
            },
            adapter_cls=GenesisRealbot29Adapter,
        )

    def setup_entities(self) -> None:
        self.add_entity(
            {
                "type": "box",
                "name": "table",
                "size": [0.25, 0.25, 0.525],
                "position": [-0.20, 0.40, 0.2625],
                "fixed": True,
                "surface_color": [0.45, 0.32, 0.20],
            }
        )
        self.block = self.add_entity(
            {
                "type": "box",
                "name": "block",
                "size": BLOCK_SIZE,
                "position": BLOCK_POSITION,
                "surface_color": [0.95, 0.35, 0.15],
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimal Realbot29 right-arm block grasp test."
    )
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument(
        "--steps",
        type=int,
        default=500,
        help="Simulation steps after lifting the block.",
    )
    parser.add_argument(
        "--genesis-log-level",
        default="info",
        choices=["debug", "info", "warning", "error", "critical", "none"],
    )
    args = parser.parse_args()

    genesis_logging_level = (
        None if args.genesis_log_level == "none" else args.genesis_log_level
    )
    with MinimalRealbot29BlockGraspEnv(
        show_viewer=not args.headless,
        genesis_logging_level=genesis_logging_level,
    ) as env:
        env.step(100)
        grasp_object(
            env,
            "block",
            grasp_kwargs={
                "grasp_context": {
                    "pregrasp_offset": 0.06,
                    "max_gripper_width": 0.085,
                }
            },
        )
        # The weld keeps this adapter smoke test deterministic while the new
        # gripper's contact gains and friction are tuned against the real robot.
        close_gripper(
            env,
            gripper_width=BLOCK_SIZE[0],
            bound_object="block",
            pre_force_steps=200,
            post_force_steps=100,
            sustain_closed_steps=100,
        )
        move_relative_pose(
            env,
            position=[0.0, 0.0, 0.10],
            planner="cartesian_push",
            grasped_object_name="block",
        )
        env.step(max(1, args.steps))


if __name__ == "__main__":
    main()
