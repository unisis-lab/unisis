from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    GenesisRizon4Adapter,
    UnisisBaseEnv,
    close_gripper,
    move_relative_pose,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
RIZON4_URDF = REPO_ROOT / "assets" / "rizon4" / "Rizon4_Flexiv-GN01.urdf"
WOOD_BLOCK_SIZE = [0.026, 0.026, 0.128]
WOOD_BLOCK_POSITION = [-0.2999437, -0.6299587, WOOD_BLOCK_SIZE[2] * 0.5]
INITIAL_GRIPPER_WIDTH = 0.1
FINGER_WIDTH_JOINT_NAME = "finger_width_joint"
GRIPPER_WIDTH_LOG_INTERVAL_STEPS = 100
# finger_width_joint is a virtual master in [0, 0.1] (URDF), NOT fingertip gap in meters.
# With soft contact, commanding 0.0 lets collision meshes overlap while the joint still moves.
# Stop near the wood-block contact plateau (~0.02) instead of driving through the block.
CLOSE_GRASP_WIDTH = 0.023

RIZON4_READY_QPOS = np.array(
    [
        0.099051,
        -2.179175,
        0.569308,
        -1.325877,
        -0.549480,
        -0.560856,
        2.575037,
    ],
    dtype=np.float32,
)


class MinimalRizon4BlockGraspEnv(UnisisBaseEnv):
    """Minimal Rizon4 GN01 scene with one wood block already between the fingers."""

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
                dt=0.002,
                camera_pos=(1.2, -1.8, 0.8),
                camera_lookat=(0.0, 0.0, 0.2),
                camera_fov=35.0,
            )
        )
        self.genesis_logging_level = genesis_logging_level
        self.block = None

    def initialize(self) -> None:
        if self._initialized:
            return
        self.sim.initialize(logging_level=self.genesis_logging_level)
        self._initialized = True

    def setup_robots(self) -> None:
        self.robot = self.add_robot(
            {
                "type": "urdf",
                "name": "rizon4",
                "file": str(RIZON4_URDF),
                "position": [0.0, 0.0, 0.0],
                "rotation": [0.7071, 0.0, 0.0, -0.7071],
                "fixed": True,
                "gravity_compensation": 1.0,
            },
            adapter_cls=GenesisRizon4Adapter,
            adapter_kwargs={"default_qpos": _rizon4_qpos(INITIAL_GRIPPER_WIDTH)},
        )

    def setup_entities(self) -> None:
        self.block = self.add_entity(
            {
                "type": "box",
                "name": "wood_block",
                "size": WOOD_BLOCK_SIZE,
                "position": WOOD_BLOCK_POSITION,
                "surface_color": [0.62, 0.42, 0.22],
            }
        )


def _rizon4_qpos(width: float) -> list[float]:
    width = float(np.clip(width, 0.0, 0.1))
    knuckle_qpos = GenesisRizon4Adapter.knuckle_qpos_from_width(width)
    return [*RIZON4_READY_QPOS.tolist(), width, *knuckle_qpos.tolist()]


def _finger_width_dof(robot) -> int:
    joint = robot.get_joint(FINGER_WIDTH_JOINT_NAME)
    if joint is None:
        raise ValueError(f"Joint {FINGER_WIDTH_JOINT_NAME!r} not found on Rizon4.")
    return int(joint.dofs_idx_local[0])


def _current_gripper_width(env: MinimalRizon4BlockGraspEnv) -> float:
    robot = env.require_robot_adapter().get_backend_robot()
    qpos = np.asarray(robot.get_qpos(), dtype=np.float64).reshape(-1)
    return float(qpos[_finger_width_dof(robot)])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimal Rizon4 GN01 grasp test with one wood block."
    )
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument(
        "--genesis-log-level",
        default="warning",
        choices=["debug", "info", "warning", "error", "critical", "none"],
    )
    args = parser.parse_args()

    genesis_logging_level = (
        None if args.genesis_log_level == "none" else args.genesis_log_level
    )

    with MinimalRizon4BlockGraspEnv(
        show_viewer=not args.headless,
        genesis_logging_level=genesis_logging_level,
    ) as env:
        print(f"wood_block initial position: {WOOD_BLOCK_POSITION}")
        env.step(2)

        close_gripper(env, gripper_width=CLOSE_GRASP_WIDTH)
        # for step_count in range(1, 40001):
        #     env.step()
        #     if step_count % GRIPPER_WIDTH_LOG_INTERVAL_STEPS == 0:
        #         print(
        #             "finger_width_joint (0=closed, 0.1=open, not meters): "
        #             f"{_current_gripper_width(env):.6f}"
        #         )

        move_relative_pose(
            env,
            position=[0.0, 0.0, 0.06],
            planner="cartesian_push",
            grasped_object_name="wood_block",
        )
        env.step(500)


if __name__ == "__main__":
    main()
