"""
Debug ``put_on_region`` with a wood block and the LIBERO flat stove.

Run from the repository root:

    uv run python examples/synthesis/primitives/placement/put_on_region_flat_stove.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    GenesisFrankaAdapter,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_on_region,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
FLAT_STOVE_XML = REPO_ROOT / "assets/libero/assets/articulated_objects/flat_stove.xml"
WOOD_BLOCK_SIZE = [0.035, 0.035, 0.035]
WOOD_BLOCK_NAME = "wood_block"
STOVE_NAME = "flat_stove"
STOVE_COOK_REGION = "cook_region"


class FlatStovePutOnRegionEnv(UnisisBaseEnv):
    """Minimal Franka scene for debugging placement onto flat_stove cook_region."""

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
                camera_pos=(1.15, -1.35, 0.75),
                camera_lookat=(0.35, 0.0, 0.18),
                camera_fov=35.0,
            )
        )
        self.genesis_logging_level = genesis_logging_level
        self.robot = None
        self.stove = None
        self.block = None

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
                "fixed": True,
            },
            adapter_cls=GenesisFrankaAdapter,
        )

    def setup_entities(self) -> None:
        self.stove = self.add_entity(
            {
                "type": "mjcf",
                "name": STOVE_NAME,
                "file": str(FLAT_STOVE_XML),
                "position": [0.5, 0.0, 0.02],
                "rotation": [1.0, 0.0, 0.0, 0.0],
            }
        )
        self.block = self.add_entity(
            {
                "type": "box",
                "name": WOOD_BLOCK_NAME,
                "size": WOOD_BLOCK_SIZE,
                "position": [0.42, -0.22, WOOD_BLOCK_SIZE[2] * 0.5],
                "surface_color": [0.62, 0.42, 0.22],
            }
        )


def put_block_on_flat_stove(env: UnisisBaseEnv) -> dict[str, object]:
    grasp_object(
        env,
        WOOD_BLOCK_NAME,
        grasp_kwargs={
            "grasp_context": {
                "pregrasp_offset": 0.22,
            },
            "grasp_engine": {
                "world_center_up": {
                    "init": {},
                    "context": {"world_top_inset": 0.004},
                },
            },
            "num_waypoints": 120,
        },
    )
    close_gripper(
        env,
        gripper_width=0.025,
        bound_object=WOOD_BLOCK_NAME,
        pre_force_steps=120,
        post_force_steps=60,
    )
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.08),
        grasped_object_name=WOOD_BLOCK_NAME,
    )
    result = put_on_region(
        env,
        WOOD_BLOCK_NAME,
        STOVE_NAME,
        region=STOVE_COOK_REGION,
        placement_kwargs={
            "budget": 1,
            "preplace_offset": 0.12,
            "approach_step_size": 0.002,
            "num_waypoints": 80,
            "settle_steps": 80,
            "clearance": 0.004,
            "bottom_clearance": 0.004,
            "object_anchor": "bottom_center",
        },
    )
    open_gripper(env, bound_object=WOOD_BLOCK_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.08))
    return result


def _print_placement_result(result: dict[str, object]) -> None:
    candidate = result["candidate"]
    print("[put_on_region debug] region:", result["region"])
    print("[put_on_region debug] candidate:", getattr(candidate, "label", candidate))
    print(
        "[put_on_region debug] viewer frames: yellow=placement_anchor, blue=object_goal, "
        "cyan=object_preplace, green=preplace_hand, red=goal_hand"
    )
    print(
        "[put_on_region debug] placement_point:",
        np.round(getattr(candidate, "placement_point"), 4),
    )
    print(
        "[put_on_region debug] object_goal_pos:",
        np.round(result["object_goal_pos"], 4),
    )
    print(
        "[put_on_region debug] path lengths:",
        f"preplace={result['preplace_path_length']}",
        f"approach={result['approach_path_length']}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Debug put_on_region by placing a wood block on flat_stove cook_region."
    )
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument(
        "--post-steps",
        type=int,
        default=500,
        help="Simulation steps to run after releasing the block.",
    )
    parser.add_argument(
        "--genesis-log-level",
        default="warning",
        choices=["debug", "info", "warning", "error", "critical", "none"],
    )
    args = parser.parse_args()

    if not FLAT_STOVE_XML.is_file():
        raise FileNotFoundError(f"flat_stove.xml not found: {FLAT_STOVE_XML}")

    genesis_logging_level = (
        None if args.genesis_log_level == "none" else args.genesis_log_level
    )
    with FlatStovePutOnRegionEnv(
        show_viewer=not args.headless,
        genesis_logging_level=genesis_logging_level,
    ) as env:
        env.step(300)
        result = put_block_on_flat_stove(env)
        _print_placement_result(result)
        env.step(args.post_steps)


if __name__ == "__main__":
    main()
