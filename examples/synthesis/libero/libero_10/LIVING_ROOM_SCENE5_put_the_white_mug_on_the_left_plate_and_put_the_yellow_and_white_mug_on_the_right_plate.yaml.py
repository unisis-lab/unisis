from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_on_region,
)
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_10/LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate.yaml"

WHITE_MUG_NAME = "porcelain_mug_1"
YELLOW_WHITE_MUG_NAME = "white_yellow_mug_1"
LEFT_PLATE_NAME = "plate_1"
RIGHT_PLATE_NAME = "plate_2"
PLATE_TOP_SITE_NAME = "top_site"

WHITE_MUG_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.08,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "+z",
                "local_aabb_surface_offset": -0.015,
                "local_aabb_center_offset": (-0.01, 0.045, 0.0),
            },
        }
    },
}

YELLOW_WHITE_MUG_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.08,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "+z",
                "local_aabb_surface_offset": -0.015,
                "local_aabb_center_offset": (-0.01, 0.045, 0.0),
            },
        }
    },
}

PLATE_PLACEMENT_KWARGS = {
    "preplace_offset": 0.12,
    "approach_axis": "-z",
    "clearance": 0.005,
    "settle_steps": 80,
}


def put_object_on_plate(
    env: UnisisBaseEnv,
    *,
    object_name: str,
    plate_name: str,
    grasp_kwargs: dict[str, Any],
    placement_kwargs: dict[str, Any],
) -> None:
    grasp_object(env, object_name, grasp_kwargs=grasp_kwargs)
    close_gripper(env)
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.12),
        planner="cartesian_push",
        grasped_object_name=object_name,
    )
    put_on_region(
        env,
        grasped_object_name=object_name,
        target_object_name=plate_name,
        region=PLATE_TOP_SITE_NAME,
        placement_kwargs=placement_kwargs,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def run_task(env: UnisisBaseEnv) -> None:
    put_object_on_plate(
        env,
        object_name=WHITE_MUG_NAME,
        plate_name=LEFT_PLATE_NAME,
        grasp_kwargs=WHITE_MUG_GRASP_KWARGS,
        placement_kwargs=PLATE_PLACEMENT_KWARGS,
    )
    put_object_on_plate(
        env,
        object_name=YELLOW_WHITE_MUG_NAME,
        plate_name=RIGHT_PLATE_NAME,
        grasp_kwargs=YELLOW_WHITE_MUG_GRASP_KWARGS,
        placement_kwargs=PLATE_PLACEMENT_KWARGS,
    )


def main(show_viewer: bool = False, seed: int | None = None) -> None:
    scene_yaml_path = Path(SCENE_YAML).expanduser().resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": seed} if seed is not None else {},
            show_viewer=show_viewer,
            enable_unity_sync=False,
            auto_add_ground=False,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        env.step(200)
        run_task(env)
        env.step(10)
        print_libero_goal_evaluation(env, scene_yaml_path)
        if show_viewer:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Enable viewer.")
    parser.add_argument("--seed", type=int, default=None, help="Genesis random seed.")
    args = parser.parse_args()
    main(show_viewer=args.vis, seed=args.seed)
