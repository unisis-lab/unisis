from __future__ import annotations

import argparse
from pathlib import Path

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

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_10/LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate.yaml"

WHITE_MUG_NAME = "porcelain_mug_1"
CHOCOLATE_PUDDING_NAME = "chocolate_pudding_1"
PLATE_NAME = "plate_1"
TABLE_NAME = "living_room_table"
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

CHOCOLATE_PUDDING_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "+z",
                "local_aabb_surface_offset": -0.005,
                "local_aabb_center_offset": (-0.02, 0.0, 0.0),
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

TABLE_PLATE_RIGHT_PLACEMENT_KWARGS = {
    "preplace_offset": 0.12,
    "approach_axis": "-z",
    "clearance": 0.015,
    "settle_steps": 80,
    "xy_offset": (0.161, -0.309),
}


def put_white_mug_on_plate(env: UnisisBaseEnv) -> None:
    grasp_object(env, WHITE_MUG_NAME, grasp_kwargs=WHITE_MUG_GRASP_KWARGS)
    close_gripper(env)
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.12),
        planner="cartesian_push",
        grasped_object_name=WHITE_MUG_NAME,
    )
    put_on_region(
        env,
        grasped_object_name=WHITE_MUG_NAME,
        target_object_name=PLATE_NAME,
        region=PLATE_TOP_SITE_NAME,
        placement_kwargs=PLATE_PLACEMENT_KWARGS,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def put_pudding_to_right_of_plate(env: UnisisBaseEnv) -> None:
    grasp_object(
        env,
        CHOCOLATE_PUDDING_NAME,
        grasp_kwargs=CHOCOLATE_PUDDING_GRASP_KWARGS,
    )
    close_gripper(env, grasp_force=(-10, -10))
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.12),
        planner="cartesian_push",
        grasped_object_name=CHOCOLATE_PUDDING_NAME,
    )
    put_on_region(
        env,
        grasped_object_name=CHOCOLATE_PUDDING_NAME,
        target_object_name=TABLE_NAME,
        placement_kwargs=TABLE_PLATE_RIGHT_PLACEMENT_KWARGS,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def run_task(env: UnisisBaseEnv) -> None:
    put_white_mug_on_plate(env)
    put_pudding_to_right_of_plate(env)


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
        from genesis.engine.entities.rigid_entity import RigidEntity

        pudding: RigidEntity = env.require_entity(CHOCOLATE_PUDDING_NAME)
        print(pudding.get_pos())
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
