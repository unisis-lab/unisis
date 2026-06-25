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
    put_into_region,
)
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_object/pick_up_the_chocolate_pudding_and_place_it_in_the_basket.yaml"

CHOCOLATE_PUDDING_NAME = "chocolate_pudding_1"
BASKET_NAME = "basket_1"
BASKET_CONTAIN_REGION = "contain_region"

CHOCOLATE_PUDDING_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "world_center_up": {
            "init": {},
            "context": {
                "world_top_inset": 0.01,
                "closing_axis": "world_y",
            },
        }
    },
}

BASKET_PLACEMENT_KWARGS = {
    "preplace_offset": 0.1,
    "approach_axis": "-z",
    # "object_orientation": {
    #     "object_axis": "+y",
    #     "target_axis": "+region_y",
    # },
    "clearance": 0.005,
    "bottom_clearance": 0.15,
    "settle_steps": 80,
}


def put_chocolate_pudding_in_basket(env: UnisisBaseEnv) -> None:
    grasp_object(
        env, CHOCOLATE_PUDDING_NAME, grasp_kwargs=CHOCOLATE_PUDDING_GRASP_KWARGS
    )
    close_gripper(env, bound_object=CHOCOLATE_PUDDING_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.2))
    put_into_region(
        env,
        grasped_object_name=CHOCOLATE_PUDDING_NAME,
        target_object_name=BASKET_NAME,
        region=BASKET_CONTAIN_REGION,
        placement_kwargs=BASKET_PLACEMENT_KWARGS,
    )
    open_gripper(env, bound_object=CHOCOLATE_PUDDING_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def run_task(env: UnisisBaseEnv) -> None:
    put_chocolate_pudding_in_basket(env)


def main(show_viewer: bool = False, seed: int | None = None) -> None:
    scene_yaml_path = Path(SCENE_YAML).expanduser().resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": seed} if seed is not None else {},
            show_viewer=show_viewer,
            enable_unity_sync=True,
            auto_add_ground=False,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        env.step(200)
        run_task(env)

        env.step(1000)
        print_libero_goal_evaluation(env, scene_yaml_path)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Enable viewer.")
    parser.add_argument("--seed", type=int, default=None, help="Genesis random seed.")
    args = parser.parse_args()
    main(show_viewer=args.vis, seed=args.seed)
