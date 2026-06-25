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
    put_into_region,
)
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_10/LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket.yaml"

ALPHABET_SOUP_NAME = "alphabet_soup_1"
TOMATO_SAUCE_NAME = "tomato_sauce_1"
BASKET_NAME = "basket_1"
BASKET_CONTAIN_REGION = "contain_region"

ALPHABET_SOUP_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "world_center_up": {
            "init": {},
            "context": {
                "world_top_inset": 0.03,
                "closing_axis": "world_x",
            },
        }
    },
}

TOMATO_SAUCE_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "world_center_up": {
            "init": {},
            "context": {
                "world_top_inset": 0.015,
                "closing_axis": "world_x",
            },
        }
    },
}

BASKET_PLACEMENT_BASE_KWARGS = {
    "preplace_offset": 0.1,
    "approach_axis": "-z",
    "clearance": 0.005,
    "bottom_clearance": 0.15,
    "settle_steps": 80,
}

ALPHABET_SOUP_PLACEMENT_KWARGS = {
    **BASKET_PLACEMENT_BASE_KWARGS,
    "xy_offset": (-0.028, 0.0),
}

TOMATO_SAUCE_PLACEMENT_KWARGS = {
    **BASKET_PLACEMENT_BASE_KWARGS,
    "object_orientation": {
        "object_axis": "+x",
        "target_axis": "+region_y",
    },
    "xy_offset": (0.028, 0.0),
}


def put_object_in_basket(
    env: UnisisBaseEnv,
    *,
    object_name: str,
    grasp_kwargs: dict[str, Any],
    placement_kwargs: dict[str, Any],
) -> None:
    grasp_object(env, object_name, grasp_kwargs=grasp_kwargs)
    close_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.2))
    put_into_region(
        env,
        grasped_object_name=object_name,
        target_object_name=BASKET_NAME,
        region=BASKET_CONTAIN_REGION,
        placement_kwargs=placement_kwargs,
    )
    open_gripper(env, bound_object=object_name)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def run_task(env: UnisisBaseEnv) -> None:
    put_object_in_basket(
        env,
        object_name=ALPHABET_SOUP_NAME,
        grasp_kwargs=ALPHABET_SOUP_GRASP_KWARGS,
        placement_kwargs=ALPHABET_SOUP_PLACEMENT_KWARGS,
    )
    put_object_in_basket(
        env,
        object_name=TOMATO_SAUCE_NAME,
        grasp_kwargs=TOMATO_SAUCE_GRASP_KWARGS,
        placement_kwargs=TOMATO_SAUCE_PLACEMENT_KWARGS,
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
