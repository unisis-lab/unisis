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

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_10/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy.yaml"

BOOK_NAME = "black_book_1"
CADDY_NAME = "desk_caddy_1"
CADDY_BACK_REGION = "back_contain_region"

BOOK_GRASP_KWARGS = {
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
                "local_aabb_surface_offset": -0.01,
            },
        }
    },
}

BACK_COMPARTMENT_PLACEMENT_KWARGS = {
    "num_waypoints": 220,
    "final_hold_ms": 300,
    "preplace_offset": 0.2,
    "approach_axis": "-z",
    "clearance": 0.004,
    "bottom_clearance": 0.02,
    "settle_steps": 80,
    "object_orientation": {
        "object_axis": "+y",
        "target_axis": "+region_y",
        # "secondary_object_axis": "",
        # "secondary_target_axis": "",
    },
}


def put_book_in_back_compartment(env: UnisisBaseEnv) -> None:
    grasp_object(env, BOOK_NAME, grasp_kwargs=BOOK_GRASP_KWARGS)
    close_gripper(env)
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.12),
        planner="cartesian_push",
        grasped_object_name=BOOK_NAME,
    )
    put_into_region(
        env,
        grasped_object_name=BOOK_NAME,
        target_object_name=CADDY_NAME,
        region=CADDY_BACK_REGION,
        placement_kwargs=BACK_COMPARTMENT_PLACEMENT_KWARGS,
    )
    # open_gripper(env)
    # move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def run_task(env: UnisisBaseEnv) -> None:
    put_book_in_back_compartment(env)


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
