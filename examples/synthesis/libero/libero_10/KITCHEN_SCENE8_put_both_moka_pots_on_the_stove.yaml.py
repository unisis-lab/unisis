from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    grasp_object_link,
    move_joint_relative_pose,
    move_relative_pose,
    open_gripper,
    put_on_region,
)
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_10/KITCHEN_SCENE8_put_both_moka_pots_on_the_stove.yaml"

STOVE_NAME = "flat_stove_1"
STOVE_SWITCH_LINK_NAME = "button"
STOVE_COOK_REGION_NAME = "cook_region"
MOKA_POT_1_NAME = "moka_pot_1"
MOKA_POT_2_NAME = "moka_pot_2"

STOVE_SWITCH_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.06,
        "width_clearance": 0.01,
        "max_gripper_width": 0.08,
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
MOKA_POT_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.01,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_surface_offset": -0.035,
                "local_aabb_direction": "+z",
                "approach_axis": (0.0, -1.0, -4.0),
                "approach_axis_frame": "object",
                "local_aabb_center_offset": (0.0, 0.045, 0.0),
            },
        }
    },
}
MOKA_POT_PLACEMENT_KWARGS = {
    "preplace_offset": 0.2,
    "approach_step_size": 0.002,
    "num_waypoints": 130,
    "settle_steps": 80,
    "clearance": 0.01,
    "object_anchor": "bottom_center",
}
MOKA_POT_1_COOK_REGION_OFFSET = (-0.033, -0.033)
MOKA_POT_2_COOK_REGION_OFFSET = (0.033, 0.033)


def turn_on_the_stove(env: UnisisBaseEnv) -> None:
    grasp_object_link(
        env,
        STOVE_NAME,
        STOVE_SWITCH_LINK_NAME,
        grasp_kwargs=STOVE_SWITCH_GRASP_KWARGS,
    )
    close_gripper(env, grasp_force=(-20, -20))
    move_joint_relative_pose(env, {"joint7": np.deg2rad(-90.0)}, num_waypoints=120)
    open_gripper(env)


def put_moka_pot_on_stove(
    env: UnisisBaseEnv,
    moka_pot_name: str,
    *,
    cook_region_offset: tuple[float, float],
) -> None:
    grasp_object(env, moka_pot_name, grasp_kwargs=MOKA_POT_GRASP_KWARGS)
    close_gripper(env, grasp_force=(-50, -50))
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.2),
        planner="cartesian_push",
        grasped_object_name=moka_pot_name,
    )
    put_on_region(
        env,
        grasped_object_name=moka_pot_name,
        target_object_name=STOVE_NAME,
        region=STOVE_COOK_REGION_NAME,
        placement_kwargs={
            **MOKA_POT_PLACEMENT_KWARGS,
            "xy_offset": cook_region_offset,
        },
    )
    open_gripper(env, settle_steps=120)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def run_task(env: UnisisBaseEnv) -> None:
    turn_on_the_stove(env)
    put_moka_pot_on_stove(
        env,
        MOKA_POT_1_NAME,
        cook_region_offset=MOKA_POT_1_COOK_REGION_OFFSET,
    )
    put_moka_pot_on_stove(
        env,
        MOKA_POT_2_NAME,
        cook_region_offset=MOKA_POT_2_COOK_REGION_OFFSET,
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
            recording_camera_pos=(2.0, 0.0, 2.5),
            recording_camera_lookat=(0.0, 0.0, 0.8),
            recording_camera_fov=40,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        env.step(200)
        run_task(env)
        from genesis.engine.entities.rigid_entity import RigidEntity

        pot1: RigidEntity = env.require_entity(MOKA_POT_1_NAME)
        pot2: RigidEntity = env.require_entity(MOKA_POT_2_NAME)
        print(pot1.get_pos())
        print(pot2.get_pos())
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
