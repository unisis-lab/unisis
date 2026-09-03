from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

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

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_90/KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it.yaml"
CAMERA_POS = (2.0, 0.0, 2.5)
CAMERA_LOOKAT = (0.0, 0.0, 0.8)
CAMERA_FOV = 40
PRE_TASK_SETTLE_STEPS = 200
ACTION_1_STOVE_NAME = "flat_stove_1"
ACTION_2_OBJECT_NAME = "chefmate_8_frypan_1"
ACTION_2_TARGET_OBJECT_NAME = "flat_stove_1"
ACTION_2_TARGET_REGION = "cook_region"


def run_task(env: UnisisBaseEnv) -> None:
    turn_on_stove(env, ACTION_1_STOVE_NAME)
    place_object_on_region(
        env,
        object_name=ACTION_2_OBJECT_NAME,
        target_object_name=ACTION_2_TARGET_OBJECT_NAME,
        region=ACTION_2_TARGET_REGION,
    )


_GENERIC_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "world_center_up": {
            "init": {},
            "context": {
                "world_top_inset": 0.02,
                "closing_axis": "world_x",
            },
        }
    },
}
_BOWL_GRASP_KWARGS = {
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
                "local_aabb_surface_offset": -0.006,
                "local_aabb_center_offset": (-0.05, 0.0, 0.0),
                "local_aabb_approach_rotation_deg": 90.0,
            },
        }
    },
}
_MUG_GRASP_KWARGS = {
    "num_waypoints": 150,
    "grasp_context": {
        "pregrasp_offset": 0.02,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "+x",
                "local_aabb_surface_offset": -0.0,
                "local_aabb_center_offset": (0.0, 0.0, 0.01),
                "local_aabb_approach_rotation_deg": 90.0,
            },
        }
    },
}
_MOKA_POT_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.01,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_surface_offset": -0.012,
                "local_aabb_direction": "+z",
                "local_aabb_center_offset": (0, 0.05, 0),
            },
        }
    },
}
_DEFAULT_PLACEMENT_KWARGS = {
    "preplace_offset": 0.1,
    "clearance": 0.005,
    "bottom_clearance": 0.01,
    "settle_steps": 80,
}
_CONTAINER_PLACEMENT_KWARGS = {
    **_DEFAULT_PLACEMENT_KWARGS,
    "bottom_clearance": 0.15,
}


def place_object_on_region(
    env: UnisisBaseEnv,
    *,
    object_name: str,
    target_object_name: str,
    region: str | None,
) -> None:
    pick_object(env, object_name)
    put_on_region(
        env,
        grasped_object_name=object_name,
        target_object_name=target_object_name,
        region=region,
        placement_kwargs=placement_kwargs_for("On", target_object_name, region),
    )
    open_gripper(env, bound_object=object_name)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def pick_object(env: UnisisBaseEnv, object_name: str) -> None:
    grasp_object(env, object_name, grasp_kwargs=grasp_kwargs_for(object_name))
    close_gripper(env, bound_object=object_name)
    move_relative_pose(env, position=(0.0, 0.0, 0.05), planner="cartesian_push")


def placement_kwargs_for(
    predicate_name: str,
    target_object_name: str,
    region: str | None,
) -> dict[str, Any]:
    if predicate_name == "In":
        if region == "contain_region":
            return _CONTAINER_PLACEMENT_KWARGS
        return _DEFAULT_PLACEMENT_KWARGS
    if target_object_name == "flat_stove_1" and region == "cook_region":
        return {"preplace_offset": 0.1}
    return _DEFAULT_PLACEMENT_KWARGS


def grasp_kwargs_for(object_name: str) -> dict[str, Any]:
    if "akita_black_bowl" in object_name or "white_bowl" in object_name:
        return _BOWL_GRASP_KWARGS
    if "mug" in object_name:
        return _MUG_GRASP_KWARGS
    if "moka_pot" in object_name:
        return _MOKA_POT_GRASP_KWARGS
    return _GENERIC_GRASP_KWARGS


def turn_on_stove(env: UnisisBaseEnv, stove_name: str) -> None:
    set_stove_state(env, stove_name, turn_on=True)


def set_stove_state(env: UnisisBaseEnv, stove_name: str, *, turn_on: bool) -> None:
    grasp_object_link(
        env,
        stove_name,
        "button",
        grasp_kwargs={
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
        },
    )
    close_gripper(env, gripper_width=0.015, grasp_force=(-200, -200))
    delta = -90.0 if turn_on else 90.0
    move_joint_relative_pose(env, {"joint7": np.deg2rad(delta)}, num_waypoints=90)
    open_gripper(env)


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
            recording_camera_pos=CAMERA_POS,
            recording_camera_lookat=CAMERA_LOOKAT,
            recording_camera_fov=CAMERA_FOV,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        if PRE_TASK_SETTLE_STEPS > 0:
            env.step(PRE_TASK_SETTLE_STEPS)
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
