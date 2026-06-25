from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    approach_articulation,
    close_gripper,
    execute_articulation,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_into_region,
)
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it.yaml"

CABINET_NAME = "white_cabinet_1"
BOTTOM_DRAWER_LINK_NAME = "cabinet_bottom"
# bottom_level slides along cabinet +Y; scene yaw=180° maps that to world -Y.
DRAWER_CLOSE_PUSH_DIRECTION = (0.0, -1.0, 0.0)
# Fingertip advance axis (hand Z): 45° between world -Z and -Y.
DRAWER_FINGERTIP_APPROACH_DIRECTION = (0.0, -1.0, -1.0)
# Jaw-opening axis (hand Y): world +X, perpendicular to tilted approach.
DRAWER_CLOSE_CLOSING_AXIS = (1.0, 0.0, 0.0)
BOWL_NAME = "akita_black_bowl_1"
BOWL_GRASP_KWARGS = {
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
# TODO: 调整 pre-contact 的轴向；自动化推进距离（approach offset / execute distance）。
DRAWER_PUSH_KWARGS = {
    "articulation_engine": {
        "push": {
            "init": {},
            "context": {
                "direction": DRAWER_CLOSE_PUSH_DIRECTION,
                "frame": "world",
                "offset": 0.10,
                "approach_direction": DRAWER_FINGERTIP_APPROACH_DIRECTION,
                "closing_axis": DRAWER_CLOSE_CLOSING_AXIS,
                "closing_axis_frame": "world",
                "step_size": 0.002,
            },
        },
    },
}
DRAWER_EXECUTE_KWARGS = {
    "articulation_engine": {
        "push": {
            "init": {},
            "context": {
                "direction": DRAWER_CLOSE_PUSH_DIRECTION,
                "frame": "world",
                "distance": 0.15,
                "step_size": 0.002,
            },
        },
    },
}


def put_bowl_in_bottom_drawer(env: UnisisBaseEnv) -> None:
    grasp_object(env, BOWL_NAME, grasp_kwargs=BOWL_GRASP_KWARGS)
    close_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.03), planner="cartesian_push")
    put_into_region(
        env,
        grasped_object_name=BOWL_NAME,
        target_object_name=CABINET_NAME,
        target_link_name=BOTTOM_DRAWER_LINK_NAME,
    )
    open_gripper(env, bound_object=BOWL_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def push_bottom_drawer_closed(env: UnisisBaseEnv) -> None:
    open_gripper(env)
    approach_articulation(
        env,
        CABINET_NAME,
        link=BOTTOM_DRAWER_LINK_NAME,
        articulation_kwargs=DRAWER_PUSH_KWARGS,
    )
    execute_articulation(
        env,
        CABINET_NAME,
        link=BOTTOM_DRAWER_LINK_NAME,
        articulation_kwargs=DRAWER_EXECUTE_KWARGS,
    )
    move_relative_pose(env, position=(0.0, 0.05, 0.05), planner="cartesian_push")


def run_task(env: UnisisBaseEnv) -> None:
    put_bowl_in_bottom_drawer(env)
    push_bottom_drawer_closed(env)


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
        cabinet = env.require_entity("white_cabinet_1")
        print(cabinet.get_dof_positions())
        print(cabinet.get_joint_state_value("bottom_level"))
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
