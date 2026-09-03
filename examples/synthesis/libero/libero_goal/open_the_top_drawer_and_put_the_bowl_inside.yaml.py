from __future__ import annotations

import argparse
from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    execute_articulation,
    grasp_object,
    grasp_object_link,
    move_relative_pose,
    open_gripper,
    put_into_region,
)
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_goal/open_the_top_drawer_and_put_the_bowl_inside.yaml"
CAMERA_POS = (2.0, 0.0, 2.5)
CAMERA_LOOKAT = (0.0, 0.0, 0.8)
CAMERA_FOV = 40
PRE_TASK_SETTLE_STEPS = 200
POST_OPEN_DRAWER_CKPT = Path(
    "output/open_the_top_drawer_and_put_the_bowl_inside_after_open_drawer.ckpt"
)
BOWL_OBJECT_NAME = "akita_black_bowl_1"
CABINET_OBJECT_NAME = "wooden_cabinet_1"
TOP_DRAWER_LINK_NAME = "cabinet_top"
STOVE_OBJECT_NAME = "flat_stove_1"
STOVE_REGION = "cook_region"

_TOP_DRAWER_OPEN_DISTANCE = 0.16
_TOP_DRAWER_GRASP_KWARGS = {
    "num_waypoints": 120,
    "grasp_context": {
        "pregrasp_offset": 0.06,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "-y",
                "local_aabb_surface_offset": -0.002,
                "local_aabb_approach_rotation_deg": 0.0,
            },
        },
    },
}
_TOP_DRAWER_EXECUTE_KWARGS = {
    "articulation_engine": {
        "push": {
            "init": {},
            "context": {
                "direction": (0.0, -1, 0.0),
                "frame": "world",
                "distance": _TOP_DRAWER_OPEN_DISTANCE,
                "step_size": 0.001,
            },
        },
    },
}
_BOWL_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "+z",
                "local_aabb_surface_offset": -0.03,
                "local_aabb_center_offset": (-0.045, -0.035, 0.0),
                "local_aabb_approach_rotation_deg": 90.0,
            },
        }
    },
}
_STOVE_PLACEMENT_KWARGS = {"preplace_offset": 0.08}

checkpoint_path = POST_OPEN_DRAWER_CKPT.expanduser().resolve()
checkpoint_path.parent.mkdir(parents=True, exist_ok=True)


def run_task(env: UnisisBaseEnv) -> None:
    open_top_drawer(env, target_object_name=CABINET_OBJECT_NAME)

    put_bowl_into_top_drawer(
        env,
        bowl_object_name=BOWL_OBJECT_NAME,
        cabinet_object_name=CABINET_OBJECT_NAME,
    )


def open_top_drawer(env: UnisisBaseEnv, *, target_object_name: str) -> None:
    grasp_object_link(
        env,
        target_object_name,
        TOP_DRAWER_LINK_NAME,
        grasp_kwargs=_TOP_DRAWER_GRASP_KWARGS,
    )
    close_gripper(env, grasp_force=(-15, -15))
    execute_articulation(
        env,
        target_object_name,
        link=TOP_DRAWER_LINK_NAME,
        articulation_kwargs=_TOP_DRAWER_EXECUTE_KWARGS,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, -0.06, 0.15), planner="cartesian_push")


def put_bowl_into_top_drawer(
    env: UnisisBaseEnv,
    *,
    bowl_object_name: str,
    cabinet_object_name: str,
) -> None:
    grasp_object(env, bowl_object_name, grasp_kwargs=_BOWL_GRASP_KWARGS)
    # env.sim.save_checkpoint(checkpoint_path)
    # env.sim.load_checkpoint(checkpoint_path)
    close_gripper(env, grasp_force=(-30, -30))
    move_relative_pose(env, position=(0.0, -0.05, 0.05), planner="cartesian_push")
    # env.sim.save_checkpoint(checkpoint_path)
    # env.sim.load_checkpoint(checkpoint_path)
    put_into_region(
        env,
        grasped_object_name=bowl_object_name,
        target_object_name=cabinet_object_name,
        target_link_name=TOP_DRAWER_LINK_NAME,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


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
