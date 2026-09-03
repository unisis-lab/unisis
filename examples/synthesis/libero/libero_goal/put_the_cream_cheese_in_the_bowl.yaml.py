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

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_goal/put_the_cream_cheese_in_the_bowl.yaml"
CAMERA_POS = (2.0, 0.0, 2.5)
CAMERA_LOOKAT = (0.0, 0.0, 0.8)
CAMERA_FOV = 40
PRE_TASK_SETTLE_STEPS = 200
CREAM_CHEESE_OBJECT_NAME = "cream_cheese_1"
BOWL_OBJECT_NAME = "akita_black_bowl_1"


def run_task(env: UnisisBaseEnv) -> None:
    grasp_object(
        env,
        CREAM_CHEESE_OBJECT_NAME,
        grasp_kwargs=CREAM_CHEESE_GRASP_KWARGS,
    )
    close_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.05), planner="cartesian_push")
    put_on_region(
        env,
        grasped_object_name=CREAM_CHEESE_OBJECT_NAME,
        target_object_name=BOWL_OBJECT_NAME,
        placement_kwargs=BOWL_PLACEMENT_KWARGS,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


CREAM_CHEESE_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "world_center_up": {
            "init": {},
            "context": {
                "world_top_inset": 0.0,
                "closing_axis": "object_short_axis",
            },
        }
    },
}
BOWL_PLACEMENT_KWARGS = {
    "preplace_offset": 0.1,
    "clearance": 0.005,
    "bottom_clearance": 0.01,
    "settle_steps": 80,
}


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
