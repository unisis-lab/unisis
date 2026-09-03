from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object_link,
    move_joint_relative_pose,
    open_gripper,
)
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_90/KITCHEN_SCENE8_turn_off_the_stove.yaml"
CAMERA_POS = (2.0, 0.0, 2.5)
CAMERA_LOOKAT = (0.0, 0.0, 0.8)
CAMERA_FOV = 40
PRE_TASK_SETTLE_STEPS = 200
ACTION_1_STOVE_NAME = "flat_stove_1"


def run_task(env: UnisisBaseEnv) -> None:
    turn_off_stove(env, ACTION_1_STOVE_NAME)


def turn_off_stove(env: UnisisBaseEnv, stove_name: str) -> None:
    set_stove_state(env, stove_name, turn_on=False)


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
