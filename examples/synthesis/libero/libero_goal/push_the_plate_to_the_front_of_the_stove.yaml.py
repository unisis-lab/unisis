from __future__ import annotations

import argparse
from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    move_relative_pose,
    move_to_pose,
)
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_goal/push_the_plate_to_the_front_of_the_stove.yaml"
CAMERA_POS = (2.0, 0.0, 2.5)
CAMERA_LOOKAT = (0.0, 0.0, 0.8)
CAMERA_FOV = 40
PRE_TASK_SETTLE_STEPS = 200
PUSH_START_POSITION = (0.125, 0.095, 0.875)
PUSH_START_ORIENTATION = (180.0, 0.0, 45.0)
PUSH_CONTACT_OFFSET = (0.0, 0.0, -0.045)
PUSH_TO_STOVE_FRONT_OFFSET = (-0.16, -0.35, 0.0)
PUSH_RETREAT_OFFSET = (0.0, 0.0, 0.08)


def run_task(env: UnisisBaseEnv) -> None:
    close_gripper(env)
    move_to_pose(
        env,
        position=PUSH_START_POSITION,
        orientation=PUSH_START_ORIENTATION,
    )
    move_relative_pose(env, position=PUSH_CONTACT_OFFSET, planner="cartesian_push")
    move_relative_pose(
        env,
        position=PUSH_TO_STOVE_FRONT_OFFSET,
        planner="cartesian_push",
    )
    move_relative_pose(env, position=PUSH_RETREAT_OFFSET, planner="cartesian_push")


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
