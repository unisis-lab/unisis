from __future__ import annotations

import argparse
from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    execute_articulation,
    grasp_object_link,
    move_relative_pose,
    open_gripper,
)
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_goal/open_the_middle_drawer_of_the_cabinet.yaml"
CAMERA_POS = (2.0, 0.0, 2.5)
CAMERA_LOOKAT = (0.0, 0.0, 0.8)
CAMERA_FOV = 40
PRE_TASK_SETTLE_STEPS = 200
ACTION_1_TARGET_OBJECT_NAME = "wooden_cabinet_1"
ACTION_1_TARGET_LINK_NAME = "cabinet_middle"


def run_task(env: UnisisBaseEnv) -> None:
    open_middle_drawer(
        env,
        target_object_name=ACTION_1_TARGET_OBJECT_NAME,
        target_link_name=ACTION_1_TARGET_LINK_NAME,
    )


_MIDDLE_DRAWER_OPEN_DISTANCE = 0.16
_MIDDLE_DRAWER_GRASP_KWARGS = {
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
_MIDDLE_DRAWER_EXECUTE_KWARGS = {
    "articulation_engine": {
        "push": {
            "init": {},
            "context": {
                "direction": (0.0, -1, 0.0),
                "frame": "world",
                "distance": _MIDDLE_DRAWER_OPEN_DISTANCE,
                "step_size": 0.001,
            },
        },
    },
}


def open_middle_drawer(
    env: UnisisBaseEnv,
    *,
    target_object_name: str,
    target_link_name: str,
) -> None:
    grasp_object_link(
        env,
        target_object_name,
        target_link_name,
        grasp_kwargs=_MIDDLE_DRAWER_GRASP_KWARGS,
    )
    close_gripper(env, grasp_force=(-10, -10))
    execute_articulation(
        env,
        target_object_name,
        link=target_link_name,
        articulation_kwargs=_MIDDLE_DRAWER_EXECUTE_KWARGS,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, -0.06, 0.06), planner="cartesian_push")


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
