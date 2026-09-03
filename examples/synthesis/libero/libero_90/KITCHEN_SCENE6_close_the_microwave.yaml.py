from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    approach_articulation,
    execute_articulation,
    move_relative_pose,
    open_gripper,
)
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_90/KITCHEN_SCENE6_close_the_microwave.yaml"
CAMERA_POS = (2.0, 0.0, 2.5)
CAMERA_LOOKAT = (0.0, 0.0, 0.8)
CAMERA_FOV = 40
PRE_TASK_SETTLE_STEPS = 200
ACTION_1_TARGET_OBJECT_NAME = "microwave_1"
ACTION_1_TARGET_REGION = None


def run_task(env: UnisisBaseEnv) -> None:
    close_drawer_or_door(
        env,
        target_object_name=ACTION_1_TARGET_OBJECT_NAME,
        region=ACTION_1_TARGET_REGION,
    )


_MICROWAVE_DOOR_LINK = "microdoorroot"
_MICROWAVE_DOOR_JOINT = "microjoint"
_MICROWAVE_OPEN_QPOS = -1.57
_MICROWAVE_CLOSED_QPOS = 0.0


def close_drawer_or_door(
    env: UnisisBaseEnv,
    *,
    target_object_name: str,
    region: str | None,
) -> None:
    execute_articulated_open_close(
        env,
        target_object_name=target_object_name,
        region=region,
        open_articulation=False,
    )


def execute_articulated_open_close(
    env: UnisisBaseEnv,
    *,
    target_object_name: str,
    region: str | None,
    open_articulation: bool,
) -> None:
    execute_microwave_door(env, target_object_name, open_door=open_articulation)


def execute_microwave_door(
    env: UnisisBaseEnv,
    microwave_name: str,
    *,
    open_door: bool,
) -> None:
    open_gripper(env)
    approach_articulation(
        env,
        microwave_name,
        link=_MICROWAVE_DOOR_LINK,
        articulation_kwargs=microwave_approach_kwargs(),
    )
    execute_articulation(
        env,
        microwave_name,
        link=_MICROWAVE_DOOR_LINK,
        articulation_kwargs=microwave_execute_kwargs(open_door=open_door),
    )
    move_relative_pose(env, position=(0.0, -0.1, 0.1), planner="cartesian_push")


def microwave_approach_kwargs() -> dict[str, Any]:
    return {
        "articulation_context": {
            "num_waypoints": 120,
        },
        "articulation_engine": {
            "push": {
                "init": {},
                "context": {
                    "direction": (0.939, -0.343, 0.0),
                    "frame": "world",
                    "offset": 0.1,
                    "face_percentile": 10.0,
                    "approach_direction": "-z",
                    "step_size": 0.002,
                },
            },
        },
    }


def microwave_execute_kwargs(*, open_door: bool) -> dict[str, Any]:
    target_qpos = _MICROWAVE_OPEN_QPOS if open_door else _MICROWAVE_CLOSED_QPOS
    return {
        "articulation_context": {
            "num_waypoints": 80,
        },
        "articulation_engine": {
            "hinge": {
                "init": {},
                "context": {
                    "joint": _MICROWAVE_DOOR_JOINT,
                    "target_joint_position": target_qpos,
                    "step_size": 0.002,
                },
            },
        },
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
