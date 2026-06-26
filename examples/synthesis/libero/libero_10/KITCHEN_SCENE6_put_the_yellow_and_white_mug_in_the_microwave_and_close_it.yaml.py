from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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

SCENE_YAML = (
    "examples/synthesis/scene_yaml/libero/libero_10/"
    "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it.yaml"
)

MICROWAVE_NAME = "microwave_1"
MICROWAVE_DOOR_LINK_NAME = "microdoorroot"
MICROWAVE_DOOR_JOINT_NAME = "microjoint"
MUG_NAME = "white_yellow_mug_1"

MICROWAVE_DOOR_APPROACH_KWARGS = {
    "articulation_context": {
        "num_waypoints": 120,
    },
    "articulation_engine": {
        "push": {
            "init": {},
            "context": {
                "direction": (0.939, -0.343, -1.0),
                "frame": "world",
                "offset": 0.1,
                "face_percentile": 10.0,
                "approach_direction": "-z",
                "step_size": 0.002,
            },
        },
    },
}

MICROWAVE_DOOR_CLOSE_KWARGS = {
    "articulation_context": {
        "num_waypoints": 80,
    },
    "articulation_engine": {
        "hinge": {
            "init": {},
            "context": {
                "joint": MICROWAVE_DOOR_JOINT_NAME,
                "target_joint_position": 0.0,
                "step_size": 0.002,
            },
        },
    },
}


def put_mug_in_microwave(env: UnisisBaseEnv) -> None:
    grasp_object(
        env,
        MUG_NAME,
        grasp_kwargs={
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
                        "local_aabb_center_offset": (-0.02, 0.0, 0.01),
                        "local_aabb_approach_rotation_deg": 90.0,
                        "approach_axis": (-0.7071, 0.0, -0.7071),
                        "approach_axis_frame": "object",
                    },
                }
            },
        },
    )
    close_gripper(
        env,
        grasp_force=(-120, -120),
        pre_force_steps=700,
        post_force_steps=300,
        sustain_closed_steps=800,
    )
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.025),
        cartesian_step_size=0.0005,
        planner="cartesian_push",
    )
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.025),
        cartesian_step_size=0.0005,
        planner="cartesian_push",
    )
    put_into_region(
        env,
        grasped_object_name=MUG_NAME,
        target_object_name=MICROWAVE_NAME,
        region="heating_region",
        placement_kwargs={
            "num_waypoints": 210,
            "preplace_offset": 0.1,
            "approach_axis": "+y",
            "xy_offset": (-0.04, -0.013),
            "bottom_clearance": 0.02,
            "object_orientation": {
                "object_axis": "+x",
                "target_axis": "-y",
            },
        },
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, -0.1, 0.00), planner="cartesian_push")
    move_relative_pose(env, position=(0.0, -0.1, 0.10), planner="cartesian_push")


def close_microwave(env: UnisisBaseEnv) -> None:
    approach_articulation(
        env,
        MICROWAVE_NAME,
        link=MICROWAVE_DOOR_LINK_NAME,
        articulation_kwargs=MICROWAVE_DOOR_APPROACH_KWARGS,
    )
    execute_articulation(
        env,
        MICROWAVE_NAME,
        link=MICROWAVE_DOOR_LINK_NAME,
        articulation_kwargs=MICROWAVE_DOOR_CLOSE_KWARGS,
    )
    move_relative_pose(env, position=(0.0, 0.1, 0.00), planner="cartesian_push")


def run_task(env: UnisisBaseEnv) -> None:
    put_mug_in_microwave(env)
    close_microwave(env)


def main(*, show_viewer: bool = False, seed: int | None = None) -> None:
    scene_yaml_path = (REPO_ROOT / SCENE_YAML).resolve()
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
        print(scene_yaml_path)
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
    parser = argparse.ArgumentParser(
        description=(
            "Pick up the yellow-and-white mug, place it in the microwave, "
            "and close the door."
        )
    )
    parser.add_argument("-v", "--vis", action="store_true", help="Show Genesis viewer.")
    parser.add_argument("--seed", type=int, default=None, help="Genesis random seed.")
    args = parser.parse_args()
    main(show_viewer=args.vis, seed=args.seed)
