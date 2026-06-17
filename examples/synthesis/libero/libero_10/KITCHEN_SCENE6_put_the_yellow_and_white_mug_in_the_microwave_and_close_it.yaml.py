from __future__ import annotations

import argparse
from pathlib import Path

from examples.synthesis.libero.libero_common import print_libero_goal_evaluation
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
                        "local_aabb_center_offset": (0.0, 0.0, 0.01),
                        "local_aabb_approach_rotation_deg": 90.0,
                    },
                }
            },
        },
    )
    close_gripper(env, grasp_force=(-30, -30), bound_object=MUG_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.05), planner="cartesian_push")
    put_into_region(
        env,
        grasped_object_name=MUG_NAME,
        target_object_name=MICROWAVE_NAME,
        region="heating_region",
        placement_kwargs={
            "preplace_offset": 0.1,
            "approach_axis": "+y",
            "xy_offset": (-0.04, -0.013),
            "bottom_clearance": 0.01,
            "object_orientation": {
                "object_axis": "+x",
                "target_axis": "-y",
            },
            # "debug_set_object_goal_pose": True,
        },
    )
    open_gripper(env, bound_object=MUG_NAME)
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
    # move_relative_pose(env, position=(0.0, -0.1, 0.1), planner="cartesian_push")


def main(show_viewer: bool = False) -> None:
    scene_yaml = "examples/synthesis/scene_yaml/libero/libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it.yaml"

    scene_yaml_path = Path(scene_yaml).expanduser().resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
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
        microwave = env.require_entity("microwave_1")
        print(microwave.get_dof_positions())
        put_mug_in_microwave(env)
        print(microwave.get_dof_positions())
        close_microwave(env)
        print(microwave.get_dof_positions())
        env.step(1000)
        print_libero_goal_evaluation(env, scene_yaml_path)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Enable viewer.")
    args = parser.parse_args()
    main(show_viewer=args.vis)
