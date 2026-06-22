from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.synthesis.libero.libero_common import apply_unity_port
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
from unisis.synthesis.utils.robot_telemetry_ui import install_unity_robot_telemetry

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


def run_episode(env: UnisisBaseEnv, scene_yaml_path: Path) -> None:
    env.step(200)
    put_mug_in_microwave(env)
    close_microwave(env)
    env.step(1000)
    print_libero_goal_evaluation(env, scene_yaml_path)


def main(*, show_viewer: bool = False, port: int | None = None) -> None:
    scene_yaml_path = (REPO_ROOT / SCENE_YAML).resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=show_viewer,
            enable_unity_sync=True,
            auto_add_ground=False,
            recording_camera_pos=(2.0, 0.0, 2.5),
            recording_camera_lookat=(0.0, 0.0, 0.8),
            recording_camera_fov=40,
        )
    )
    apply_unity_port(env, port)

    try:
        print(scene_yaml_path)
        if port is not None:
            print(f"[microwave_mug] Unity sync port: {port}")
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        install_unity_robot_telemetry(env, log_prefix="microwave_mug")

        run_count = 0
        while True:
            run_count += 1
            print(f"[microwave_mug episode] start: {run_count}")
            run_episode(env, scene_yaml_path)
            print(f"[microwave_mug episode] done: {run_count}; resetting scene.")
            env.sim.reset_scene()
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
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Unity sync TCP port (default: from config.yaml).",
    )
    args = parser.parse_args()
    main(show_viewer=args.vis, port=args.port)
