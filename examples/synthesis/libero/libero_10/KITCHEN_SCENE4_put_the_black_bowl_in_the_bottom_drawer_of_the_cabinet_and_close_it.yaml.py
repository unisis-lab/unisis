from __future__ import annotations

from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    grasp_object_link,
    move_relative_pose,
    open_gripper,
    put_into_region,
)

CABINET_NAME = "white_cabinet_1"
BOTTOM_DRAWER_LINK_NAME = "cabinet_bottom"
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
                "local_aabb_center_offset": (-0.02, 0.0, 0.0),
                "local_aabb_approach_rotation_deg": 90.0,
            },
        }
    },
}
BOTTOM_DRAWER_HANDLE_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.06,
        "width_clearance": 0.01,
        "max_gripper_width": 0.08,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "-y",
                "local_aabb_surface_offset": 0.006,
            },
        }
    },
}


def put_bowl_in_bottom_drawer(env: UnisisBaseEnv) -> None:
    grasp_object(env, BOWL_NAME, grasp_kwargs=BOWL_GRASP_KWARGS)
    close_gripper(env, bound_object=BOWL_NAME)
    put_into_region(
        env,
        grasped_object_name=BOWL_NAME,
        target_object_name=CABINET_NAME,
        target_link_name=BOTTOM_DRAWER_LINK_NAME,
    )
    open_gripper(env, bound_object=BOWL_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def push_bottom_drawer_closed(env: UnisisBaseEnv) -> None:
    # TODO: Replace this with a drawer articulation primitive that closes the
    # bottom drawer to its joint limit.
    grasp_object_link(
        env,
        CABINET_NAME,
        BOTTOM_DRAWER_LINK_NAME,
        grasp_kwargs=BOTTOM_DRAWER_HANDLE_GRASP_KWARGS,
    )
    close_gripper(env)
    move_relative_pose(env, position=(0.0, 0.16, 0.0), grasped_object_name=CABINET_NAME)
    open_gripper(env)


def main() -> None:
    scene_yaml = "examples/synthesis/scene_yaml/libero/libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it.yaml"

    scene_yaml_path = Path(scene_yaml).expanduser().resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=True,
            auto_add_ground=False,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        env.step(200)
        put_bowl_in_bottom_drawer(env)
        push_bottom_drawer_closed(env)

        while True:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
