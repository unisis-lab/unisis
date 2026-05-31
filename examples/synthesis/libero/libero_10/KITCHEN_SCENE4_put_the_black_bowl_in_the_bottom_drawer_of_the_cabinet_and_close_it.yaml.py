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
    move_to_contact,
    open_gripper,
)

CABINET_NAME = "white_cabinet_1"
BOTTOM_DRAWER_LINK_NAME = "cabinet_bottom"
BOWL_NAME = "akita_black_bowl_1"


def pull_bottom_drawer_open(env: UnisisBaseEnv) -> None:
    # TODO: Replace this with a drawer articulation primitive that controls
    # white_cabinet_1.bottom_level directly.
    grasp_object_link(env, CABINET_NAME, BOTTOM_DRAWER_LINK_NAME)
    close_gripper(env)
    move_relative_pose(
        env, position=(0.0, -0.16, 0.0), grasped_object_name=CABINET_NAME
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def put_bowl_in_bottom_drawer(env: UnisisBaseEnv) -> None:
    grasp_object(env, BOWL_NAME)
    close_gripper(env)
    # TODO: move_to_contact is a poor fit for placing into drawer regions.
    # Replace this with a dedicated "put into container/region" primitive.
    move_to_contact(
        env,
        grasped_object_name=BOWL_NAME,
        target_object_name=CABINET_NAME,
        target_link_name=BOTTOM_DRAWER_LINK_NAME,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def push_bottom_drawer_closed(env: UnisisBaseEnv) -> None:
    # TODO: Replace this with a drawer articulation primitive that closes the
    # bottom drawer to its joint limit.
    grasp_object_link(env, CABINET_NAME, BOTTOM_DRAWER_LINK_NAME)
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
        pull_bottom_drawer_open(env)
        put_bowl_in_bottom_drawer(env)
        push_bottom_drawer_closed(env)

        while True:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
