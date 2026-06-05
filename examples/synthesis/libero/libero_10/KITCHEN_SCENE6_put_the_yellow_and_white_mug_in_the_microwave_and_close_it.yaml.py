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

MICROWAVE_NAME = "microwave_1"
MICROWAVE_DOOR_LINK_NAME = "microdoorroot"
MUG_NAME = "white_yellow_mug_1"


def put_mug_in_microwave(env: UnisisBaseEnv) -> None:
    grasp_object(env, MUG_NAME)
    close_gripper(env)
    # TODO: move_to_contact cannot target the microwave heating_region site
    # directly. Replace this with a dedicated "put into container/region"
    # primitive once available.
    move_to_contact(
        env,
        grasped_object_name=MUG_NAME,
        target_object_name=MICROWAVE_NAME,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def close_microwave(env: UnisisBaseEnv) -> None:
    # TODO: Replace this with a hinge-door articulation primitive that closes
    # microwave_1.microjoint directly.
    grasp_object_link(env, MICROWAVE_NAME, MICROWAVE_DOOR_LINK_NAME)
    close_gripper(env)
    move_relative_pose(env, orientation=(0.0, 0.0, 60.0))
    open_gripper(env)


def main() -> None:
    scene_yaml = "examples/synthesis/scene_yaml/libero/libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it.yaml"

    scene_yaml_path = Path(scene_yaml).expanduser().resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=True,
            enable_unity_sync=False,
            auto_add_ground=False,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        put_mug_in_microwave(env)
        close_microwave(env)

        while True:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
