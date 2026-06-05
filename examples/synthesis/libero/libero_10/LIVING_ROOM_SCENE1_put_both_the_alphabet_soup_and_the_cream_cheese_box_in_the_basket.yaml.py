from __future__ import annotations

from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)

ALPHABET_SOUP_NAME = "alphabet_soup_1"
CREAM_CHEESE_NAME = "cream_cheese_1"
BASKET_NAME = "basket_1"


def put_object_in_basket(env: UnisisBaseEnv, object_name: str) -> None:
    grasp_object(
        env,
        object_name,
        grasp_kwargs={
            "grasp_engine": {
                "local_aabb": {
                    "init": {},
                    "context": {
                        "local_aabb_direction": "+z",
                        "local_aabb_surface_offset": -0.005,
                    },
                }
            }
        },
    )
    close_gripper(env)
    # TODO: move_to_contact is not suitable for this basket placement task.
    # Replace this with a dedicated "put into container" primitive.
    move_to_contact(
        env,
        grasped_object_name=object_name,
        target_object_name=BASKET_NAME,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def main() -> None:
    scene_yaml = "examples/synthesis/scene_yaml/libero/libero_10/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket.yaml"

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
        put_object_in_basket(env, ALPHABET_SOUP_NAME)
        put_object_in_basket(env, CREAM_CHEESE_NAME)

        while True:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
