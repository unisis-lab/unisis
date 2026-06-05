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

BOOK_NAME = "black_book_1"
CADDY_NAME = "desk_caddy_1"


def put_book_in_back_compartment(env: UnisisBaseEnv) -> None:
    grasp_object(
        env,
        BOOK_NAME,
        grasp_kwargs={
            "grasp_engine": {
                "local_aabb": {
                    "init": {},
                    "context": {"local_aabb_direction": "+z"},
                }
            }
        },
    )
    close_gripper(env)
    # TODO: move_to_contact cannot target desk_caddy_1_back_contain_region.
    # Replace this with a dedicated compartment placement primitive.
    move_to_contact(
        env,
        grasped_object_name=BOOK_NAME,
        target_object_name=CADDY_NAME,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def main() -> None:
    scene_yaml = "examples/synthesis/scene_yaml/libero/libero_10/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy.yaml"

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
        put_book_in_back_compartment(env)

        while True:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
