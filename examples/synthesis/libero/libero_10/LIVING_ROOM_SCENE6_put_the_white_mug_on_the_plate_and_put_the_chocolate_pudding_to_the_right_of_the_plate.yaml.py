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

WHITE_MUG_NAME = "porcelain_mug_1"
CHOCOLATE_PUDDING_NAME = "chocolate_pudding_1"
PLATE_NAME = "plate_1"
TABLE_NAME = "living_room_table"


def put_object_on_plate(env: UnisisBaseEnv, object_name: str) -> None:
    grasp_object(env, object_name)
    close_gripper(env)
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.08),
        grasped_object_name=object_name,
    )
    move_to_contact(
        env,
        grasped_object_name=object_name,
        target_object_name=PLATE_NAME,
        target_shape_engine={"z_aligned": {"feature_point": "top"}},
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def put_pudding_to_right_of_plate(env: UnisisBaseEnv) -> None:
    grasp_object(env, CHOCOLATE_PUDDING_NAME)
    close_gripper(env)
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.08),
        grasped_object_name=CHOCOLATE_PUDDING_NAME,
    )
    # TODO: move_to_contact cannot target living_room_table_plate_right_region.
    # Replace this with a region-aware placement primitive.
    move_to_contact(
        env,
        grasped_object_name=CHOCOLATE_PUDDING_NAME,
        target_object_name=TABLE_NAME,
        target_shape_engine={"z_aligned": {"feature_point": "top"}},
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def main() -> None:
    scene_yaml = "examples/synthesis/scene_yaml/libero/libero_10/LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate.yaml"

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
        put_object_on_plate(env, WHITE_MUG_NAME)
        put_pudding_to_right_of_plate(env)

        while True:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
