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

STOVE_NAME = "flat_stove_1"
STOVE_SWITCH_LINK_NAME = "button"
STOVE_COOK_LINK_NAME = "burner"
MOKA_POT_1_NAME = "moka_pot_1"
MOKA_POT_2_NAME = "moka_pot_2"


def turn_on_the_stove(env: UnisisBaseEnv) -> None:
    # TODO: Replace this with a stove button articulation primitive that sets
    # flat_stove_1.button robustly and updates the burner visualization.
    grasp_object_link(env, STOVE_NAME, STOVE_SWITCH_LINK_NAME)
    close_gripper(env)
    for _ in range(6):
        move_relative_pose(env, orientation=(0.0, 0.0, 15.0))
    open_gripper(env)


def put_moka_pot_on_stove(env: UnisisBaseEnv, moka_pot_name: str) -> None:
    grasp_object(env, moka_pot_name)
    close_gripper(env)
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.08),
        grasped_object_name=moka_pot_name,
    )
    # TODO: This places both pots at the same cook-region target. Replace with
    # a placement primitive that supports per-object offsets on the burner.
    move_to_contact(
        env,
        grasped_object_name=moka_pot_name,
        target_object_name=STOVE_NAME,
        target_link_name=STOVE_COOK_LINK_NAME,
        target_shape_engine={"z_aligned": {"feature_point": "top"}},
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def main() -> None:
    scene_yaml = "examples/synthesis/scene_yaml/libero/libero_10/KITCHEN_SCENE8_put_both_moka_pots_on_the_stove.yaml"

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
        turn_on_the_stove(env)
        put_moka_pot_on_stove(env, MOKA_POT_1_NAME)
        put_moka_pot_on_stove(env, MOKA_POT_2_NAME)

        while True:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
