from __future__ import annotations

from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_into_region,
)

ALPHABET_SOUP_NAME = "alphabet_soup_1"
BASKET_NAME = "basket_1"
BASKET_CONTAIN_REGION = "contain_region"

ALPHABET_SOUP_GRASP_KWARGS = {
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
                "local_aabb_surface_offset": -0.015,
            },
        }
    },
}

BASKET_PLACEMENT_KWARGS = {
    "preplace_offset": 0.1,
    "approach_axis": "-z",
    "object_orientation": {
        "object_axis": "+z",
        "target_axis": "+region_z",
    },
    "clearance": 0.005,
    "bottom_clearance": 0.15,
    "settle_steps": 80,
}


def put_alphabet_soup_in_basket(env: UnisisBaseEnv) -> None:
    grasp_object(env, ALPHABET_SOUP_NAME, grasp_kwargs=ALPHABET_SOUP_GRASP_KWARGS)
    close_gripper(env, bound_object=ALPHABET_SOUP_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.2))
    put_into_region(
        env,
        grasped_object_name=ALPHABET_SOUP_NAME,
        target_object_name=BASKET_NAME,
        region=BASKET_CONTAIN_REGION,
        placement_kwargs=BASKET_PLACEMENT_KWARGS,
    )
    open_gripper(env, bound_object=ALPHABET_SOUP_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def main() -> None:
    scene_yaml = "examples/synthesis/scene_yaml/libero/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.yaml"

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
        env.step(200)
        put_alphabet_soup_in_basket(env)

        while True:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
