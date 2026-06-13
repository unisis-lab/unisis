from __future__ import annotations

from pathlib import Path
from typing import Any

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_on_region,
)

WHITE_MUG_NAME = "porcelain_mug_1"
CHOCOLATE_PUDDING_NAME = "chocolate_pudding_1"
PLATE_NAME = "plate_1"
TABLE_NAME = "living_room_table"
PLATE_TOP_SITE_NAME = "top_site"

WHITE_MUG_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.08,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "+z",
                "local_aabb_surface_offset": -0.015,
                "local_aabb_center_offset": (-0.01, 0.045, 0.0),
            },
        }
    },
}

CHOCOLATE_PUDDING_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "world_center_up": {
            "init": {},
            "context": {
                "world_top_inset": 0.01,
                "closing_axis": "world_y",
            },
        }
    },
}

PLATE_PLACEMENT_KWARGS = {
    "preplace_offset": 0.12,
    "approach_axis": "-z",
    "clearance": 0.005,
    "settle_steps": 80,
}

TABLE_PLATE_RIGHT_PLACEMENT_KWARGS = {
    "preplace_offset": 0.12,
    "approach_axis": "-z",
    "clearance": 0.005,
    "settle_steps": 80,
    "xy_offset": (0.15, -0.1),
}


def put_object_on_region(
    env: UnisisBaseEnv,
    *,
    object_name: str,
    target_object_name: str,
    grasp_kwargs: dict[str, Any],
    placement_kwargs: dict[str, Any],
    region: str | None = None,
) -> None:
    grasp_object(env, object_name, grasp_kwargs=grasp_kwargs)
    close_gripper(env)
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.12),
        planner="cartesian_push",
        grasped_object_name=object_name,
    )
    put_on_region(
        env,
        grasped_object_name=object_name,
        target_object_name=target_object_name,
        region=region,
        placement_kwargs=placement_kwargs,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def put_white_mug_on_plate(env: UnisisBaseEnv) -> None:
    put_object_on_region(
        env,
        object_name=WHITE_MUG_NAME,
        target_object_name=PLATE_NAME,
        region=PLATE_TOP_SITE_NAME,
        grasp_kwargs=WHITE_MUG_GRASP_KWARGS,
        placement_kwargs=PLATE_PLACEMENT_KWARGS,
    )


def put_pudding_to_right_of_plate(env: UnisisBaseEnv) -> None:
    put_object_on_region(
        env,
        object_name=CHOCOLATE_PUDDING_NAME,
        target_object_name=TABLE_NAME,
        grasp_kwargs=CHOCOLATE_PUDDING_GRASP_KWARGS,
        placement_kwargs=TABLE_PLATE_RIGHT_PLACEMENT_KWARGS,
    )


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
        env.step(200)
        put_white_mug_on_plate(env)
        put_pudding_to_right_of_plate(env)

        env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
