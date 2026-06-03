from __future__ import annotations

"""Test the contact API by inserting a screw into a screw rack scene."""

import argparse
from pathlib import Path

from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    has_collision,
    is_in_contact,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)


def _default_scene_yaml() -> Path:
    return Path(__file__).resolve().parents[2] / "scene_yaml" / "franka_screw.yaml"


def insert_screw_to_rack(env: UnisisBaseEnv) -> dict[str, object]:
    grasp_object(
        env,
        "screw",
        grasp_kwargs={
            "grasp_engine": {
                "world_center_up": {
                    "init": {},
                    "context": {"world_top_inset": 0.001},
                },
            },
        },
    )
    close_gripper(env, grasp_force=(-0.4, -0.4))
    move_relative_pose(
        env,
        grasped_object_name="screw",
        position=(0, 0, 0.1),
    )
    result = move_to_contact(
        env,
        grasped_object_name="screw",
        target_object_name="rack",
        contact_mode="axis_to_hole",
        target_shape_engine={"screw_rack_hole": {"hole_index": 2}},
        max_approach_distance=0.04,
        ee_servo=3,
        contact_kwargs={
            "contact_end": "down",
        },
        # debug_set_object_contact_pose=True,
    )
    open_gripper(env)
    move_relative_pose(
        env,
        grasped_object_name="screw",
        position=(0, 0, 0.1),
    )
    env.step(300)
    return result


def move_screwdriver_to_screw(env: UnisisBaseEnv) -> dict[str, object]:
    grasp_object(
        env,
        "screw_driver",
        grasp_kwargs={
            "num_waypoints": 40,
            "grasp_engine": {
                "world_center_up": {
                    "init": {},
                    # "context": {"world_top_inset": 0.01},
                },
            },
        },
    )
    close_gripper(env, grasp_force=(-5, -5.5))
    move_relative_pose(
        env,
        grasped_object_name="screw",
        position=(0, 0, 0.05),
    )
    move_to_contact(
        env,
        grasped_object_name="screw_driver",
        target_object_name="screw",
        contact_mode="axis_to_hole",
        target_shape_engine={"z_aligned": {"feature_point": "bottom"}},
        max_approach_distance=0.12,
        ee_servo=3,
        contact_kwargs={
            "contact_end": "up",
            "precontact_offset": 0.12,
        },
        # debug_set_object_contact_pose=True,
    )
    return


def turn_screw_with_screwdriver(env: UnisisBaseEnv) -> None:
    for _ in range(200):
        move_relative_pose(
            env,
            grasped_object_name="screw_driver",
            position=(0, 0, 0),
            orientation=(0, 0, 5),
        )
        env.step()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test screw-to-rack contact using the synthesis contact API."
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Genesis viewer.",
    )
    args = parser.parse_args()

    scene_yaml_path = _default_scene_yaml().resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            backend="genesis",
            show_viewer=not args.headless,
            auto_add_ground=True,
        )
    )
    try:
        env.load_scene_from_yaml(
            scene_yaml_path,
            project_root=str(scene_yaml_path.parents[2]),
            auto_build=True,
        )
        # env.start_recording()
        env.step(100)
        # insert_screw_to_rack(env)
        # env.sim.save_checkpoint("output/screw_inserted.ckpt")
        # env.sim.load_checkpoint("output/screw_inserted.ckpt")
        move_screwdriver_to_screw(env)
        env.sim.save_checkpoint("output/screwdriver_engaged.ckpt")
        # env.sim.load_checkpoint("output/screwdriver_engaged.ckpt")
        # turn_screw_with_screwdriver(env)
        # env.stop_recording("output/screw_to_rack_contact.mp4")
        env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
