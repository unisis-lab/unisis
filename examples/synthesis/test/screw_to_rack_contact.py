from __future__ import annotations

"""Test the contact API by inserting a screw into a screw rack scene."""

import argparse
from pathlib import Path

from examples.synthesis.scene_yaml.minimal_franka_yaml_env import MinimalFrankaYamlEnv
from unisis.synthesis.utils import (
    close_gripper,
    grasp_object,
    has_collision,
    is_in_contact,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)


def _default_scene_yaml() -> Path:
    return Path(__file__).resolve().parents[1] / "scene_yaml" / "franka_screw.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test screw-to-rack contact using the synthesis contact API."
    )
    parser.add_argument(
        "--scene-yaml",
        type=str,
        default=str(_default_scene_yaml()),
        help="Path to the scene YAML file.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Genesis viewer.",
    )
    parser.add_argument(
        "--genesis-log-level",
        default="warning",
        choices=["debug", "info", "warning", "error", "critical", "none"],
        help="Genesis logging level. Use 'none' to disable Genesis logs.",
    )
    args = parser.parse_args()

    genesis_logging_level = (
        None if args.genesis_log_level == "none" else args.genesis_log_level
    )

    env = MinimalFrankaYamlEnv(
        scene_yaml_path=args.scene_yaml,
        show_viewer=not args.headless,
        genesis_logging_level=genesis_logging_level,
    )
    try:
        env.load_scene_from_yaml(
            env.scene_yaml_path,
            project_root=str(env.scene_yaml_path.parents[2]),
            auto_build=True,
        )
        # env.start_recording()
        env.step(200)
        grasp_object(
            env,
            "screw",
            grasp_kwargs={
                "grasp_engine": {
                    "world_center_up": {},
                },
                "world_top_inset": 0.0,
            },
        )
        close_gripper(env)
        move_relative_pose(
            env,
            grasped_object_name="screw",
            position=(0, 0, 0.1),
        )
        res = move_to_contact(
            env,
            grasped_object_name="screw",
            target_object_name="rack",
            contact_mode="axis_to_hole",
            target_shape_engine={"screw_rack_hole": {"hole_index": 2}},
            max_approach_distance=0.08,
            contact_kwargs={"contact_end": "down"},
            # debug_set_object_contact_pose=True,
        )
        # print(
        #     "precontact hand target before refine:",
        #     res["precontact_result"]["target_pos"],
        # )
        # print(
        #     "precontact hand target after refine:",
        #     res["precontact_refine_result"]["target_pos"],
        # )
        # print("tube-rack contact detected:", is_in_contact(env, "screw", "rack"))
        # print("tube collision detected:", has_collision(env, "screw"))
        open_gripper(env)
        move_relative_pose(
            env,
            grasped_object_name="screw",
            position=(0, 0, 0.1),
        )
        # env.stop_recording("output/screw_to_rack_contact.mp4")
        env.step(1000)
        while True:
            env.step()
    finally:
        env.close()


if __name__ == "__main__":
    main()
