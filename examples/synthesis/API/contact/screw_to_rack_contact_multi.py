from __future__ import annotations

"""Test the contact API by inserting a screw into a screw rack scene."""

import argparse
import random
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

NUM_RACK_HOLES = 5


def _default_scene_yaml() -> Path:
    return Path(__file__).resolve().parents[2] / "scene_yaml" / "franka_screw.yaml"


def _alternating_hole_ids(num_holes: int):
    for ordered_hole_id in range(num_holes):
        yield random.randrange(num_holes)
        yield ordered_hole_id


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
        env.step(200)
        while True:
            for hole_id in _alternating_hole_ids(NUM_RACK_HOLES):
                grasp_object(
                    env,
                    "screw",
                    grasp_kwargs={
                        "grasp_engine": {
                            "world_center_up": {
                                "init": {},
                                "context": {"world_top_inset": 0.0},
                            },
                        },
                    },
                )
                close_gripper(env)
                # TODO : 有的时候抓取太快了 没办法实现稳定抓取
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
                    target_shape_engine={"screw_rack_hole": {"hole_index": hole_id}},
                    max_approach_distance=0.04,
                    ee_servo=3,
                    contact_kwargs={
                        "contact_end": "down",
                    },
                    # debug_set_object_contact_pose=True,
                )
                env.step(100)
                open_gripper(env)
                move_relative_pose(
                    env,
                    grasped_object_name="screw",
                    position=(0, 0, 0.1),
                )
                env.step(100)
        # env.stop_recording("output/screw_to_rack_contact.mp4")
        env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
