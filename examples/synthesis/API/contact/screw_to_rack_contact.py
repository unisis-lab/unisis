from __future__ import annotations

import numpy as np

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
    move_joint_relative_pose,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)

SCREW_COAXIAL_GUIDE_DOFS = (0, 1)
SCREW_COAXIAL_GUIDE_KP = (800.0, 800.0)
SCREW_COAXIAL_GUIDE_KV = (30.0, 30.0)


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
    close_gripper(env, grasp_force=(-10, -10.1))
    move_relative_pose(
        env,
        grasped_object_name="screw_driver",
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


def add_screw_coaxial_guide(
    env: UnisisBaseEnv,
    *,
    screw_name: str = "screw",
) -> dict[str, object]:
    screw = env.resolve_backend_entity(env.require_entity(screw_name))
    missing = [
        method_name
        for method_name in (
            "get_dofs_position",
            "set_dofs_kp",
            "set_dofs_kv",
            "control_dofs_position",
        )
        if not hasattr(screw, method_name)
    ]
    if missing:
        raise TypeError(
            f"{screw_name!r} backend entity does not support coaxial guide methods: "
            f"{missing}."
        )

    guide_target = screw.get_dofs_position(
        dofs_idx_local=SCREW_COAXIAL_GUIDE_DOFS,
    )
    screw.set_dofs_kp(
        SCREW_COAXIAL_GUIDE_KP,
        dofs_idx_local=SCREW_COAXIAL_GUIDE_DOFS,
    )
    screw.set_dofs_kv(
        SCREW_COAXIAL_GUIDE_KV,
        dofs_idx_local=SCREW_COAXIAL_GUIDE_DOFS,
    )
    screw.control_dofs_position(
        guide_target,
        dofs_idx_local=SCREW_COAXIAL_GUIDE_DOFS,
    )
    return {
        "screw": screw,
        "guide_dofs": SCREW_COAXIAL_GUIDE_DOFS,
        "guide_target": guide_target,
    }


def remove_screw_coaxial_guide(guide: dict[str, object]) -> None:
    screw = guide["screw"]
    guide_dofs = guide["guide_dofs"]
    zero_gains = tuple(0.0 for _ in guide_dofs)

    screw.set_dofs_kp(zero_gains, dofs_idx_local=guide_dofs)
    screw.set_dofs_kv(zero_gains, dofs_idx_local=guide_dofs)


def turn_screw_with_screwdriver(env: UnisisBaseEnv) -> None:
    guide = add_screw_coaxial_guide(env)
    try:
        for _ in range(10):
            move_to_contact(
                env,
                grasped_object_name="screw_driver",
                target_object_name="screw",
                contact_mode="axis_to_hole",
                target_shape_engine={"z_aligned": {"feature_point": "bottom"}},
                max_approach_distance=0.12,
                ee_servo=3,
                contact_kwargs={
                    "num_waypoints": 15,
                    "contact_end": "up",
                    "precontact_offset": 0.035,
                },
                # debug_set_object_contact_pose=True,
            )
            move_joint_relative_pose(
                env,
                {"joint7": np.deg2rad(60.0)},
                num_waypoints=40,
            )
            move_joint_relative_pose(
                env,
                {"joint7": np.deg2rad(-5.0)},
                num_waypoints=5,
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
                    "num_waypoints": 15,
                    "contact_end": "up",
                    "precontact_offset": 0.035,
                },
                # debug_set_object_contact_pose=True,
            )
            move_joint_relative_pose(
                env,
                {"joint7": np.deg2rad(-60.0)},
                num_waypoints=40,
            )
            move_joint_relative_pose(
                env,
                {"joint7": np.deg2rad(5.0)},
                num_waypoints=5,
            )
            env.step()
    finally:
        remove_screw_coaxial_guide(guide)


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
        env.step(10)
        # insert_screw_to_rack(env)
        # env.sim.save_checkpoint("output/screw_inserted.ckpt")
        # env.sim.load_checkpoint("output/screw_inserted.ckpt")
        # move_screwdriver_to_screw(env)
        # env.sim.save_checkpoint("output/screwdriver_engaged.ckpt")
        env.sim.load_checkpoint("output/screwdriver_engaged.ckpt")
        turn_screw_with_screwdriver(env)
        # env.stop_recording("output/screw_to_rack_contact.mp4")
        env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
