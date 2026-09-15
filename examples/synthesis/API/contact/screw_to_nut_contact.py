from __future__ import annotations

"""Test the contact API by inserting a Genesis bolt into a fixed Genesis nut."""

import argparse
import os
from pathlib import Path

import numpy as np

from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_joint_relative_pose,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)

SCREW_COAXIAL_GUIDE_DOFS = (
    0,
    1,
)
SCREW_COAXIAL_GUIDE_KP = (
    2000.0,
    2000.0,
)
SCREW_COAXIAL_GUIDE_KV = (
    80.0,
    80.0,
)

RECORDING_CAMERA_POS = (0.872551, 0.907282, 0.394113)
RECORDING_CAMERA_LOOKAT = (0.293901, 0.091741, 0.386541)
RECORDING_CAMERA_FOV = 40.0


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


def _default_scene_yaml() -> Path:
    return Path(__file__).resolve().parents[2] / "scene_yaml" / "franka_bolt_nut.yaml"


def _print_viewer_camera(env: UnisisBaseEnv) -> None:
    scene = env.sim.get_scene()
    viewer = getattr(scene, "viewer", None) if scene is not None else None
    if viewer is None or not getattr(viewer, "is_built", False):
        return
    fmt = lambda v: [round(float(x), 6) for x in v]
    print("\n# viewer camera (paste into scene YAML `camera:` block)")
    print("camera:")
    print(f"  camera_pos: {fmt(viewer.camera_pos)}")
    print(f"  camera_lookat: {fmt(viewer.camera_lookat)}")
    print(f"  camera_up: {fmt(viewer.camera_up)}")
    print(f"  camera_fov: {float(viewer.camera_fov)}")


def insert_screw_to_nut(env: UnisisBaseEnv) -> dict[str, object]:
    grasp_object(
        env,
        "screw",
        grasp_kwargs={
            "num_waypoints": 40,
            "grasp_engine": {
                "world_center_up": {
                    "init": {},
                    "context": {"world_top_inset": 0.001},
                },
            },
        },
    )
    close_gripper(env, grasp_force=(-4, -4))
    move_relative_pose(
        env,
        grasped_object_name="screw",
        position=(0, 0, 0.08),
    )
    result = move_to_contact(
        env,
        grasped_object_name="screw",
        target_object_name="nut",
        contact_mode="axis_to_hole",
        grasped_shape_engine={"z_aligned": {}},
        # target_shape_engine={"z_aligned": {"feature_point": "bottom"}},
        max_approach_distance=0.08,
        ee_servo=3,
        contact_kwargs={
            "contact_end": "up",
            "precontact_offset": 0.06,
            "approach_step_size": 0.0005,
        },
        # debug_set_object_contact_pose=True,
    )
    open_gripper(env)
    return result


def drive_screw_with_torque(
    env: UnisisBaseEnv,
    *,
    torque: float = 4,
    axial_force: float = 0,
    horizon: int = 700,
) -> None:
    screw = env.resolve_backend_entity(env.require_entity("screw"))
    nut = env.resolve_backend_entity(env.require_entity("nut"))
    # screw.set_quat((0.0, 1.0, 0.0, 0.0), zero_velocity=True)
    print(nut.get_pos())

    # screw.set_quat((0.0, 0.0, 0.0, 0.0), zero_velocity=True)
    screw.set_pos([nut.get_pos()[0], nut.get_pos()[1], nut.get_pos()[2] + 0.033])


def turn_screw_with_gripper(env: UnisisBaseEnv) -> None:
    guide = add_screw_coaxial_guide(env)
    try:
        grasp_object(
            env,
            "screw",
            grasp_kwargs={
                "num_waypoints": 4,
                "grasp_context": {
                    "pregrasp_offset": 0.0,
                },
                "grasp_engine": {
                    "world_center_up": {
                        "init": {},
                        "context": {"world_top_inset": 0.001},
                    },
                },
            },
        )
        move_joint_relative_pose(
            env,
            {"joint7": np.deg2rad(-90.0)},
            num_waypoints=10,
        )
        for _ in range(7):
            close_gripper(
                env,
                pre_force_steps=100,
                post_force_steps=20,
                grasp_force=(-10, -10),
                bound_object="screw",
            )
            move_joint_relative_pose(
                env,
                {"joint7": np.deg2rad(180.0)},
                num_waypoints=40,
            )
            open_gripper(env, bound_object="screw")
            move_joint_relative_pose(
                env,
                {"joint7": np.deg2rad(-180.0)},
                num_waypoints=15,
            )
            move_relative_pose(
                env,
                position=(0, 0, -0.0015),
            )
    finally:
        remove_screw_coaxial_guide(guide)

    move_relative_pose(
        env,
        position=(0, 0, 0.05),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Insert a Genesis bolt into a fixed Genesis nut and drive it with a screwdriver."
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
            recording_camera_pos=RECORDING_CAMERA_POS,
            recording_camera_lookat=RECORDING_CAMERA_LOOKAT,
            recording_camera_fov=RECORDING_CAMERA_FOV,
        )
    )
    try:
        env.load_scene_from_yaml(
            scene_yaml_path,
            project_root=str(scene_yaml_path.parents[2]),
            auto_build=True,
            create_recording_camera=True,
        )
        env.start_recording()
        env.step(200)
        insert_screw_to_nut(env)
        env.sim.save_checkpoint("output/screw_nut_inserted.ckpt")
        env.sim.load_checkpoint("output/screw_nut_inserted.ckpt")
        env.step(200)
        drive_screw_with_torque(env)
        turn_screw_with_gripper(env)
        env.stop_recording("output/turn_screw.mp4")
        env.step(1000)
    finally:
        if not args.headless:
            _print_viewer_camera(env)
        env.close()


if __name__ == "__main__":
    main()
