from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    approach_articulation,
    close_gripper,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_into_region,
)
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_90/KITCHEN_SCENE10_put_the_chocolate_pudding_in_the_top_drawer_of_the_cabinet_and_close_it.yaml"
CAMERA_POS = (2.0, 0.0, 2.5)
CAMERA_LOOKAT = (0.0, 0.0, 0.8)
CAMERA_FOV = 40
PRE_TASK_SETTLE_STEPS = 200
ACTION_1_OBJECT_NAME = "chocolate_pudding_1"
ACTION_1_TARGET_OBJECT_NAME = "wooden_cabinet_1"
ACTION_1_TARGET_REGION = "top_region"
ACTION_1_TARGET_LINK_NAME = "cabinet_top"
ACTION_2_TARGET_OBJECT_NAME = "wooden_cabinet_1"
ACTION_2_TARGET_REGION = "top_region"


def run_task(env: UnisisBaseEnv) -> None:
    put_object_into_region(
        env,
        object_name=ACTION_1_OBJECT_NAME,
        target_object_name=ACTION_1_TARGET_OBJECT_NAME,
        region=ACTION_1_TARGET_REGION,
        target_link_name=ACTION_1_TARGET_LINK_NAME,
    )
    close_drawer_or_door(
        env,
        target_object_name=ACTION_2_TARGET_OBJECT_NAME,
        region=ACTION_2_TARGET_REGION,
    )


_GENERIC_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "world_center_up": {
            "init": {},
            "context": {
                "world_top_inset": 0.02,
                "closing_axis": "world_x",
            },
        }
    },
}
_BOWL_GRASP_KWARGS = {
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
                "local_aabb_surface_offset": -0.006,
                "local_aabb_center_offset": (-0.05, 0.0, 0.0),
                "local_aabb_approach_rotation_deg": 90.0,
            },
        }
    },
}
_MUG_GRASP_KWARGS = {
    "num_waypoints": 150,
    "grasp_context": {
        "pregrasp_offset": 0.02,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "+x",
                "local_aabb_surface_offset": -0.0,
                "local_aabb_center_offset": (0.0, 0.0, 0.01),
                "local_aabb_approach_rotation_deg": 90.0,
            },
        }
    },
}
_MOKA_POT_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.01,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_surface_offset": -0.012,
                "local_aabb_direction": "+z",
                "local_aabb_center_offset": (0, 0.05, 0),
            },
        }
    },
}
_DEFAULT_PLACEMENT_KWARGS = {
    "preplace_offset": 0.1,
    "clearance": 0.005,
    "bottom_clearance": 0.01,
    "settle_steps": 80,
}
_CONTAINER_PLACEMENT_KWARGS = {
    **_DEFAULT_PLACEMENT_KWARGS,
    "bottom_clearance": 0.15,
}


def put_object_into_region(
    env: UnisisBaseEnv,
    *,
    object_name: str,
    target_object_name: str,
    region: str | None,
    target_link_name: str | None,
) -> None:
    pick_object(env, object_name)
    put_into_region(
        env,
        grasped_object_name=object_name,
        target_object_name=target_object_name,
        region=None if target_link_name else region,
        target_link_name=target_link_name,
        placement_kwargs=placement_kwargs_for("In", target_object_name, region),
    )
    open_gripper(env, bound_object=object_name)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def pick_object(env: UnisisBaseEnv, object_name: str) -> None:
    grasp_object(env, object_name, grasp_kwargs=grasp_kwargs_for(object_name))
    close_gripper(env, bound_object=object_name)
    move_relative_pose(env, position=(0.0, 0.0, 0.05), planner="cartesian_push")


def placement_kwargs_for(
    predicate_name: str,
    target_object_name: str,
    region: str | None,
) -> dict[str, Any]:
    if predicate_name == "In":
        if region == "contain_region":
            return _CONTAINER_PLACEMENT_KWARGS
        return _DEFAULT_PLACEMENT_KWARGS
    if target_object_name == "flat_stove_1" and region == "cook_region":
        return {"preplace_offset": 0.1}
    return _DEFAULT_PLACEMENT_KWARGS


def grasp_kwargs_for(object_name: str) -> dict[str, Any]:
    if "akita_black_bowl" in object_name or "white_bowl" in object_name:
        return _BOWL_GRASP_KWARGS
    if "mug" in object_name:
        return _MUG_GRASP_KWARGS
    if "moka_pot" in object_name:
        return _MOKA_POT_GRASP_KWARGS
    return _GENERIC_GRASP_KWARGS


_DRAWER_LINK_BY_REGION = {
    "top_region": "cabinet_top",
    "middle_region": "cabinet_middle",
    "bottom_region": "cabinet_bottom",
}
_DRAWER_JOINT_BY_REGION = {
    "top_region": "top_level",
    "middle_region": "middle_level",
    "bottom_region": "bottom_level",
}
_DRAWER_OPEN_QPOS = -0.14
_DRAWER_CLOSED_QPOS = 0.0
_DRAWER_MOTION_STEPS = 24
_DRAWER_HAND_STEP = 0.006


def close_drawer_or_door(
    env: UnisisBaseEnv,
    *,
    target_object_name: str,
    region: str | None,
) -> None:
    execute_articulated_open_close(
        env,
        target_object_name=target_object_name,
        region=region,
        open_articulation=False,
    )


def execute_articulated_open_close(
    env: UnisisBaseEnv,
    *,
    target_object_name: str,
    region: str | None,
    open_articulation: bool,
) -> None:
    link_name = drawer_link_for_region(target_object_name, region)
    if link_name is None:
        raise ValueError(
            f"Could not resolve drawer link for {target_object_name}_{region}."
        )

    open_gripper(env)
    approach_articulation(
        env,
        target_object_name,
        link=link_name,
        articulation_kwargs=drawer_approach_kwargs(open_drawer=open_articulation),
    )
    drive_drawer_joint(env, target_object_name, region, open_drawer=open_articulation)


def drawer_link_for_region(target_object_name: str, region: str | None) -> str | None:
    if region is None:
        return None
    if "cabinet" not in target_object_name:
        return None
    return _DRAWER_LINK_BY_REGION.get(region)


def drive_drawer_joint(
    env: UnisisBaseEnv,
    target_object_name: str,
    region: str | None,
    *,
    open_drawer: bool,
) -> None:
    joint_name = drawer_joint_for_region(target_object_name, region)
    if joint_name is None:
        raise ValueError(
            f"Could not resolve drawer joint for {target_object_name}_{region}."
        )

    drawer = env.entities_by_name[target_object_name]
    backend = drawer._backend_entity
    if backend is None:
        raise ValueError(f"Drawer entity is not built: {target_object_name}")

    joint = backend.get_joint(name=joint_name)
    dof_idx = int(joint.dofs_idx_local[0])
    target_qpos = _DRAWER_OPEN_QPOS if open_drawer else _DRAWER_CLOSED_QPOS
    current_qpos = float(backend.get_qpos()[joint.qs_idx_local[0]])
    hand_delta = drawer_hand_delta(open_drawer=open_drawer)
    for qpos in drawer_motion_targets(
        current_qpos=current_qpos, target_qpos=target_qpos
    ):
        drawer.set_dofs_position([qpos], [dof_idx])
        drawer.control_joint_positions([qpos], [dof_idx])
        move_relative_pose(env, position=hand_delta, planner="cartesian_push")
    open_gripper(env)
    retreat_y = -0.06 if open_drawer else 0.06
    move_relative_pose(env, position=(0.0, retreat_y, 0.06), planner="cartesian_push")


def drawer_motion_targets(
    *,
    current_qpos: float,
    target_qpos: float,
    steps: int = _DRAWER_MOTION_STEPS,
) -> list[float]:
    if steps <= 1 or abs(current_qpos - target_qpos) < 1e-8:
        return [target_qpos]
    return [
        float(value) for value in np.linspace(current_qpos, target_qpos, steps + 1)[1:]
    ]


def drawer_hand_delta(*, open_drawer: bool) -> tuple[float, float, float]:
    direction = -1.0 if open_drawer else 1.0
    return (0.0, direction * _DRAWER_HAND_STEP, 0.0)


def drawer_joint_for_region(target_object_name: str, region: str | None) -> str | None:
    if region is None:
        return None
    if "cabinet" not in target_object_name:
        return None
    return _DRAWER_JOINT_BY_REGION.get(region)


def drawer_approach_kwargs(*, open_drawer: bool) -> dict[str, Any]:
    direction = (0.0, 1.0, 0.0) if open_drawer else (0.0, -1.0, 0.0)
    return {
        "articulation_engine": {
            "push": {
                "init": {},
                "context": {
                    "direction": direction,
                    "frame": "world",
                    "offset": 0.10,
                    "approach_direction": (0.0, direction[1], -1.0),
                    "closing_axis": (1.0, 0.0, 0.0),
                    "closing_axis_frame": "world",
                    "step_size": 0.002,
                },
            },
        },
    }


def main(show_viewer: bool = False, seed: int | None = None) -> None:
    scene_yaml_path = Path(SCENE_YAML).expanduser().resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": seed} if seed is not None else {},
            show_viewer=show_viewer,
            enable_unity_sync=False,
            auto_add_ground=False,
            recording_camera_pos=CAMERA_POS,
            recording_camera_lookat=CAMERA_LOOKAT,
            recording_camera_fov=CAMERA_FOV,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        if PRE_TASK_SETTLE_STEPS > 0:
            env.step(PRE_TASK_SETTLE_STEPS)
        run_task(env)
        env.step(10)
        print_libero_goal_evaluation(env, scene_yaml_path)
        if show_viewer:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Enable viewer.")
    parser.add_argument("--seed", type=int, default=None, help="Genesis random seed.")
    args = parser.parse_args()
    main(show_viewer=args.vis, seed=args.seed)
