from __future__ import annotations

from typing import Any

import numpy as np

from ..base_env import UnisisBaseEnv
from ..debug_utils import update_grasp_debug_frames
from ..grasp import (
    CenterUpGraspEngine,
    OBBGraspEngine,
    SurfaceSamplingGraspEngine,
    WorldCenterUpGraspEngine,
)
from ..grasp.base import BaseGraspEngine, GraspEngine
from ..grasp.geometry import euler_deg_to_quat_wxyz, extract_entity_trimesh, to_numpy
from ..grasp.models import GraspContext
from .common import (
    candidate_to_finger_joint,
    execute_joint_path,
    grasp_center_to_hand_pose,
    not_implemented,
    sync_candidates_to_world,
)


def move_to_pose(
    env: UnisisBaseEnv,
    position: Any | None = None,
    orientation: Any | None = None,
    grasped_object_name: str | None = None,
) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    ee_link = robot_adapter.get_ee_link()
    current_pos = to_numpy(ee_link.get_pos()).reshape(-1)
    current_quat = to_numpy(ee_link.get_quat()).reshape(-1)
    target_pos = (
        current_pos.copy() if position is None else to_numpy(position).reshape(-1)
    )
    if orientation is None:
        target_quat = current_quat.copy()
        target_euler_deg = None
    else:
        target_euler_deg = to_numpy(orientation).reshape(-1)
        target_quat = euler_deg_to_quat_wxyz(target_euler_deg)
    if target_pos.shape != (3,):
        raise ValueError("move_to_pose expects position to have shape (3,).")
    if target_quat.shape != (4,):
        raise ValueError(
            "move_to_pose expects orientation to be Euler XYZ angles with shape (3,) in degrees."
        )

    update_grasp_debug_frames(
        env,
        robot_target_pos=target_pos,
        robot_target_quat=target_quat,
    )
    env.step()

    current_qpos = to_numpy(robot_adapter.get_backend_robot().get_qpos()).reshape(-1)
    open_width = float(current_qpos[-1]) if current_qpos.size >= 2 else 0.0
    attached_entity = None
    if grasped_object_name is not None:
        grasped_object = env.require_entity(grasped_object_name)
        attached_entity = env.resolve_backend_entity(grasped_object)
    path = robot_adapter.plan_to_pose(
        target_pos=target_pos,
        target_quat=target_quat,
        open_width=open_width,
        attached_entity=attached_entity,
    )
    # env.step(1)
    execute_joint_path(env, path)
    env.step(50)

    return {
        "path": path,
        "path_length": len(path),
        "grasped_object_name": grasped_object_name,
        "target_pos": target_pos,
        "target_quat": target_quat,
        "target_euler_deg": target_euler_deg,
        "open_width": open_width,
    }


def grasp_object(env: UnisisBaseEnv, name: str) -> Any:
    robot_adapter = env.require_robot_adapter()
    target_object = env.require_entity(name)
    target_backend = env.resolve_backend_entity(target_object)
    scene = env.sim.get_scene()
    if scene is None:
        raise RuntimeError("Scene is not available. Call env.create_scene() first.")

    end_effector = robot_adapter.get_ee_link()
    if end_effector is None:
        raise ValueError(
            f"End-effector link '{robot_adapter.get_ee_link_name()}' not found."
        )

    hand_to_grasp_center_local = robot_adapter.get_hand_to_grasp_center_local()
    gripper_open_width = robot_adapter.get_default_open_width()
    grasp_budget = robot_adapter.get_grasp_budget()
    target_pos = to_numpy(target_backend.get_pos()).reshape(-1)
    target_quat = to_numpy(target_backend.get_quat()).reshape(-1)

    object_mesh_local = extract_entity_trimesh(target_backend, prefer_visual=True)
    engines: list[BaseGraspEngine] = [
        # OBBGraspEngine(),
        # SurfaceSamplingGraspEngine(),
        # CenterUpGraspEngine(),
        WorldCenterUpGraspEngine(),
    ]
    grasp_engine = GraspEngine(engines)
    use_world_frame = any(
        isinstance(engine, WorldCenterUpGraspEngine) for engine in engines
    )
    candidates = grasp_engine.run(
        object_mesh_local,
        GraspContext(
            budget=grasp_budget,
            object_pos=target_pos if use_world_frame else np.zeros(3, dtype=np.float64),
            object_quat_wxyz=target_quat
            if use_world_frame
            else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            pregrasp_offset=0.08,
            obb_surface_offset=0.012,
            surface_sample_count=200,
            surface_candidate_count=64,
            surface_fixed_width=0.055,
            random_seed=0,
        ),
    )
    if not candidates:
        raise RuntimeError(f"No grasp candidates generated for '{name}'.")

    world_candidates = sync_candidates_to_world(candidates, target_backend)
    candidate = world_candidates[0]
    hand_grasp_pos, hand_grasp_quat = grasp_center_to_hand_pose(
        candidate.pos,
        candidate.rot,
        hand_to_grasp_center_local,
    )
    hand_pregrasp_pos, hand_pregrasp_quat = grasp_center_to_hand_pose(
        candidate.pregrasp_pos,
        candidate.rot,
        hand_to_grasp_center_local,
    )
    update_grasp_debug_frames(
        env,
        grasp_pos=candidate.pos,
        grasp_quat=candidate.rot,
        pregrasp_pos=candidate.pregrasp_pos,
        pregrasp_quat=candidate.rot,
        robot_target_pos=hand_pregrasp_pos,
        robot_target_quat=hand_pregrasp_quat,
    )
    env.step()
    grasp_width = candidate_to_finger_joint(candidate.width)
    open_width = max(gripper_open_width, grasp_width)

    robot_adapter.open_gripper(open_width)
    pregrasp_path = robot_adapter.plan_to_pose(
        target_pos=hand_pregrasp_pos,
        target_quat=hand_pregrasp_quat,
        open_width=open_width,
    )
    execute_joint_path(env, pregrasp_path)
    env.step(50)
    grasp_path = robot_adapter.cartesian_push_to_pose(
        target_pos=hand_grasp_pos,
        target_quat=hand_grasp_quat,
        open_width=open_width,
    )
    update_grasp_debug_frames(
        env,
        grasp_pos=candidate.pos,
        grasp_quat=candidate.rot,
        pregrasp_pos=candidate.pregrasp_pos,
        pregrasp_quat=candidate.rot,
        robot_target_pos=hand_grasp_pos,
        robot_target_quat=hand_grasp_quat,
    )
    execute_joint_path(
        env,
        grasp_path,
    )
    env.step(50)

    return {
        "candidate": candidate,
        "pregrasp_path": pregrasp_path,
        "grasp_path": grasp_path,
        "pregrasp_pos": hand_pregrasp_pos,
        "pregrasp_quat": hand_pregrasp_quat,
        "grasp_pos": hand_grasp_pos,
        "grasp_quat": hand_grasp_quat,
        "gripper_width": open_width,
    }


def grasp_object_link(env: UnisisBaseEnv, object_name: str, link_name: str) -> Any:
    not_implemented("grasp_object_link")


def open_gripper(env: UnisisBaseEnv) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    target_width = robot_adapter.get_default_open_width()
    robot_adapter.open_gripper(target_width)
    env.step(80)
    return {"open_width": target_width}


def close_gripper(env: UnisisBaseEnv) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    robot_adapter.close_gripper()
    env.step(100)
    return {"open_width": 0.0}
