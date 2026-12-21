from __future__ import annotations

from typing import Any

import numpy as np

from ...debug import update_grasp_debug_frames
from ...engines.grasp.geometry import (
    euler_deg_to_quat_wxyz,
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
    to_numpy,
)
from ...env.base_env import UnisisBaseEnv
from ..control import execute_joint_path

__all__ = ["move_relative_pose", "move_to_pose"]


def move_to_pose(
    env: UnisisBaseEnv,
    position: Any | None = None,
    orientation: Any | None = None,
    grasped_object_name: str | None = None,
) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    current_pos, current_quat = robot_adapter.get_ee_pose()
    target_pos = (
        current_pos.copy() if position is None else to_numpy(position).reshape(-1)
    )
    if orientation is None:
        target_quat = current_quat.copy()
        target_euler_deg = None
    else:
        orientation_arr = to_numpy(orientation).reshape(-1)
        if orientation_arr.shape == (3,):
            target_euler_deg = orientation_arr
            target_quat = euler_deg_to_quat_wxyz(target_euler_deg)
        elif orientation_arr.shape == (4,):
            target_euler_deg = None
            target_quat = orientation_arr
        else:
            raise ValueError(
                "move_to_pose expects orientation to have shape (3,) for Euler XYZ degrees or (4,) for a WXYZ quaternion."
            )
    if target_pos.shape != (3,):
        raise ValueError("move_to_pose expects position to have shape (3,).")
    if target_quat.shape != (4,):
        raise ValueError("move_to_pose expects a target quaternion with shape (4,).")

    update_grasp_debug_frames(
        env,
        robot_target_pos=target_pos,
        robot_target_quat=target_quat,
    )
    env.step()

    attached_entity = None
    if grasped_object_name is not None:
        grasped_object = env.require_entity(grasped_object_name)
        attached_entity = env.resolve_backend_entity(grasped_object)
    path = robot_adapter.plan_to_pose(
        target_pos=target_pos,
        target_quat=target_quat,
        open_width=0.0,
        attached_entity=attached_entity,
    )
    # env.step(1)
    execute_joint_path(env, path)

    return {
        "path": path,
        "path_length": len(path),
        "grasped_object_name": grasped_object_name,
        "target_pos": target_pos,
        "target_quat": target_quat,
        "target_euler_deg": target_euler_deg,
        "gripper_state": "unchanged",
    }


def move_relative_pose(
    env: UnisisBaseEnv,
    position: Any | None = None,
    orientation: Any | None = None,
    *,
    frame: str = "world",
    planner: str = "cartesian_push",
    grasped_object_name: str | None = None,
    cartesian_step_size: float = 0.002,
    num_waypoints: int = 100,
    final_hold_ms: float | None = None,
) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    current_pos, current_quat = robot_adapter.get_ee_pose()
    current_rot = quat_to_rotmat_wxyz(current_quat)

    frame = frame.lower()
    if frame not in {"world", "hand"}:
        raise ValueError("move_relative_pose expects frame to be 'world' or 'hand'.")

    planner = planner.lower()
    if planner not in {"cartesian_push", "plan"}:
        raise ValueError(
            "move_relative_pose expects planner to be 'cartesian_push' or 'plan'."
        )

    delta_pos = (
        np.zeros(3, dtype=np.float64)
        if position is None
        else to_numpy(position).reshape(-1)
    )
    if delta_pos.shape != (3,):
        raise ValueError("move_relative_pose expects position to have shape (3,).")

    if orientation is None:
        delta_rot = np.eye(3, dtype=np.float64)
        delta_orientation = None
    else:
        delta_orientation = to_numpy(orientation).reshape(-1)
        if delta_orientation.shape == (3,):
            delta_rot = quat_to_rotmat_wxyz(euler_deg_to_quat_wxyz(delta_orientation))
        elif delta_orientation.shape == (4,):
            delta_rot = quat_to_rotmat_wxyz(delta_orientation)
        else:
            raise ValueError(
                "move_relative_pose expects orientation to have shape (3,) for Euler XYZ degrees or (4,) for a WXYZ quaternion."
            )

    if frame == "world":
        target_pos = current_pos + delta_pos
        target_rot = delta_rot @ current_rot
    else:
        target_pos = current_pos + current_rot @ delta_pos
        target_rot = current_rot @ delta_rot
    target_quat = rotmat_to_quat_wxyz(target_rot)

    update_grasp_debug_frames(
        env,
        robot_target_pos=target_pos,
        robot_target_quat=target_quat,
    )
    env.step()

    attached_entity = None
    if grasped_object_name is not None:
        grasped_object = env.require_entity(grasped_object_name)
        attached_entity = env.resolve_backend_entity(grasped_object)

    if planner == "cartesian_push":
        path = robot_adapter.cartesian_push_to_pose(
            target_pos=target_pos,
            target_quat=target_quat,
            open_width=0.0,
            step_size=float(cartesian_step_size),
        )
        control_mode = "position_velocity"
    else:
        path = robot_adapter.plan_to_pose(
            target_pos=target_pos,
            target_quat=target_quat,
            open_width=0.0,
            attached_entity=attached_entity,
            num_waypoints=int(num_waypoints),
        )
        control_mode = "position"

    hold_ms = (
        env.config.joint_path_final_hold_ms if final_hold_ms is None else final_hold_ms
    )
    execute_joint_path(
        env,
        path,
        final_hold_ms=float(hold_ms),
        control_mode=control_mode,
    )

    return {
        "path": path,
        "path_length": len(path),
        "frame": frame,
        "planner": planner,
        "grasped_object_name": grasped_object_name,
        "delta_pos": delta_pos,
        "delta_orientation": delta_orientation,
        "target_pos": target_pos,
        "target_quat": target_quat,
        "gripper_state": "unchanged",
    }
