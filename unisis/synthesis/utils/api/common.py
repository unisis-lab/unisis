from __future__ import annotations

from typing import Any

import numpy as np

from ..base_env import UnisisBaseEnv
from ..grasp.geometry import (
    quat_to_rotmat_wxyz,
    to_numpy,
    transform_point,
    transform_quat,
)


def not_implemented(api_name: str) -> None:
    raise NotImplementedError(f"{api_name} is not implemented yet.")


def candidate_to_finger_joint(candidate_width: float) -> float:
    return float(np.clip(0.5 * candidate_width + 0.006, 0.005, 0.04))


def grasp_center_to_hand_pose(
    grasp_center_pos: Any,
    grasp_quat: Any,
    hand_to_grasp_center_local: Any,
) -> tuple[np.ndarray, np.ndarray]:
    hand_rotmat = quat_to_rotmat_wxyz(grasp_quat)
    hand_pos = np.asarray(
        grasp_center_pos, dtype=np.float64
    ) - hand_rotmat @ np.asarray(
        hand_to_grasp_center_local,
        dtype=np.float64,
    )
    return hand_pos, np.asarray(grasp_quat, dtype=np.float64)


def sync_candidates_to_world(
    local_candidates: list[Any], target_object: Any
) -> list[Any]:
    if not local_candidates:
        return []

    object_pos = to_numpy(target_object.get_pos()).reshape(-1)
    object_quat = to_numpy(target_object.get_quat()).reshape(-1)
    object_rot = quat_to_rotmat_wxyz(object_quat)

    world_candidates = []
    for local_candidate in local_candidates:
        if bool(getattr(local_candidate, "is_world_frame", False)):
            world_candidates.append(local_candidate)
            continue

        world_candidates.append(
            type(local_candidate)(
                pos=transform_point(object_pos, object_quat, local_candidate.pos),
                rot=transform_quat(object_quat, local_candidate.rot),
                width=local_candidate.width,
                score=local_candidate.score,
                source=local_candidate.source,
                is_world_frame=True,
                label=local_candidate.label,
                pregrasp_pos=transform_point(
                    object_pos,
                    object_quat,
                    local_candidate.pregrasp_pos,
                ),
                approach_axis=object_rot @ local_candidate.approach_axis,
                closing_axis=object_rot @ local_candidate.closing_axis,
                metadata=dict(local_candidate.metadata),
            )
        )
    return world_candidates


def execute_joint_path(
    env: UnisisBaseEnv, path: list[Any], qpos_tol=0.3, steps=1, final_steps=200
) -> None:
    if not path:
        return

    robot_adapter = env.require_robot_adapter()
    backend_robot = robot_adapter.get_backend_robot()
    for waypoint in path:
        target_qpos = to_numpy(waypoint).reshape(-1)
        robot_adapter.control_motion_qpos(target_qpos)
        max_tracking_steps = 18
        check_interval = 3
        for tracking_step in range(max_tracking_steps):
            env.step(steps)
            should_check = (
                tracking_step == 0
                or (tracking_step + 1) % check_interval == 0
                or tracking_step == max_tracking_steps - 1
            )
            if not should_check:
                continue

            current_qpos = _get_current_dof_positions(env, backend_robot, target_qpos)
            if current_qpos is None:
                continue

            qpos_err = float(np.linalg.norm(current_qpos - target_qpos))
            if qpos_err <= qpos_tol:
                break
    env.step(final_steps)


def _get_current_dof_positions(
    env: UnisisBaseEnv,
    backend_robot: Any,
    target_qpos: np.ndarray,
) -> np.ndarray | None:
    current_qpos = None
    if hasattr(backend_robot, "get_dofs_position"):
        try:
            current_qpos = backend_robot.get_dofs_position(None)
        except Exception:
            current_qpos = None

    if current_qpos is None:
        robot_entity = env.require_robot()
        if hasattr(robot_entity, "get_dof_positions"):
            try:
                current_qpos = robot_entity.get_dof_positions(None)
            except Exception:
                current_qpos = None

    if current_qpos is None:
        return None

    current_qpos = to_numpy(current_qpos).reshape(-1)
    if current_qpos.shape != target_qpos.shape:
        return None
    return current_qpos
