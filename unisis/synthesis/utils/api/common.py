from __future__ import annotations

from typing import Any

import numpy as np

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


def measure_ee_pose_error(
    robot_adapter: Any,
    *,
    target_pos: Any,
    target_quat: Any,
) -> dict[str, Any]:
    actual_pos, actual_quat = robot_adapter.get_ee_pose()
    target_pos_arr = to_numpy(target_pos).reshape(-1)
    target_quat_arr = to_numpy(target_quat).reshape(-1)
    actual_pos_arr = to_numpy(actual_pos).reshape(-1)
    actual_quat_arr = to_numpy(actual_quat).reshape(-1)
    pos_err = actual_pos_arr - target_pos_arr
    pos_err_norm = float(np.linalg.norm(pos_err))
    rot_err_deg = quat_angular_error_deg(target_quat_arr, actual_quat_arr)
    return {
        "target_pos": target_pos_arr,
        "target_quat": target_quat_arr,
        "actual_pos": actual_pos_arr,
        "actual_quat": actual_quat_arr,
        "pos_err": pos_err,
        "pos_err_norm": pos_err_norm,
        "rot_err_deg": rot_err_deg,
    }


def quat_angular_error_deg(target_quat: Any, actual_quat: Any) -> float:
    target_rot = quat_to_rotmat_wxyz(target_quat)
    actual_rot = quat_to_rotmat_wxyz(actual_quat)
    relative_rot = target_rot.T @ actual_rot
    trace = float(np.trace(relative_rot))
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(cos_theta)))
