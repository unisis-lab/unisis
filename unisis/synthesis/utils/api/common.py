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
    object_pos = to_numpy(target_object.get_pos()).reshape(-1)
    object_quat = to_numpy(target_object.get_quat()).reshape(-1)
    object_rot = quat_to_rotmat_wxyz(object_quat)

    world_candidates = []
    for local_candidate in local_candidates:
        world_candidates.append(
            type(local_candidate)(
                pos=transform_point(object_pos, object_quat, local_candidate.pos),
                rot=transform_quat(object_quat, local_candidate.rot),
                width=local_candidate.width,
                score=local_candidate.score,
                source=local_candidate.source,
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


def execute_joint_path(env: UnisisBaseEnv, path: list[Any]) -> None:
    if not path:
        return

    robot_adapter = env.require_robot_adapter()
    backend_robot = robot_adapter.get_backend_robot()
    for waypoint in path:
        backend_robot.control_dofs_position(to_numpy(waypoint).reshape(-1))
        env.step()
