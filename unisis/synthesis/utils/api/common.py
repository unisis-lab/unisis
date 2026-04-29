from __future__ import annotations

from typing import Any

import numpy as np

from ..base_env import UnisisBaseEnv
from ..debug import (
    log_ee_servo_iteration,
    log_ee_servo_within_tolerance,
    log_joint_path_tracking_error,
    measure_joint_path_tracking_error,
)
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
    for waypoint_index, waypoint in enumerate(path, start=1):
        target_qpos = to_numpy(waypoint).reshape(-1)
        max_tracking_steps = 18
        check_interval = 3
        for tracking_step in range(max_tracking_steps):
            robot_adapter.control_motion_qpos(target_qpos)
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

            tracking_error = measure_joint_path_tracking_error(
                current_qpos=current_qpos,
                target_qpos=target_qpos,
                motion_joint_indices=robot_adapter.get_motion_joint_indices(),
            )
            log_joint_path_tracking_error(
                waypoint_index=waypoint_index,
                waypoint_count=len(path),
                tracking_step=tracking_step + 1,
                max_tracking_steps=max_tracking_steps,
                tracking_error=tracking_error,
            )
            if tracking_error.motion_qpos_err <= qpos_tol:
                break
    env.step(final_steps)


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


def servo_to_ee_pose(
    env: UnisisBaseEnv,
    *,
    phase: str,
    target_pos: Any,
    target_quat: Any,
    open_width: float,
    pos_tol: float,
    rot_tol_deg: float,
    max_iters: int,
    correction_gain: float,
    correction_limit: float,
    settle_steps: int,
    initial_correction_offset: Any | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Compensate steady EE tracking error with direct IK qpos targets."""
    robot_adapter = env.require_robot_adapter()
    target_pos_arr = to_numpy(target_pos).reshape(-1)
    target_quat_arr = to_numpy(target_quat).reshape(-1)
    correction_offset = (
        np.zeros(3, dtype=np.float64)
        if initial_correction_offset is None
        else to_numpy(initial_correction_offset).reshape(-1).astype(np.float64)
    )
    if correction_offset.shape != (3,):
        raise ValueError("initial_correction_offset must have shape (3,).")
    iterations: list[dict[str, Any]] = []

    for iter_idx in range(max(0, int(max_iters))):
        error = measure_ee_pose_error(
            robot_adapter,
            target_pos=target_pos_arr,
            target_quat=target_quat_arr,
        )
        iter_label = iter_idx + 1
        if error["pos_err_norm"] <= pos_tol and error["rot_err_deg"] <= rot_tol_deg:
            if verbose:
                log_ee_servo_within_tolerance(
                    phase=phase,
                    iter_index=iter_label,
                    max_iters=max_iters,
                    pos_err_norm=error["pos_err_norm"],
                    rot_err_deg=error["rot_err_deg"],
                )
            break

        correction_step = -float(correction_gain) * error["pos_err"]
        correction_offset += correction_step
        correction_norm = float(np.linalg.norm(correction_offset))
        if correction_limit > 0.0 and correction_norm > correction_limit:
            correction_offset *= correction_limit / correction_norm
            correction_norm = float(np.linalg.norm(correction_offset))

        current_qpos = to_numpy(robot_adapter.get_current_qpos()).reshape(-1)
        qpos_goal = robot_adapter.solve_ik_to_pose(
            target_pos=target_pos_arr + correction_offset,
            target_quat=target_quat_arr,
            init_qpos=current_qpos if current_qpos.size else None,
        )
        qpos_goal = to_numpy(qpos_goal).reshape(-1)
        if qpos_goal.size >= 2:
            qpos_goal[-2:] = open_width

        if verbose:
            log_ee_servo_iteration(
                phase=phase,
                iter_index=iter_label,
                max_iters=max_iters,
                pos_err=error["pos_err"],
                pos_err_norm=error["pos_err_norm"],
                rot_err_deg=error["rot_err_deg"],
                correction_step=correction_step,
                correction_offset=correction_offset,
                settle_steps=settle_steps,
            )

        for _ in range(max(1, int(settle_steps))):
            robot_adapter.control_motion_qpos(qpos_goal)
            env.step(4)

        iterations.append(
            {
                "pos_err_norm": error["pos_err_norm"],
                "rot_err_deg": error["rot_err_deg"],
                "correction_step": correction_step,
                "correction_offset": correction_offset.copy(),
                "correction_norm": correction_norm,
                "qpos_goal": qpos_goal.copy(),
            }
        )

    final_error = measure_ee_pose_error(
        robot_adapter,
        target_pos=target_pos_arr,
        target_quat=target_quat_arr,
    )
    return {
        "iterations": iterations,
        "iteration_count": len(iterations),
        "final_pos_err": final_error["pos_err"],
        "final_pos_err_norm": final_error["pos_err_norm"],
        "final_rot_err_deg": final_error["rot_err_deg"],
        "final_correction_offset": correction_offset.copy(),
    }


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
