from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..base_env import (
    UnisisBaseEnv,
    pd_control_hz_to_steps,
    target_update_hz_to_steps,
)
from ..debug import (
    log_ee_servo_iteration,
    log_ee_servo_within_tolerance,
    log_joint_path_qpos_state,
)
from ..grasp.geometry import to_numpy
from .common import measure_ee_pose_error

# Legacy qpos-tolerance-gated executor kept here as a reference while the new
# frequency-driven executor settles. The old behavior consumed each waypoint only
# after repeated position commands and a per-waypoint qpos error check.
#
# def execute_joint_path(
#     env: UnisisBaseEnv, path: list[Any], qpos_tol=0.3, steps=1, final_steps=200
# ) -> None:
#     if not path:
#         return
#
#     robot_adapter = env.require_robot_adapter()
#     backend_robot = robot_adapter.get_backend_robot()
#     for waypoint_index, waypoint in enumerate(path, start=1):
#         target_qpos = to_numpy(waypoint).reshape(-1)
#         max_tracking_steps = 18
#         check_interval = 3
#         for tracking_step in range(max_tracking_steps):
#             robot_adapter.control_motion_qpos(target_qpos)
#             env.step(steps)
#             should_check = (
#                 tracking_step == 0
#                 or (tracking_step + 1) % check_interval == 0
#                 or tracking_step == max_tracking_steps - 1
#             )
#             if not should_check:
#                 continue
#
#             current_qpos = _get_current_dof_positions(
#                 env, backend_robot, target_qpos
#             )
#             if current_qpos is None:
#                 continue
#
#             tracking_error = measure_joint_path_tracking_error(
#                 current_qpos=current_qpos,
#                 target_qpos=target_qpos,
#                 motion_joint_indices=robot_adapter.get_motion_joint_indices(),
#             )
#             log_joint_path_tracking_error(
#                 waypoint_index=waypoint_index,
#                 waypoint_count=len(path),
#                 tracking_step=tracking_step + 1,
#                 max_tracking_steps=max_tracking_steps,
#                 tracking_error=tracking_error,
#             )
#             if tracking_error.motion_qpos_err <= qpos_tol:
#                 break
#     env.step(final_steps)
#
#
# def _get_current_dof_positions(
#     env: UnisisBaseEnv,
#     backend_robot: Any,
#     target_qpos: np.ndarray,
# ) -> np.ndarray | None:
#     current_qpos = None
#     if hasattr(backend_robot, "get_dofs_position"):
#         try:
#             current_qpos = backend_robot.get_dofs_position(None)
#         except Exception:
#             current_qpos = None
#
#     if current_qpos is None:
#         robot_entity = env.require_robot()
#         if hasattr(robot_entity, "get_dof_positions"):
#             try:
#                 current_qpos = robot_entity.get_dof_positions(None)
#             except Exception:
#                 current_qpos = None
#
#     if current_qpos is None:
#         return None
#
#     current_qpos = to_numpy(current_qpos).reshape(-1)
#     if current_qpos.shape != target_qpos.shape:
#         return None
#     return current_qpos


def execute_joint_path(
    env: UnisisBaseEnv,
    path: list[Any],
    final_hold_ms: float | int = 200,
    stop_condition: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """
    Execute joint targets with explicit control and target-update cadences.

    This is the low-level timing boundary for joint-space primitive execution:
    - ``target_update_hz`` decides when the next waypoint becomes the active target.
    - ``pd_control_hz`` decides when the active target is published to the robot.
    - ``physics_dt`` is still owned by the environment; this loop advances one
      physics step at a time with ``env.step()``.

    Waypoint switching is time-driven, not gated by qpos tracking error. Tracking
    error should be monitored separately when needed.
    """
    if not path:
        return {
            "path_length": 0,
            "completed_waypoints": 0,
            "stopped": False,
        }

    robot_adapter = env.require_robot_adapter()
    waypoints = [to_numpy(waypoint).reshape(-1) for waypoint in path]
    dt = env.get_sim_dt_seconds()
    pd_interval_steps = pd_control_hz_to_steps(dt, env.config.pd_control_hz)
    target_interval_steps = target_update_hz_to_steps(dt, env.config.target_update_hz)

    active_target = waypoints[0]
    completed_waypoints = 0
    sim_step = 0
    stopped = False

    for waypoint_index, active_target in enumerate(waypoints, start=1):
        for _ in range(target_interval_steps):
            if sim_step % pd_interval_steps == 0:
                robot_adapter.control_motion_qpos(active_target)
                # _log_qpos_tracking_state(
                #     env=env,
                #     backend_robot=backend_robot,
                #     target_qpos=active_target,
                #     waypoint_index=waypoint_index,
                #     waypoint_count=len(waypoints),
                #     sim_step=sim_step,
                #     phase="path",
                # )

            env.step()
            sim_step += 1

        completed_waypoints = waypoint_index
        if stop_condition is not None and stop_condition():
            stopped = True
            break

    if not stopped:
        final_hold_steps = env.milliseconds_to_steps(final_hold_ms)
        for hold_step in range(final_hold_steps):
            if hold_step % pd_interval_steps == 0:
                robot_adapter.control_motion_qpos(active_target)
                # _log_qpos_tracking_state(
                #     env=env,
                #     backend_robot=backend_robot,
                #     target_qpos=active_target,
                #     waypoint_index=len(waypoints),
                #     waypoint_count=len(waypoints),
                #     sim_step=sim_step + hold_step,
                #     phase="final_hold",
                # )
            env.step()

    return {
        "path_length": len(waypoints),
        "completed_waypoints": completed_waypoints,
        "stopped": stopped,
    }


def _log_qpos_tracking_state(
    *,
    env: UnisisBaseEnv,
    backend_robot: Any,
    target_qpos: np.ndarray,
    waypoint_index: int,
    waypoint_count: int,
    sim_step: int,
    phase: str,
) -> None:
    current_qpos = _get_current_dof_positions(env, backend_robot, target_qpos)
    if current_qpos is None:
        return

    log_joint_path_qpos_state(
        phase=phase,
        sim_step=sim_step,
        waypoint_index=waypoint_index,
        waypoint_count=waypoint_count,
        target_qpos=target_qpos,
        actual_qpos=current_qpos,
    )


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
    """
    Compensate steady EE tracking error with direct IK qpos targets.

    This remains a corrective servo loop rather than a path executor: each
    iteration measures EE error, solves one corrected IK target, then holds that
    target briefly. It lives in this module because it publishes low-level joint
    targets directly; the cadence can be folded into the same PD timing model as
    ``execute_joint_path`` in a later step.
    """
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
