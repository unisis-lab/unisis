from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class JointPathTrackingError:
    motion_qpos_err: float
    full_qpos_err: float
    finger_qpos_err: float | None


def measure_joint_path_tracking_error(
    *,
    current_qpos: Any,
    target_qpos: Any,
    motion_joint_indices: list[int] | None,
) -> JointPathTrackingError:
    current = np.asarray(current_qpos, dtype=np.float64).reshape(-1)
    target = np.asarray(target_qpos, dtype=np.float64).reshape(-1)

    if motion_joint_indices is None:
        current_motion = current
        target_motion = target
        finger_qpos_err = None
    else:
        valid_motion_indices = [
            joint_idx
            for joint_idx in motion_joint_indices
            if joint_idx < current.shape[0] and joint_idx < target.shape[0]
        ]
        non_motion_indices = [
            joint_idx
            for joint_idx in range(min(current.shape[0], target.shape[0]))
            if joint_idx not in valid_motion_indices
        ]
        current_motion = current[valid_motion_indices]
        target_motion = target[valid_motion_indices]
        finger_qpos_err = (
            None
            if not non_motion_indices
            else float(
                np.linalg.norm(current[non_motion_indices] - target[non_motion_indices])
            )
        )

    return JointPathTrackingError(
        motion_qpos_err=float(np.linalg.norm(current_motion - target_motion)),
        full_qpos_err=float(np.linalg.norm(current - target)),
        finger_qpos_err=finger_qpos_err,
    )


def log_joint_path_tracking_error(
    *,
    waypoint_index: int,
    waypoint_count: int,
    tracking_step: int,
    max_tracking_steps: int,
    tracking_error: JointPathTrackingError,
) -> None:
    print(
        "[execute_joint_path]"
        f"[waypoint {waypoint_index}/{waypoint_count}]"
        f"[tracking {tracking_step}/{max_tracking_steps}] "
        f"motion_qpos_err={tracking_error.motion_qpos_err:.12f} "
        f"full_qpos_err={tracking_error.full_qpos_err:.12f} "
        f"finger_qpos_err={tracking_error.finger_qpos_err}"
    )


def log_joint_path_qpos_state(
    *,
    phase: str,
    sim_step: int,
    waypoint_index: int,
    waypoint_count: int,
    target_qpos: Any,
    actual_qpos: Any,
    tracking_error: JointPathTrackingError | None = None,
) -> None:
    target = np.asarray(target_qpos, dtype=np.float64).reshape(-1)
    actual = np.asarray(actual_qpos, dtype=np.float64).reshape(-1)
    qpos_error = actual - target
    error_summary = ""
    if tracking_error is not None:
        error_summary = (
            f"motion_qpos_err={tracking_error.motion_qpos_err:.12f} "
            f"full_qpos_err={tracking_error.full_qpos_err:.12f} "
            f"finger_qpos_err={tracking_error.finger_qpos_err} "
        )
    print(
        "[execute_joint_path]"
        f"[{phase}]"
        f"[sim_step {sim_step}]"
        f"[waypoint {waypoint_index}/{waypoint_count}] "
        f"{error_summary}"
        f"qpos_err_norm={float(np.linalg.norm(qpos_error)):.12f} "
        f"target_qpos={np.array2string(target, precision=6, suppress_small=True)} "
        f"actual_qpos={np.array2string(actual, precision=6, suppress_small=True)} "
        f"qpos_error={np.array2string(qpos_error, precision=6, suppress_small=True)}"
    )
