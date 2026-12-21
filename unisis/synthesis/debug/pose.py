from __future__ import annotations

from typing import Any

import numpy as np


def log_ee_pose_error(
    *,
    phase: str,
    target_pos: Any,
    actual_pos: Any,
    pos_err: Any,
    pos_err_norm: float,
    rot_err_deg: float,
    step_index: int | None = None,
    step_count: int | None = None,
    alpha: float | None = None,
) -> None:
    prefix = f"[move_to_contact][{phase}]"
    if step_index is not None and step_count is not None:
        prefix += f"[step {step_index}/{step_count}]"
    if alpha is not None:
        prefix += f"[alpha={alpha:.3f}]"

    print(
        f"{prefix} "
        f"target_pos={np.array2string(np.asarray(target_pos), precision=6)} "
        f"actual_pos={np.array2string(np.asarray(actual_pos), precision=6)} "
        f"pos_err={np.array2string(np.asarray(pos_err), precision=6)} "
        f"pos_err_norm={pos_err_norm:.6f} "
        f"rot_err_deg={rot_err_deg:.4f}"
    )


def log_approach_step_state(
    *,
    stage: str,
    step_index: int,
    step_count: int,
    alpha: float,
    target_pos: Any,
    commanded_pos: Any | None = None,
    actual_pos: Any | None = None,
    correction_offset: Any | None = None,
    path_length: int | None = None,
) -> None:
    parts = [
        f"[move_to_contact][press diagnostics][step {step_index}/{step_count}][alpha={alpha:.3f}]",
        f"stage={stage}",
        f"ideal_target={np.array2string(np.asarray(target_pos), precision=6)}",
    ]
    if commanded_pos is not None:
        parts.append(
            f"commanded_target={np.array2string(np.asarray(commanded_pos), precision=6)}"
        )
    if actual_pos is not None:
        parts.append(
            f"actual_position={np.array2string(np.asarray(actual_pos), precision=6)}"
        )
    if correction_offset is not None:
        parts.append(
            f"feedforward_offset={np.array2string(np.asarray(correction_offset), precision=6)}"
        )
    if path_length is not None:
        parts.append(f"waypoints={path_length}")
    print(" ".join(parts))


def log_ee_servo_within_tolerance(
    *,
    phase: str,
    iter_index: int,
    max_iters: int,
    pos_err_norm: float,
    rot_err_deg: float,
) -> None:
    print(
        f"{_servo_prefix(phase, iter_index, max_iters)} already within tolerance "
        f"position_error={pos_err_norm:.6f} rotation_error_deg={rot_err_deg:.4f}"
    )


def log_ee_servo_iteration(
    *,
    phase: str,
    iter_index: int,
    max_iters: int,
    pos_err: Any,
    pos_err_norm: float,
    rot_err_deg: float,
    correction_step: Any,
    correction_offset: Any,
    settle_steps: int,
) -> None:
    print(
        f"{_servo_prefix(phase, iter_index, max_iters)} "
        f"position_error_vector={np.array2string(np.asarray(pos_err), precision=6)} "
        f"position_error={pos_err_norm:.6f} rotation_error_deg={rot_err_deg:.4f} "
        f"correction_step={np.array2string(np.asarray(correction_step), precision=6)} "
        f"total_correction={np.array2string(np.asarray(correction_offset), precision=6)} "
        f"direct_joint_control=True settle_steps={settle_steps}"
    )


def _servo_prefix(phase: str, iter_index: int, max_iters: int) -> str:
    return f"[move_to_contact][{phase}][end-effector correction {iter_index}/{max_iters}]"
