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
        f"[move_to_contact][下压诊断][第 {step_index}/{step_count} 步][alpha={alpha:.3f}]",
        f"阶段={stage}",
        f"理想目标={np.array2string(np.asarray(target_pos), precision=6)}",
    ]
    if commanded_pos is not None:
        parts.append(
            f"实际命令目标={np.array2string(np.asarray(commanded_pos), precision=6)}"
        )
    if actual_pos is not None:
        parts.append(
            f"当前实际位置={np.array2string(np.asarray(actual_pos), precision=6)}"
        )
    if correction_offset is not None:
        parts.append(
            f"前馈补偿={np.array2string(np.asarray(correction_offset), precision=6)}"
        )
    if path_length is not None:
        parts.append(f"路径点数={path_length}")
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
        f"{_servo_prefix(phase, iter_index, max_iters)} 已在容差内 "
        f"位置误差={pos_err_norm:.6f} 姿态误差角={rot_err_deg:.4f}"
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
        f"位置误差向量={np.array2string(np.asarray(pos_err), precision=6)} "
        f"位置误差={pos_err_norm:.6f} 姿态误差角={rot_err_deg:.4f} "
        f"本轮补偿={np.array2string(np.asarray(correction_step), precision=6)} "
        f"累计补偿={np.array2string(np.asarray(correction_offset), precision=6)} "
        f"直接关节控制=True 稳定步数={settle_steps}"
    )


def _servo_prefix(phase: str, iter_index: int, max_iters: int) -> str:
    return f"[move_to_contact][{phase}][末端补偿 {iter_index}/{max_iters}]"
