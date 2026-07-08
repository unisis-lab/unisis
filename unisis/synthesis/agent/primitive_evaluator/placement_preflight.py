from __future__ import annotations

from typing import Any

import numpy as np

from unisis.synthesis.utils import UnisisBaseEnv
from unisis.synthesis.utils.engines.grasp.geometry import to_numpy

_PLACEMENT_TARGET_TOLERANCE_M = 0.02


def _extract_hand_target_pos(
    result: dict[str, Any], *, stage: str
) -> np.ndarray | None:
    if stage == "preplace":
        key = "preplace_hand_pos"
    elif stage == "goal":
        key = "goal_hand_pos"
    else:
        return None
    target = result.get(key)
    if target is None:
        detail = result.get("detail") if isinstance(result.get("detail"), dict) else {}
        target = detail.get(key)
    if target is None:
        return None
    return to_numpy(target).reshape(-1)[:3]


def _check_placement_pose_stage(
    result: dict[str, Any],
    *,
    stage: str,
) -> dict[str, Any]:
    pose_sequence_debug = result.get("pose_sequence_debug")
    if isinstance(pose_sequence_debug, dict):
        stage_debug = pose_sequence_debug.get(stage)
        if isinstance(stage_debug, dict):
            pose_error = stage_debug.get("pose_error")
            if isinstance(pose_error, dict):
                distance = pose_error.get("pos_err_norm_m")
                if distance is not None:
                    reached = float(distance) <= _PLACEMENT_TARGET_TOLERANCE_M
                    return {
                        "reached": reached,
                        "ee_target_distance_m": float(distance),
                        "ee_target_tolerance_m": _PLACEMENT_TARGET_TOLERANCE_M,
                        "rot_err_deg": pose_error.get("rot_err_deg"),
                    }

    target_pos = _extract_hand_target_pos(result, stage=stage)
    if target_pos is None:
        return {"reached": True}
    return {"reached": True}


def _placement_failure_message(
    *,
    stage: str,
    stage_check: dict[str, Any],
    relation: str,
) -> str:
    distance = stage_check.get("ee_target_distance_m")
    tolerance = stage_check.get("ee_target_tolerance_m")
    if distance is not None and tolerance is not None:
        return (
            f"Placement preflight failed at {stage} stage for relation={relation!r}: "
            f"end-effector distance {float(distance):.4f}m > "
            f"tolerance {float(tolerance):.4f}m."
        )
    return f"Placement preflight failed at {stage} stage for relation={relation!r}."


def evaluate_placement_preflight(
    env: UnisisBaseEnv,
    *,
    result: dict[str, Any] | None,
    relation: str,
) -> dict[str, Any]:
    del env
    relation = str(relation or "in").strip().lower()
    preplace_check = _check_placement_pose_stage(result or {}, stage="preplace")
    if not preplace_check.get("reached", True):
        return {
            "success": False,
            "reason": "PREPLACE_POSE_UNREACHABLE",
            "message": _placement_failure_message(
                stage="preplace",
                stage_check=preplace_check,
                relation=relation,
            ),
            "relation": relation,
            "failed_stage": "preplace",
            **preplace_check,
        }

    goal_check = _check_placement_pose_stage(result or {}, stage="goal")
    if not goal_check.get("reached", True):
        return {
            "success": False,
            "reason": "GOAL_POSE_UNREACHABLE",
            "message": _placement_failure_message(
                stage="goal",
                stage_check=goal_check,
                relation=relation,
            ),
            "relation": relation,
            "failed_stage": "goal",
            **goal_check,
        }

    out: dict[str, Any] = {
        "success": True,
        "reason": "OK",
        "relation": relation,
        **preplace_check,
    }
    if isinstance(result, dict):
        candidate = result.get("candidate")
        if candidate is not None:
            out["region_source"] = str(getattr(candidate, "source", "") or "")
        placement_point = result.get("placement_point")
        if placement_point is not None:
            out["placement_point"] = to_numpy(placement_point).reshape(-1).tolist()
    return out
