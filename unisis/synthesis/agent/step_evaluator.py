"""Per-step success checks after each atomic tool execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from unisis.synthesis.agent.evaluator import evaluate_pick_into_basket
from unisis.synthesis.agent.grasp_geometry import build_grasp_geometry_feedback
from unisis.synthesis.utils import UnisisBaseEnv
from unisis.synthesis.utils.api.queries.state_queries import (
    get_eef_pose,
    get_object_position,
)


def _as_xyz(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1)[:3]


@dataclass
class StepEvalContext:
    """Mutable state carried across steps within one pick-place run."""

    source_object: str
    basket_object: str
    baseline_object_z: float | None = None
    pre_lift_object_z: float | None = None
    checks: list[dict[str, Any]] = field(default_factory=list)


def _object_ee_positions(env: UnisisBaseEnv, object_name: str) -> tuple[np.ndarray, np.ndarray]:
    obj_pos = _as_xyz(get_object_position(env, object_name))
    ee_pos = _as_xyz(get_eef_pose(env)[0])
    return obj_pos, ee_pos


def _object_ee_distance(env: UnisisBaseEnv, object_name: str) -> float:
    obj_pos, ee_pos = _object_ee_positions(env, object_name)
    return float(np.linalg.norm(obj_pos - ee_pos))


def _object_ee_xy_distance(env: UnisisBaseEnv, object_name: str) -> float:
    """Horizontal EE-to-object-center distance (top-down grasp: ignore Z offset)."""
    obj_pos, ee_pos = _object_ee_positions(env, object_name)
    return float(np.linalg.norm(obj_pos[:2] - ee_pos[:2]))


def evaluate_step(
    env: UnisisBaseEnv,
    *,
    step: dict[str, Any],
    resolved: dict[str, Any],
    ctx: StepEvalContext,
) -> dict[str, Any]:
    tool = str(step.get("tool", ""))
    params = step.get("params") if isinstance(step.get("params"), dict) else {}
    source = str(resolved.get("source_object", ""))
    basket = str(resolved.get("target_container", ""))
    region = str(resolved.get("target_region") or "contain_region")

    if tool == "open_gripper":
        try:
            z = float(_as_xyz(get_object_position(env, source))[2])
            ctx.baseline_object_z = z
        except Exception:
            pass
        return {"success": True, "reason": "OK", "check": "open_gripper"}

    if tool == "grasp_object":
        # Approach only — fingers are still open. Do not judge grasp here.
        return {
            "success": True,
            "reason": "OK",
            "check": "approach",
        }

    if tool == "close_gripper":
        try:
            dist_3d = _object_ee_distance(env, source)
            dist_xy = _object_ee_xy_distance(env, source)
        except Exception as exc:
            out = {
                "success": False,
                "reason": "POSE_UNAVAILABLE",
                "check": "grasp",
                "message": str(exc),
            }
            out["geometry"] = build_grasp_geometry_feedback(env, object_name=source)
            return out
        # Top-down grasp: object center sits below the EE; use XY not 3D.
        success = dist_xy <= 0.14
        out = {
            "success": success,
            "reason": "OK" if success else "NOT_GRASPED",
            "check": "grasp",
            "ee_object_xy_distance_m": dist_xy,
            "ee_object_distance_m": dist_3d,
        }
        if not success:
            out["geometry"] = build_grasp_geometry_feedback(env, object_name=source)
        return out

    if tool == "move_relative_pose":
        grasped = params.get("grasped_object_name")
        if grasped:
            try:
                obj_z = float(_as_xyz(get_object_position(env, str(grasped)))[2])
                ee_dist_xy = _object_ee_xy_distance(env, str(grasped))
                ee_dist_3d = _object_ee_distance(env, str(grasped))
            except Exception as exc:
                return {
                    "success": False,
                    "reason": "POSE_UNAVAILABLE",
                    "check": "lift",
                    "message": str(exc),
                }
            baseline = ctx.baseline_object_z
            min_lift = 0.05
            lift_delta = None if baseline is None else obj_z - baseline
            lifted = baseline is None or (lift_delta is not None and lift_delta >= min_lift)
            # Lifted off table = grasp held; do not require tight 3D center distance.
            success = lifted
            reason = "OK" if success else "NOT_LIFTED"
            return {
                "success": success,
                "reason": reason,
                "check": "lift",
                "object_z_m": obj_z,
                "baseline_z_m": baseline,
                "lift_delta_m": lift_delta,
                "ee_object_xy_distance_m": ee_dist_xy,
                "ee_object_distance_m": ee_dist_3d,
            }
        return {"success": True, "reason": "OK", "check": "retreat"}

    if tool == "put_into_region":
        step_region = str(params.get("region") or region)
        result = evaluate_pick_into_basket(
            env,
            object_name=source,
            basket_name=basket,
            region=step_region,
        )
        result["check"] = "place"
        return result

    if tool == "settle":
        result = evaluate_pick_into_basket(
            env,
            object_name=source,
            basket_name=basket,
            region=region,
        )
        result["check"] = "final"
        return result

    return {"success": True, "reason": "NO_CHECK", "check": tool}
