from __future__ import annotations

from typing import Any

from unisis.synthesis.utils import UnisisBaseEnv
from unisis.synthesis.utils.api.queries.state_queries import get_object_position

from .common import as_xyz, object_ee_distance, object_ee_xy_distance
from .context import PrimitiveEvalContext


def _evaluate_lift_move(
    env: UnisisBaseEnv,
    *,
    grasped_object: str,
    ctx: PrimitiveEvalContext,
) -> dict[str, Any]:
    try:
        obj_z = float(as_xyz(get_object_position(env, grasped_object))[2])
        ee_dist_xy = object_ee_xy_distance(env, grasped_object)
        ee_dist_3d = object_ee_distance(env, grasped_object)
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
    return {
        "success": success,
        "reason": "OK" if success else "NOT_LIFTED",
        "check": "lift",
        "object_z_m": obj_z,
        "baseline_z_m": baseline,
        "lift_delta_m": lift_delta,
        "ee_object_xy_distance_m": ee_dist_xy,
        "ee_object_distance_m": ee_dist_3d,
    }


def evaluate_move_relative_pose(
    env: UnisisBaseEnv,
    *,
    params: dict[str, Any],
    ctx: PrimitiveEvalContext,
) -> dict[str, Any]:
    grasped = params.get("grasped_object_name")
    if not grasped:
        return {"success": True, "reason": "OK", "check": "retreat"}
    return _evaluate_lift_move(env, grasped_object=str(grasped), ctx=ctx)
