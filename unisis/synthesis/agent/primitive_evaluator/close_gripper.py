from __future__ import annotations

from unisis.synthesis.utils import UnisisBaseEnv

from .common import object_ee_distance, object_ee_xy_distance
from .grasp_object import build_grasp_geometry_feedback


def evaluate_close_gripper(env: UnisisBaseEnv, *, source: str) -> dict[str, object]:
    try:
        dist_3d = object_ee_distance(env, source)
        dist_xy = object_ee_xy_distance(env, source)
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
