from __future__ import annotations

from typing import Any

import numpy as np

from unisis.synthesis.utils import UnisisBaseEnv
from unisis.synthesis.utils.api.queries.state_queries import get_object_position
from unisis.synthesis.utils.engines.grasp.geometry import (
    extract_entity_trimesh,
    quat_to_rotmat_wxyz,
)

from .debug import draw_subtask_region_check

_REGION_MARGIN_RATIO = 0.35
_REGION_MIN_MARGIN_M = np.array([0.015, 0.015, 0.02], dtype=np.float64)
_REGION_EXTRA_UPPER_MARGIN_M = np.array([0.0, 0.0, 0.2], dtype=np.float64)


def _as_xyz(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1)[:3]


def _point_in_oriented_box(
    point: np.ndarray,
    *,
    center: np.ndarray,
    quat_wxyz: np.ndarray,
    half_size: np.ndarray,
    lower_margin: np.ndarray,
    upper_margin: np.ndarray,
) -> tuple[bool, np.ndarray]:
    rot = quat_to_rotmat_wxyz(quat_wxyz)
    local = rot.T @ (point - center)
    half = np.asarray(half_size, dtype=np.float64).reshape(3)
    lower = -half - np.asarray(lower_margin, dtype=np.float64).reshape(3)
    upper = half + np.asarray(upper_margin, dtype=np.float64).reshape(3)
    inside = bool(np.all((local >= lower) & (local <= upper)))
    return inside, local


def _region_check_margins(object_mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    obj_half = 0.5 * (
        np.asarray(object_mesh.bounds[1]) - np.asarray(object_mesh.bounds[0])
    )
    base_margin = np.maximum(obj_half * _REGION_MARGIN_RATIO, _REGION_MIN_MARGIN_M)
    return base_margin, base_margin + _REGION_EXTRA_UPPER_MARGIN_M


def check_object_in_region(
    env: UnisisBaseEnv,
    *,
    source: str,
    target_object: str,
    region_info: dict[str, Any],
    relation: str,
    region: str | None = None,
) -> dict[str, Any]:
    """Return whether the source object center lies inside the given region volume."""
    try:
        obj_pos = _as_xyz(get_object_position(env, source))
        target_pos = _as_xyz(get_object_position(env, target_object))
    except Exception as exc:
        return {
            "success": False,
            "reason": "POSE_UNAVAILABLE",
            "message": str(exc),
            "check_method": region_info.get("check_method", "subtask_region"),
            "relation": relation,
        }

    object_mesh = extract_entity_trimesh(env.require_entity(source), prefer_visual=True)
    lower_margin, upper_margin = _region_check_margins(object_mesh)
    center = _as_xyz(region_info["center_pos"])
    quat_wxyz = np.asarray(region_info["quat_wxyz"], dtype=np.float64).reshape(4)
    half_size = _as_xyz(region_info["half_size"])

    inside, local = _point_in_oriented_box(
        obj_pos,
        center=center,
        quat_wxyz=quat_wxyz,
        half_size=half_size,
        lower_margin=lower_margin,
        upper_margin=upper_margin,
    )
    xy_dist = float(np.linalg.norm(local[:2]))
    z_rel = float(local[2])
    success = inside
    reason = "OK" if success else "NOT_IN_REGION"
    if not success:
        lower = -half_size - lower_margin
        upper = half_size + upper_margin
        lower_overshoot = lower - local
        upper_overshoot = local - upper
        if (
            float(lower_overshoot[0]) > 0
            or float(upper_overshoot[0]) > 0
            or float(lower_overshoot[1]) > 0
            or float(upper_overshoot[1]) > 0
        ):
            reason = "XY_OFFSET"
        elif float(lower_overshoot[2]) > 0 or float(upper_overshoot[2]) > 0:
            reason = "Z_OFFSET"

    draw_subtask_region_check(
        env,
        object_pos=obj_pos,
        center=center,
        quat_wxyz=quat_wxyz,
        half_size=half_size,
        lower_margin=lower_margin,
        upper_margin=upper_margin,
        success=success,
    )

    check_method = str(region_info.get("check_method") or "subtask_region")
    out: dict[str, Any] = {
        "success": success,
        "reason": reason,
        "object_name": source,
        "target_object_name": target_object,
        "region": region,
        "relation": relation,
        "xy_distance_m": xy_dist,
        "z_relative_m": z_rel,
        "object_pos": obj_pos.tolist(),
        "target_object_pos": target_pos.tolist(),
        "region_center": center.tolist(),
        "region_half_size": half_size.tolist(),
        "region_lower_margin": lower_margin.tolist(),
        "region_upper_margin": upper_margin.tolist(),
        "region_extra_upper_margin": _REGION_EXTRA_UPPER_MARGIN_M.tolist(),
        "check_method": check_method,
    }
    region_source = region_info.get("source")
    if region_source is not None:
        out["region_source"] = str(region_source)
    region_label = region_info.get("label")
    if region_label is not None:
        out["region_label"] = str(region_label)
    return out
