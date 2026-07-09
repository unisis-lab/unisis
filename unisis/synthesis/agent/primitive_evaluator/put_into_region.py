from __future__ import annotations

from typing import Any

import numpy as np

from unisis.synthesis.utils import UnisisBaseEnv
from unisis.synthesis.utils.api.primitives.placement import (
    _build_placement_engine,
    _normalize_placement_kwargs,
    _resolve_target_mesh_entity,
)
from unisis.synthesis.utils.api.queries.state_queries import get_object_position
from unisis.synthesis.utils.engines.grasp.geometry import (
    extract_entity_trimesh,
    quat_to_rotmat_wxyz,
    to_numpy,
)
from unisis.synthesis.utils.engines.placement import PlacementContext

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


def _resolve_placement_region(
    env: UnisisBaseEnv,
    *,
    object_name: str,
    target_object: str,
    region: str | None,
    relation: str,
    placement_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Use the same region engines as placement primitives to locate the goal volume."""
    grasped_object = env.require_entity(object_name)
    target_entity = env.require_entity(target_object)
    target_mesh_entity = _resolve_target_mesh_entity(
        target_entity,
        target_object_name=target_object,
        target_link_name=None,
    )
    object_mesh = extract_entity_trimesh(grasped_object, prefer_visual=True)
    target_mesh = extract_entity_trimesh(target_mesh_entity, prefer_visual=True)
    target_pos = (
        target_mesh_entity.get_pos()
        if hasattr(target_mesh_entity, "get_pos")
        else target_entity.get_pos()
    )
    target_quat = (
        target_mesh_entity.get_quat()
        if hasattr(target_mesh_entity, "get_quat")
        else target_entity.get_quat()
    )
    placement_kwargs = _normalize_placement_kwargs(placement_kwargs)
    engine, engine_contexts = _build_placement_engine(
        relation=relation,
        region=region,
        placement_kwargs=placement_kwargs,
    )
    context = PlacementContext(
        relation=relation,
        budget=1,
        target_object_name=target_object,
        region=region,
        object_pos=to_numpy(grasped_object.get_pos()).reshape(-1),
        object_quat_wxyz=to_numpy(grasped_object.get_quat()).reshape(-1),
        target_pos=to_numpy(target_pos).reshape(-1),
        target_quat_wxyz=to_numpy(target_quat).reshape(-1),
        object_mesh_bounds=np.asarray(object_mesh.bounds, dtype=np.float64),
        metadata={
            "env": env,
            "target_entity": target_entity,
            "target_mesh_entity": target_mesh_entity,
            "placement_kwargs": placement_kwargs,
            "placement_engine_contexts": engine_contexts,
        },
    )
    candidates = engine.run(object_mesh, target_mesh, context)
    if not candidates:
        return None
    candidate = candidates[0]
    half_size = candidate.half_size
    if half_size is None:
        return None
    return {
        "center_pos": to_numpy(candidate.center_pos).reshape(3),
        "quat_wxyz": to_numpy(candidate.quat_wxyz).reshape(4),
        "half_size": to_numpy(half_size).reshape(3),
        "source": str(candidate.source),
        "label": str(candidate.label),
        "placement_point": to_numpy(candidate.placement_point).reshape(3),
    }


def _legacy_entity_center_check(
    obj_pos: np.ndarray,
    container_pos: np.ndarray,
    *,
    xy_tolerance: float,
    z_min_above_basket: float,
    z_max_above_basket: float,
) -> dict[str, Any]:
    delta = obj_pos - container_pos
    xy_dist = float(np.linalg.norm(delta[:2]))
    z_rel = float(delta[2])
    success = (
        xy_dist <= xy_tolerance and z_min_above_basket <= z_rel <= z_max_above_basket
    )
    reason = "OK" if success else "NOT_IN_BASKET"
    if not success and xy_dist > xy_tolerance:
        reason = "XY_OFFSET"
    elif not success:
        reason = "Z_OFFSET"
    return {
        "success": success,
        "reason": reason,
        "xy_distance_m": xy_dist,
        "z_relative_m": z_rel,
        "check_method": "entity_center_fallback",
    }


def _placement_kwargs_from_primitive_params(
    params: dict[str, Any],
) -> dict[str, Any] | None:
    placement_engine = params.get("placement_engine")
    if isinstance(placement_engine, dict) and placement_engine:
        return {"placement_engine": placement_engine}
    return None


def evaluate_place_region(
    env: UnisisBaseEnv,
    *,
    source: str,
    target_object: str,
    params: dict[str, Any],
    relation: str,
    default_region: str,
    xy_tolerance: float = 0.06,
    z_min_above_basket: float = -0.05,
    z_max_above_basket: float = 0.25,
) -> dict[str, Any]:
    """
    Success when the object center lies inside the placement region volume.

    Uses the same MJCF site / placement engines as put_into_region or
    put_on_region, not the target object entity origin.
    """
    del default_region
    raw_region = params.get("region")
    step_region = (
        str(raw_region).strip()
        if raw_region is not None and str(raw_region).strip()
        else None
    )
    try:
        obj_pos = _as_xyz(get_object_position(env, source))
        target_pos = _as_xyz(get_object_position(env, target_object))
    except Exception as exc:
        return {
            "success": False,
            "reason": "POSE_UNAVAILABLE",
            "message": str(exc),
        }

    region_info = _resolve_placement_region(
        env,
        object_name=source,
        target_object=target_object,
        region=step_region,
        relation=relation,
        placement_kwargs=_placement_kwargs_from_primitive_params(params),
    )
    if region_info is not None:
        object_mesh = extract_entity_trimesh(
            env.require_entity(source), prefer_visual=True
        )
        lower_margin, upper_margin = _region_check_margins(object_mesh)
        inside, local = _point_in_oriented_box(
            obj_pos,
            center=region_info["center_pos"],
            quat_wxyz=region_info["quat_wxyz"],
            half_size=region_info["half_size"],
            lower_margin=lower_margin,
            upper_margin=upper_margin,
        )
        xy_dist = float(np.linalg.norm(local[:2]))
        z_rel = float(local[2])
        success = inside
        reason = "OK" if success else "NOT_IN_REGION"
        if not success:
            lower = -region_info["half_size"] - lower_margin
            upper = region_info["half_size"] + upper_margin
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
        return {
            "success": success,
            "reason": reason,
            "object_name": source,
            "target_object_name": target_object,
            "region": step_region,
            "xy_distance_m": xy_dist,
            "z_relative_m": z_rel,
            "object_pos": obj_pos.tolist(),
            "target_object_pos": target_pos.tolist(),
            "region_center": region_info["center_pos"].tolist(),
            "region_half_size": region_info["half_size"].tolist(),
            "region_lower_margin": lower_margin.tolist(),
            "region_upper_margin": upper_margin.tolist(),
            "region_extra_upper_margin": _REGION_EXTRA_UPPER_MARGIN_M.tolist(),
            "region_source": region_info["source"],
            "check_method": "placement_region",
        }

    legacy = _legacy_entity_center_check(
        obj_pos,
        target_pos,
        xy_tolerance=xy_tolerance,
        z_min_above_basket=z_min_above_basket,
        z_max_above_basket=z_max_above_basket,
    )
    return {
        **legacy,
        "object_name": source,
        "target_object_name": target_object,
        "region": step_region,
        "object_pos": obj_pos.tolist(),
        "target_object_pos": target_pos.tolist(),
    }


def evaluate_put_into_region(
    env: UnisisBaseEnv,
    *,
    source: str,
    target_object: str,
    params: dict[str, Any],
    default_region: str,
    xy_tolerance: float = 0.06,
    z_min_above_basket: float = -0.05,
    z_max_above_basket: float = 0.25,
) -> dict[str, Any]:
    return evaluate_place_region(
        env,
        source=source,
        target_object=target_object,
        params=params,
        relation="in",
        default_region=default_region,
        xy_tolerance=xy_tolerance,
        z_min_above_basket=z_min_above_basket,
        z_max_above_basket=z_max_above_basket,
    )


def evaluate_put_on_region(
    env: UnisisBaseEnv,
    *,
    source: str,
    target_object: str,
    params: dict[str, Any],
    default_region: str,
    xy_tolerance: float = 0.06,
    z_min_above_basket: float = -0.02,
    z_max_above_basket: float = 0.2,
) -> dict[str, Any]:
    return evaluate_place_region(
        env,
        source=source,
        target_object=target_object,
        params=params,
        relation="on",
        default_region=default_region,
        xy_tolerance=xy_tolerance,
        z_min_above_basket=z_min_above_basket,
        z_max_above_basket=z_max_above_basket,
    )


def infer_placement_from_plan(
    plan_primitives: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Return placement relation and params from the first placement primitive."""
    for primitive in plan_primitives:
        tool = str(primitive.get("tool", ""))
        if tool not in {"put_into_region", "put_on_region"}:
            continue
        params = (
            primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
        )
        relation = "on" if tool == "put_on_region" else "in"
        return relation, dict(params)
    return "in", {}
