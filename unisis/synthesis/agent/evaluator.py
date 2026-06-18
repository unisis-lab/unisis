"""Task success checks for agent retry loops (simulation ground truth)."""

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


def _as_xyz(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1)[:3]


def _point_in_oriented_box(
    point: np.ndarray,
    *,
    center: np.ndarray,
    quat_wxyz: np.ndarray,
    half_size: np.ndarray,
    margin: np.ndarray,
) -> tuple[bool, np.ndarray]:
    rot = quat_to_rotmat_wxyz(quat_wxyz)
    local = rot.T @ (point - center)
    limits = np.asarray(half_size, dtype=np.float64).reshape(3) + np.asarray(
        margin, dtype=np.float64
    ).reshape(3)
    inside = bool(np.all(np.abs(local) <= limits))
    return inside, local


def _resolve_placement_region(
    env: UnisisBaseEnv,
    *,
    object_name: str,
    container_name: str,
    region: str,
) -> dict[str, Any] | None:
    """Use the same region engines as put_into_region to locate the goal volume."""
    grasped_object = env.require_entity(object_name)
    target_object = env.require_entity(container_name)
    target_mesh_entity = _resolve_target_mesh_entity(
        target_object,
        target_object_name=container_name,
        target_link_name=None,
    )
    object_mesh = extract_entity_trimesh(grasped_object, prefer_visual=True)
    target_mesh = extract_entity_trimesh(target_mesh_entity, prefer_visual=True)
    target_pos = (
        target_mesh_entity.get_pos()
        if hasattr(target_mesh_entity, "get_pos")
        else target_object.get_pos()
    )
    target_quat = (
        target_mesh_entity.get_quat()
        if hasattr(target_mesh_entity, "get_quat")
        else target_object.get_quat()
    )
    placement_kwargs = _normalize_placement_kwargs(None)
    engine = _build_placement_engine(
        relation="in",
        region=region,
        placement_kwargs=placement_kwargs,
    )
    context = PlacementContext(
        relation="in",
        budget=1,
        target_object_name=container_name,
        region=region,
        object_pos=to_numpy(grasped_object.get_pos()).reshape(-1),
        object_quat_wxyz=to_numpy(grasped_object.get_quat()).reshape(-1),
        target_pos=to_numpy(target_pos).reshape(-1),
        target_quat_wxyz=to_numpy(target_quat).reshape(-1),
        object_mesh_bounds=np.asarray(object_mesh.bounds, dtype=np.float64),
        metadata={
            "env": env,
            "target_entity": target_object,
            "target_mesh_entity": target_mesh_entity,
            "placement_kwargs": placement_kwargs,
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
        xy_dist <= xy_tolerance
        and z_min_above_basket <= z_rel <= z_max_above_basket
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


def evaluate_pick_into_basket(
    env: UnisisBaseEnv,
    *,
    object_name: str,
    basket_name: str,
    region: str = "contain_region",
    xy_tolerance: float = 0.06,
    z_min_above_basket: float = -0.05,
    z_max_above_basket: float = 0.25,
) -> dict[str, Any]:
    """
    Success when the object center lies inside the placement region volume.

    Uses the same MJCF site / container-volume engines as put_into_region,
    not the container entity origin.
    """
    try:
        obj_pos = _as_xyz(get_object_position(env, object_name))
        container_pos = _as_xyz(get_object_position(env, basket_name))
    except Exception as exc:
        return {
            "success": False,
            "reason": "POSE_UNAVAILABLE",
            "message": str(exc),
        }

    region_info = _resolve_placement_region(
        env,
        object_name=object_name,
        container_name=basket_name,
        region=region,
    )
    if region_info is not None:
        object_mesh = extract_entity_trimesh(
            env.require_entity(object_name), prefer_visual=True
        )
        obj_half = 0.5 * (
            np.asarray(object_mesh.bounds[1]) - np.asarray(object_mesh.bounds[0])
        )
        margin = np.maximum(obj_half * 0.35, np.array([0.015, 0.015, 0.02]))
        inside, local = _point_in_oriented_box(
            obj_pos,
            center=region_info["center_pos"],
            quat_wxyz=region_info["quat_wxyz"],
            half_size=region_info["half_size"],
            margin=margin,
        )
        xy_dist = float(np.linalg.norm(local[:2]))
        z_rel = float(local[2])
        success = inside
        reason = "OK" if success else "NOT_IN_REGION"
        if not success:
            overshoot = np.abs(local) - (
                region_info["half_size"] + margin
            )
            if float(overshoot[0]) > 0 or float(overshoot[1]) > 0:
                reason = "XY_OFFSET"
            elif float(overshoot[2]) > 0:
                reason = "Z_OFFSET"
        return {
            "success": success,
            "reason": reason,
            "object_name": object_name,
            "basket_name": basket_name,
            "region": region,
            "xy_distance_m": xy_dist,
            "z_relative_m": z_rel,
            "object_pos": obj_pos.tolist(),
            "basket_pos": container_pos.tolist(),
            "region_center": region_info["center_pos"].tolist(),
            "region_half_size": region_info["half_size"].tolist(),
            "region_source": region_info["source"],
            "check_method": "placement_region",
        }

    legacy = _legacy_entity_center_check(
        obj_pos,
        container_pos,
        xy_tolerance=xy_tolerance,
        z_min_above_basket=z_min_above_basket,
        z_max_above_basket=z_max_above_basket,
    )
    return {
        **legacy,
        "object_name": object_name,
        "basket_name": basket_name,
        "region": region,
        "object_pos": obj_pos.tolist(),
        "basket_pos": container_pos.tolist(),
    }
