from __future__ import annotations

from typing import Any

import numpy as np

from ...engines.grasp.geometry import make_transform, to_numpy
from ...env.base_env import UnisisBaseEnv
from ..common import not_implemented


def _world_aabb_from_mesh(entity: Any) -> tuple[np.ndarray, np.ndarray] | None:
    if not hasattr(entity, "get_trimesh"):
        return None

    try:
        mesh = entity.get_trimesh(prefer_visual=False)
        pos, quat = entity.get_pose()
        mesh = mesh.copy()
        mesh.apply_transform(make_transform(pos, quat))
        bounds = to_numpy(mesh.bounds)
    except Exception:
        return None

    if bounds.shape != (2, 3):
        return None
    return bounds[0].astype(np.float64), bounds[1].astype(np.float64)


def _world_aabb_from_config(entity: Any) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        pos = to_numpy(entity.get_pos()).reshape(-1)[:3].astype(np.float64)
    except Exception:
        return None

    config = getattr(entity, "config", {}) or {}
    entity_type = str(getattr(entity, "type", "")).lower()

    if entity_type == "box":
        size = config.get("size")
        if size is None:
            return None
        extents = to_numpy(size).reshape(-1)[:3].astype(np.float64)
    elif entity_type == "sphere":
        radius = float(config.get("radius", 0.0))
        extents = np.array([2.0 * radius, 2.0 * radius, 2.0 * radius])
    elif entity_type == "cylinder":
        radius = float(config.get("radius", 0.0))
        height = float(config.get("height", 0.0))
        extents = np.array([2.0 * radius, 2.0 * radius, height])
    else:
        return None

    if extents.shape != (3,) or np.any(extents <= 0.0):
        return None
    half = 0.5 * extents
    return pos - half, pos + half


def _world_aabb(entity: Any) -> tuple[np.ndarray, np.ndarray] | None:
    return _world_aabb_from_mesh(entity) or _world_aabb_from_config(entity)


def is_on_top_of(env: UnisisBaseEnv, object_a: str, object_b: str) -> bool:
    entity_a = env.require_entity(object_a)
    entity_b = env.require_entity(object_b)

    a_bounds = _world_aabb(entity_a)
    b_bounds = _world_aabb(entity_b)
    if a_bounds is None or b_bounds is None:
        return False

    a_min, a_max = a_bounds
    b_min, b_max = b_bounds

    a_height = float(a_max[2] - a_min[2])
    b_height = float(b_max[2] - b_min[2])
    if a_height <= 0.0 or b_height <= 0.0:
        return False

    vertical_gap = float(a_min[2] - b_max[2])
    vertical_tolerance = max(0.005, 0.25 * min(a_height, b_height))
    if abs(vertical_gap) > vertical_tolerance:
        return False

    xy_tolerance = max(0.005, 0.15 * min(a_height, b_height))
    overlap_x = min(a_max[0], b_max[0]) - max(a_min[0], b_min[0])
    overlap_y = min(a_max[1], b_max[1]) - max(a_min[1], b_min[1])
    if overlap_x < -xy_tolerance or overlap_y < -xy_tolerance:
        return False

    a_center = 0.5 * (a_min + a_max)
    b_center = 0.5 * (b_min + b_max)
    footprint_half = 0.5 * (b_max[:2] - b_min[:2]) + xy_tolerance
    center_offset = np.abs(a_center[:2] - b_center[:2])
    return bool(np.all(center_offset <= footprint_half))


def is_inside(env: UnisisBaseEnv, object_a: str, object_b: str) -> bool:
    not_implemented("is_inside")


def is_in_region(env: UnisisBaseEnv, object_name: str, region_name: str) -> bool:
    not_implemented("is_in_region")


def is_in_site_region(
    env: UnisisBaseEnv,
    object_name: str,
    target_object_name: str,
    site_name: str,
) -> bool:
    not_implemented("is_in_site_region")


def is_open(
    env: UnisisBaseEnv, object_name: str, joint_name: str | None = None
) -> bool:
    not_implemented("is_open")


def is_closed(
    env: UnisisBaseEnv, object_name: str, joint_name: str | None = None
) -> bool:
    not_implemented("is_closed")


def is_turned_on(
    env: UnisisBaseEnv, object_name: str, joint_name: str | None = None
) -> bool:
    not_implemented("is_turned_on")
