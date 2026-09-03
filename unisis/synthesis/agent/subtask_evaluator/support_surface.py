from __future__ import annotations

from typing import Any

import numpy as np

from unisis.synthesis.utils import UnisisBaseEnv
from unisis.synthesis.utils.engines.grasp.geometry import (
    extract_entity_trimesh,
    rotmat_to_quat_wxyz,
    to_numpy,
)
from unisis.synthesis.utils.engines.placement.geometry import WORLD_UP, mesh_to_world

_DEFAULT_MAX_TILT_DEG = 25.0
_DEFAULT_HEIGHT_TOL_M = 0.035
_DEFAULT_Z_HALF_M = 0.05


def resolve_support_surface_region(
    env: UnisisBaseEnv,
    target_object: str,
    *,
    max_tilt_deg: float = _DEFAULT_MAX_TILT_DEG,
    height_tol: float = _DEFAULT_HEIGHT_TOL_M,
    z_half: float = _DEFAULT_Z_HALF_M,
) -> dict[str, Any] | None:
    """Parse the upward-facing top surface of a support object into a region volume."""
    target_entity = env.require_entity(target_object)
    target_mesh = extract_entity_trimesh(target_entity, prefer_visual=True)
    target_pos = target_entity.get_pos()
    target_quat = target_entity.get_quat()

    mesh_world = mesh_to_world(
        target_mesh,
        to_numpy(target_pos).reshape(-1),
        to_numpy(target_quat).reshape(-1),
    )
    face_normals = np.asarray(mesh_world.face_normals, dtype=np.float64)
    triangles = np.asarray(mesh_world.triangles, dtype=np.float64)
    centers = triangles.mean(axis=1)
    up_dot = face_normals @ WORLD_UP
    normal_threshold = float(np.cos(np.deg2rad(max_tilt_deg)))
    upward = up_dot >= normal_threshold
    if not np.any(upward):
        return None

    upward_centers = centers[upward]
    max_height = float(np.max(upward_centers[:, 2]))
    top_mask = upward & (centers[:, 2] >= max_height - height_tol)
    if not np.any(top_mask):
        return None

    vertices = triangles[top_mask].reshape(-1, 3)
    xy_min = vertices[:, :2].min(axis=0)
    xy_max = vertices[:, :2].max(axis=0)
    xy_center = 0.5 * (xy_min + xy_max)
    half_xy = 0.5 * (xy_max - xy_min)
    if np.any(half_xy < 1.0e-4):
        return None

    center_pos = np.array(
        [xy_center[0], xy_center[1], max_height],
        dtype=np.float64,
    )
    half_size = np.array([half_xy[0], half_xy[1], float(z_half)], dtype=np.float64)
    quat_wxyz = rotmat_to_quat_wxyz(np.eye(3, dtype=np.float64))

    return {
        "center_pos": center_pos,
        "quat_wxyz": quat_wxyz,
        "half_size": half_size,
        "source": "subtask_support_surface",
        "label": "top_support_surface",
        "check_method": "subtask_support_surface",
        "metadata": {
            "support_height": max_height,
            "support_xy_min": xy_min.tolist(),
            "support_xy_max": xy_max.tolist(),
        },
    }
