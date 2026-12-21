from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np

from ..grasp.geometry import (
    euler_deg_to_quat_wxyz,
    extract_entity_trimesh,
    make_transform,
    normalize,
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
    to_numpy,
)

WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def mesh_to_world(mesh: Any, pos: Any, quat_wxyz: Any) -> Any:
    mesh_world = mesh.copy()
    mesh_world.apply_transform(make_transform(pos, quat_wxyz))
    return mesh_world


def extract_entity_world_trimesh(entity: Any, prefer_visual: bool = True) -> Any:
    mesh = extract_entity_trimesh(entity, prefer_visual=prefer_visual)
    return mesh_to_world(mesh, entity.get_pos(), entity.get_quat())


def transform_points(pos: Any, quat_wxyz: Any, points: Any) -> np.ndarray:
    points_arr = np.asarray(points, dtype=np.float64)
    rot = quat_to_rotmat_wxyz(quat_wxyz)
    return points_arr @ rot.T + to_numpy(pos).reshape(3)


def parse_axis_spec(axis_spec: Any, region_quat_wxyz: Any | None = None) -> np.ndarray:
    if axis_spec is None:
        return WORLD_UP.copy()
    if isinstance(axis_spec, str):
        key = axis_spec.strip().lower()
        sign = -1.0 if key.startswith("-") else 1.0
        key = key[1:] if key[:1] in {"+", "-"} else key
        frame = "world"
        axis_name = key
        if "_" in key:
            frame, axis_name = key.rsplit("_", 1)
        axis_map = {
            "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
            "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
            "z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
        }
        if axis_name not in axis_map:
            raise ValueError(f"Unsupported approach_axis {axis_spec!r}.")
        axis = sign * axis_map[axis_name]
        if frame == "world":
            return axis
        if frame == "region":
            if region_quat_wxyz is None:
                raise ValueError("region_* approach_axis requires a region frame.")
            return quat_to_rotmat_wxyz(region_quat_wxyz) @ axis
        raise ValueError(f"Unsupported approach_axis frame {frame!r}.")

    axis = to_numpy(axis_spec).reshape(-1)
    if axis.shape != (3,):
        raise ValueError("approach_axis vector must have shape (3,).")
    return normalize(axis)


def compute_object_anchor_local(
    object_mesh: Any,
    *,
    object_anchor: str,
) -> np.ndarray:
    bounds = np.asarray(object_mesh.bounds, dtype=np.float64)
    center = 0.5 * (bounds[0] + bounds[1])
    anchor = object_anchor.strip().lower()
    if anchor == "center":
        return center
    if anchor == "bottom_center":
        return np.array([center[0], center[1], bounds[0, 2]], dtype=np.float64)
    raise ValueError(
        "placement_kwargs['object_anchor'] must be 'bottom_center' or 'center'."
    )


def object_footprint_half_extents(object_mesh: Any) -> np.ndarray:
    bounds = np.asarray(object_mesh.bounds, dtype=np.float64)
    extents = bounds[1] - bounds[0]
    return 0.5 * np.maximum(extents[:2], 0.0)


def site_axis_aligned_xy_bounds(
    center_pos: np.ndarray,
    quat_wxyz: np.ndarray,
    half_size: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rot = quat_to_rotmat_wxyz(quat_wxyz)
    center = np.asarray(center_pos, dtype=np.float64).reshape(3)
    half = np.asarray(half_size, dtype=np.float64).reshape(3)
    corners = []
    for sx, sy, sz in product((-1.0, 1.0), repeat=3):
        local = np.array([sx, sy, sz], dtype=np.float64) * half
        corners.append(center + rot @ local)
    corners_arr = np.asarray(corners, dtype=np.float64)
    return corners_arr[:, :2].min(axis=0), corners_arr[:, :2].max(axis=0)


def mesh_max_upward_support_height(
    mesh_world: Any,
    *,
    xy_min: np.ndarray,
    xy_max: np.ndarray,
    max_tilt_deg: float = 25.0,
) -> float | None:
    face_normals = np.asarray(mesh_world.face_normals, dtype=np.float64)
    triangles = np.asarray(mesh_world.triangles, dtype=np.float64)
    centers = triangles.mean(axis=1)
    up_dot = face_normals @ WORLD_UP
    normal_threshold = float(np.cos(np.deg2rad(max_tilt_deg)))
    upward = up_dot >= normal_threshold
    in_xy = (
        (centers[:, 0] >= xy_min[0])
        & (centers[:, 0] <= xy_max[0])
        & (centers[:, 1] >= xy_min[1])
        & (centers[:, 1] <= xy_max[1])
    )
    mask = upward & in_xy
    if not np.any(mask):
        return None
    vertices = triangles[mask].reshape(-1, 3)
    return float(np.max(vertices[:, 2]))


def raise_placement_point_to_mesh_support(
    placement_point: np.ndarray,
    *,
    target_mesh: Any,
    target_pos: Any,
    target_quat_wxyz: Any,
    center_pos: np.ndarray,
    quat_wxyz: np.ndarray,
    half_size: np.ndarray,
    clearance: float,
    max_tilt_deg: float = 25.0,
) -> tuple[np.ndarray, dict[str, float | None]]:
    """Lift an on-relation placement point to the target mesh top inside the site XY footprint.

    LIBERO MJCF sites (e.g. flat_stove cook_region) are often centered on a body origin
    below the visible burner top; using only site half-size then places anchors inside
    collision geometry.
    """
    mesh_world = mesh_to_world(target_mesh, target_pos, target_quat_wxyz)
    xy_min, xy_max = site_axis_aligned_xy_bounds(center_pos, quat_wxyz, half_size)
    mesh_top = mesh_max_upward_support_height(
        mesh_world,
        xy_min=xy_min,
        xy_max=xy_max,
        max_tilt_deg=max_tilt_deg,
    )
    point = np.asarray(placement_point, dtype=np.float64).copy()
    debug: dict[str, float | None] = {"site_placement_z": float(point[2])}
    if mesh_top is None:
        debug["mesh_support_z"] = None
        return point, debug
    debug["mesh_support_z"] = mesh_top
    point[2] = max(point[2], mesh_top + clearance)
    debug["placement_z_after_mesh_snap"] = float(point[2])
    return point, debug


def placement_point_from_box_region(
    *,
    center_pos: np.ndarray,
    quat_wxyz: np.ndarray,
    half_size: np.ndarray,
    relation: str,
    clearance: float,
    bottom_clearance: float,
    xy_offset: Any,
) -> np.ndarray:
    rot = quat_to_rotmat_wxyz(quat_wxyz)
    offset = to_numpy(xy_offset).reshape(-1)
    if offset.shape != (2,):
        raise ValueError("placement_kwargs['xy_offset'] must have shape (2,).")
    point = np.asarray(center_pos, dtype=np.float64).copy()
    point += rot[:, 0] * float(offset[0])
    point += rot[:, 1] * float(offset[1])
    if relation == "on":
        point += rot[:, 2] * (float(half_size[2]) + float(clearance))
    elif relation == "in":
        point -= rot[:, 2] * (float(half_size[2]) - float(bottom_clearance))
    else:
        raise ValueError("relation must be 'in' or 'on'.")
    return point


def quat_from_mjcf_attrs(attrs: dict[str, str], *, compiler_angle: str) -> np.ndarray:
    quat_raw = attrs.get("quat")
    if quat_raw:
        quat = _parse_float_array(quat_raw, expected=4)
        quat = quat / np.linalg.norm(quat)
        return quat

    euler_raw = attrs.get("euler")
    if euler_raw:
        euler = _parse_float_array(euler_raw, expected=3)
        if compiler_angle == "radian":
            euler = np.rad2deg(euler)
        return euler_deg_to_quat_wxyz(euler)

    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def transform_from_mjcf_attrs(
    attrs: dict[str, str],
    *,
    compiler_angle: str,
) -> np.ndarray:
    pos = _parse_float_array(attrs.get("pos", "0 0 0"), expected=3)
    quat = quat_from_mjcf_attrs(attrs, compiler_angle=compiler_angle)
    return make_transform(pos, quat)


def _parse_float_array(raw: str, *, expected: int) -> np.ndarray:
    values = np.fromstring(raw.replace(",", " "), sep=" ", dtype=np.float64)
    if values.shape != (expected,):
        raise ValueError(f"Expected {expected} values, got {raw!r}.")
    return values


def corners_from_bounds(bounds: np.ndarray) -> np.ndarray:
    bounds = np.asarray(bounds, dtype=np.float64)
    return np.asarray(list(product(*zip(bounds[0], bounds[1]))), dtype=np.float64)


def make_region_quat_from_axes(
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    z_axis: np.ndarray,
) -> np.ndarray:
    rot = np.column_stack([normalize(x_axis), normalize(y_axis), normalize(z_axis)])
    return rotmat_to_quat_wxyz(rot)


def normalize_site_region_name(
    region: str | None,
    *,
    target_object_name: str,
) -> str | None:
    """Map LIBERO/BDDL compound region ids to MJCF site names.

    BDDL goals use names like ``wooden_tray_1_contain_region`` while the asset
    site is usually just ``contain_region``.
    """
    if region is None:
        return None
    name = str(region).strip()
    if not name:
        return None
    prefix = f"{target_object_name}_"
    if name.startswith(prefix):
        return name.removeprefix(prefix)
    return name
