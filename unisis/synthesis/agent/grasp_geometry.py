"""Geometric grasp hints for step-level LLM feedback."""

from __future__ import annotations

from typing import Any

import numpy as np

from unisis.synthesis.utils import UnisisBaseEnv
from unisis.synthesis.utils.api.queries.relation_queries import _world_aabb
from unisis.synthesis.utils.api.queries.state_queries import get_eef_pose, get_object_pose
from unisis.synthesis.utils.engines.grasp.geometry import (
    extract_entity_trimesh,
    quat_to_rotmat_wxyz,
    to_numpy,
)


def _eef_yaw_deg(quat_wxyz: Any) -> float:
    rot = quat_to_rotmat_wxyz(to_numpy(quat_wxyz).reshape(-1))
    return float(np.rad2deg(np.arctan2(rot[1, 0], rot[0, 0])))


def _unit_xy(vec3: np.ndarray) -> np.ndarray | None:
    xy = np.asarray(vec3, dtype=np.float64).reshape(-1)[:2]
    norm = float(np.linalg.norm(xy))
    if norm < 1e-8:
        return None
    return xy / norm


def _angle_deg_2d(a: np.ndarray, b: np.ndarray) -> float:
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return float(np.rad2deg(np.arccos(abs(dot))))


def _object_axes_from_mesh(entity: Any, obj_quat: np.ndarray) -> dict[str, Any] | None:
    try:
        mesh = extract_entity_trimesh(entity, prefer_visual=False)
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        local_ext = bounds[1] - bounds[0]
        obj_rot = quat_to_rotmat_wxyz(obj_quat)
        long_dim = 0 if float(local_ext[0]) >= float(local_ext[1]) else 1
        short_dim = 1 - long_dim
        long_axis = obj_rot[:, long_dim]
        short_axis = obj_rot[:, short_dim]
        return {
            "local_extent_xyz_m": [
                float(local_ext[0]),
                float(local_ext[1]),
                float(local_ext[2]),
            ],
            "long_axis_xy": _unit_xy(long_axis),
            "short_axis_xy": _unit_xy(short_axis),
            "long_dim_index": long_dim,
        }
    except Exception:
        return None


def build_grasp_geometry_feedback(
    env: UnisisBaseEnv,
    *,
    object_name: str,
) -> dict[str, Any]:
    entity = env.require_entity(object_name)
    obj_pos, obj_quat = get_object_pose(env, object_name)
    obj_pos = to_numpy(obj_pos).reshape(-1)[:3]
    obj_quat = to_numpy(obj_quat).reshape(-1)
    ee_pos, ee_quat = get_eef_pose(env)
    ee_pos = to_numpy(ee_pos).reshape(-1)[:3]
    ee_quat = to_numpy(ee_quat).reshape(-1)
    ee_rot = quat_to_rotmat_wxyz(ee_quat)

    # Hand frame from build_hand_rotmat: col0=hand_x, col1=closing, col2=approach.
    closing_dir = ee_rot[:, 1]
    jaw_open_dir = ee_rot[:, 0]
    approach_dir = ee_rot[:, 2]

    closing_xy = _unit_xy(closing_dir)
    jaw_open_xy = _unit_xy(jaw_open_dir)

    delta = obj_pos - ee_pos
    xy_offset = float(np.linalg.norm(delta[:2]))
    z_offset = float(delta[2])

    aabb = _world_aabb(entity)
    if aabb is not None:
        mn, mx = aabb
        extents = (mx - mn).astype(np.float64)
        extent_x = float(extents[0])
        extent_y = float(extents[1])
        extent_z = float(extents[2])
    else:
        extent_x = extent_y = extent_z = None

    axis_info = _object_axes_from_mesh(entity, obj_quat)
    angle_close_long = None
    angle_close_short = None
    parallel_to_long = None
    if closing_xy is not None and axis_info is not None:
        long_xy = axis_info.get("long_axis_xy")
        short_xy = axis_info.get("short_axis_xy")
        if long_xy is not None:
            angle_close_long = _angle_deg_2d(closing_xy, long_xy)
            parallel_to_long = angle_close_long < 30.0
        if short_xy is not None:
            angle_close_short = _angle_deg_2d(closing_xy, short_xy)

    hints: list[str] = []
    hints_zh: list[str] = []

    if xy_offset > 0.04:
        hints.append(
            f"Gripper XY offset {xy_offset:.3f}m from object center — tune pregrasp_offset "
            "or world_top_inset."
        )
        hints_zh.append("夹爪水平偏移偏大，调 pregrasp_offset 或 world_top_inset")

    return {
        "object_pos": obj_pos.tolist(),
        "ee_pos": ee_pos.tolist(),
        "ee_yaw_deg": round(_eef_yaw_deg(ee_quat), 1),
        "xy_offset_m": xy_offset,
        "z_offset_m": z_offset,
        "object_extent_xyz_m": [extent_x, extent_y, extent_z]
        if extent_x is not None
        else None,
        "local_extent_xyz_m": axis_info.get("local_extent_xyz_m") if axis_info else None,
        "gripper_closing_dir_xy": closing_xy.tolist() if closing_xy is not None else None,
        "gripper_jaw_open_dir_xy": jaw_open_xy.tolist() if jaw_open_xy is not None else None,
        "gripper_approach_dir": approach_dir.tolist(),
        "object_long_axis_xy": (
            axis_info.get("long_axis_xy").tolist()
            if axis_info and axis_info.get("long_axis_xy") is not None
            else None
        ),
        "angle_closing_vs_long_deg": angle_close_long,
        "angle_closing_vs_short_deg": angle_close_short,
        "gripper_parallel_to_long_edge": parallel_to_long,
        "closing_axis_mode": "object_short_axis",
        "hints": hints,
        "hints_zh": hints_zh,
    }
