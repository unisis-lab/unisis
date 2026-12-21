from __future__ import annotations

from typing import Any

import numpy as np

from unisis.synthesis import UnisisBaseEnv
from unisis.synthesis.api.queries.contact_queries import is_ee_link_in_contact
from unisis.synthesis.api.queries.relation_queries import _world_aabb
from unisis.synthesis.api.queries.state_queries import (
    get_eef_pose,
    get_object_pose,
)
from unisis.synthesis.engines.grasp.geometry import (
    extract_entity_trimesh,
    quat_to_rotmat_wxyz,
    to_numpy,
)

_GRASP_TARGET_TOLERANCE_M = 0.02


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

    # Disabled for now: these prescriptive hints can mislead primitive revision.
    # if xy_offset > 0.04:
    #     hints.append(
    #         f"Gripper XY offset {xy_offset:.3f}m from object center."
    #     )
    #     hints_zh.append("Gripper horizontal offset is too large")

    return {
        "object_pos": obj_pos.tolist(),
        "ee_pos": ee_pos.tolist(),
        "ee_yaw_deg": round(_eef_yaw_deg(ee_quat), 1),
        "xy_offset_m": xy_offset,
        "z_offset_m": z_offset,
        "object_extent_xyz_m": [extent_x, extent_y, extent_z]
        if extent_x is not None
        else None,
        "local_extent_xyz_m": axis_info.get("local_extent_xyz_m")
        if axis_info
        else None,
        "gripper_closing_dir_xy": closing_xy.tolist()
        if closing_xy is not None
        else None,
        "gripper_jaw_open_dir_xy": jaw_open_xy.tolist()
        if jaw_open_xy is not None
        else None,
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


def _extract_grasp_target_pos(result: dict[str, Any] | None) -> np.ndarray | None:
    if not isinstance(result, dict):
        return None
    detail = result.get("detail") if isinstance(result.get("detail"), dict) else {}
    target = detail.get("grasp_pos")
    if target is None:
        target = result.get("grasp_pos")
    if target is None:
        return None
    return to_numpy(target).reshape(-1)[:3]


def _check_grasp_target_reached(
    env: UnisisBaseEnv,
    *,
    result: dict[str, Any] | None,
) -> dict[str, Any]:
    target_pos = _extract_grasp_target_pos(result)
    if target_pos is None:
        return {"reached": True}
    ee_pos = to_numpy(get_eef_pose(env)[0]).reshape(-1)[:3]
    distance = float(np.linalg.norm(ee_pos - target_pos))
    return {
        "reached": distance <= _GRASP_TARGET_TOLERANCE_M,
        "ee_target_distance_m": distance,
        "ee_target_tolerance_m": _GRASP_TARGET_TOLERANCE_M,
        "grasp_target_pos": target_pos.tolist(),
    }


def _grasp_failure_message(
    *,
    object_name: str,
    has_ee_contact: bool,
    target_check: dict[str, Any],
    ee_link_name: str,
) -> str:
    parts: list[str] = []
    if has_ee_contact:
        parts.append(
            f"After grasp_object motion completed, end-effector link "
            f"'{ee_link_name}' is in contact with object '{object_name}'."
        )
    if not target_check.get("reached", True):
        distance = target_check.get("ee_target_distance_m")
        tolerance = target_check.get("ee_target_tolerance_m")
        if distance is not None and tolerance is not None:
            parts.append(
                "End-effector did not reach the planned grasp pose "
                f"(distance {float(distance):.4f}m > tolerance {float(tolerance):.4f}m)."
            )
        else:
            parts.append("End-effector did not reach the planned grasp pose.")
    return " ".join(parts)


def evaluate_grasp_object(
    env: UnisisBaseEnv,
    *,
    source: str,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Fingers are still open at check time. EE-link contact / pose checks
    # reflect the end state after both pregrasp travel and cartesian descent
    # have finished.

    ee_link_name = env.require_robot_adapter().get_ee_link_name()
    has_ee_contact = is_ee_link_in_contact(env, source)
    target_check = _check_grasp_target_reached(env, result=result)
    if not target_check["reached"]:
        out = {
            "success": False,
            "reason": "GRASP_CONTACT",
            "message": _grasp_failure_message(
                object_name=source,
                has_ee_contact=has_ee_contact,
                target_check=target_check,
                ee_link_name=ee_link_name,
            ),
            "ee_link_contact": has_ee_contact,
            "ee_link_name": ee_link_name,
            **target_check,
        }
        out["geometry"] = build_grasp_geometry_feedback(env, object_name=source)
        return out
    if has_ee_contact:
        out = {
            "success": False,
            "reason": "GRASP_CONTACT",
            "message": _grasp_failure_message(
                object_name=source,
                has_ee_contact=True,
                target_check=target_check,
                ee_link_name=ee_link_name,
            ),
            "ee_link_contact": True,
            "ee_link_name": ee_link_name,
            **target_check,
        }
        out["geometry"] = build_grasp_geometry_feedback(env, object_name=source)
        return out
    return {
        "success": True,
        "reason": "OK",
        **target_check,
    }
