"""BBox-aware top-down grasp planning for the realtime Genesis Franka demo."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from unisis.synthesis.utils.engines.grasp import WorldCenterUpGraspEngine
from unisis.synthesis.utils.engines.grasp.geometry import (
    merge_trimesh,
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
)
from unisis.synthesis.utils.engines.grasp.models import GraspContext


@dataclass(frozen=True)
class BBoxGraspPlan:
    identifier: str
    approach_position: np.ndarray
    grasp_position: np.ndarray
    lift_position: np.ndarray
    grasp_center_position: np.ndarray
    rotation_wxyz: np.ndarray
    open_width: float
    close_width: float = 0.0


def _quat_distance_deg(first: np.ndarray, second: np.ndarray) -> float:
    dot = abs(float(np.dot(np.asarray(first, dtype=float), np.asarray(second, dtype=float))))
    return float(np.rad2deg(2.0 * np.arccos(np.clip(dot, -1.0, 1.0))))


def _controlled_rotation(
    grasp_rotation_wxyz: np.ndarray,
    controlled_link_to_grasp_rotation_wxyz: np.ndarray,
) -> np.ndarray:
    """Convert a desired physical-gripper frame into the IK-controlled link frame."""
    grasp_rotation = quat_to_rotmat_wxyz(grasp_rotation_wxyz)
    controlled_to_grasp = quat_to_rotmat_wxyz(controlled_link_to_grasp_rotation_wxyz)
    return rotmat_to_quat_wxyz(grasp_rotation @ controlled_to_grasp.T)


def _closest_symmetric_rotation(
    grasp_rotation_wxyz: np.ndarray,
    current_link_wxyz: np.ndarray,
    controlled_link_to_grasp_rotation_wxyz: np.ndarray,
) -> np.ndarray:
    grasp_rotation = quat_to_rotmat_wxyz(grasp_rotation_wxyz)
    flipped_grasp = rotmat_to_quat_wxyz(grasp_rotation @ np.diag([-1.0, -1.0, 1.0]))
    original_link = _controlled_rotation(grasp_rotation_wxyz, controlled_link_to_grasp_rotation_wxyz)
    flipped_link = _controlled_rotation(flipped_grasp, controlled_link_to_grasp_rotation_wxyz)
    return original_link if _quat_distance_deg(original_link, current_link_wxyz) <= _quat_distance_deg(flipped_link, current_link_wxyz) else flipped_link


def _controlled_link_position(
    grasp_center: np.ndarray,
    rotation_wxyz: np.ndarray,
    controlled_link_to_grasp_center_m: float,
) -> np.ndarray:
    offset = np.array([0.0, 0.0, float(controlled_link_to_grasp_center_m)])
    return np.asarray(grasp_center, dtype=float) - quat_to_rotmat_wxyz(rotation_wxyz) @ offset


def plan_bbox_grasp(
    *,
    identifier: str,
    mesh,
    object_position: np.ndarray,
    object_quaternion_wxyz: np.ndarray,
    current_link_quaternion_wxyz: np.ndarray,
    controlled_link_to_grasp_center_m: float,
    controlled_link_to_grasp_rotation_wxyz: tuple[float, float, float, float] | np.ndarray = (1.0, 0.0, 0.0, 0.0),
    pregrasp_offset_m: float = 0.12,
    lift_offset_m: float = 0.24,
    width_clearance_m: float = 0.008,
    max_gripper_width_m: float = 0.078,
) -> BBoxGraspPlan | None:
    """Plan a synthesis-style top-down grasp aligned to the object's short side."""
    local_mesh = merge_trimesh(mesh)
    local_extents = np.asarray(local_mesh.bounds[1] - local_mesh.bounds[0], dtype=float)
    required_width = float(min(local_extents[0], local_extents[1]) + width_clearance_m)
    if not np.isfinite(required_width) or required_width > max_gripper_width_m:
        return None

    context = GraspContext(
        budget=4,
        object_pos=np.asarray(object_position, dtype=float),
        object_quat_wxyz=np.asarray(object_quaternion_wxyz, dtype=float),
        pregrasp_offset=float(pregrasp_offset_m),
        width_clearance=float(width_clearance_m),
        max_gripper_width=float(max_gripper_width_m),
        min_gripper_width=0.005,
    )
    candidates = []
    engine = WorldCenterUpGraspEngine()
    # A block can tip so that its nominal local short axis becomes vertical.
    # Preserve the synthesis engine's preferred short-axis strategy, then try
    # the other object axes before giving up on an otherwise graspable object.
    for closing_axis in (
        "object_short_axis",
        "object_long_axis",
        "object_x",
        "object_y",
        "world_x",
        "world_y",
    ):
        try:
            candidates = engine.run(
                local_mesh,
                context,
                {"closing_axis": closing_axis, "world_top_inset": 0.02},
            )
        except (ValueError, ModuleNotFoundError):
            candidates = []
        if candidates:
            break
    if not candidates:
        return None

    candidate = candidates[0]
    rotation = _closest_symmetric_rotation(
        candidate.rot,
        current_link_quaternion_wxyz,
        controlled_link_to_grasp_rotation_wxyz,
    )
    grasp_center = np.asarray(candidate.pos, dtype=float)
    approach_center = np.asarray(candidate.pregrasp_pos, dtype=float)
    lift_center = grasp_center + np.array([0.0, 0.0, float(lift_offset_m)])
    return BBoxGraspPlan(
        identifier=str(identifier),
        approach_position=_controlled_link_position(approach_center, rotation, controlled_link_to_grasp_center_m),
        grasp_position=_controlled_link_position(grasp_center, rotation, controlled_link_to_grasp_center_m),
        lift_position=_controlled_link_position(lift_center, rotation, controlled_link_to_grasp_center_m),
        grasp_center_position=grasp_center,
        rotation_wxyz=rotation,
        open_width=required_width,
    )
