from __future__ import annotations

from typing import ClassVar

import numpy as np

from .base import BaseGraspEngine
from .geometry import (
    build_hand_rotmat,
    make_transform,
    merge_trimesh,
    normalize,
    rotmat_to_quat_wxyz,
)
from .local_aabb_engine import (
    _estimate_width_from_closing_axis,
    _parse_axis_vector,
    _project_perpendicular,
    _rotate_about_axis,
)
from .models import GraspCandidate, GraspContext


class WorldAABBGraspEngine(BaseGraspEngine):
    """Generate grasp candidates from a world-axis-aligned bounding box."""

    name = "world_aabb"
    _DIRECTION_TO_AXIS: ClassVar[dict[str, tuple[int, float]]] = {
        "+x": (0, 1.0),
        "-x": (0, -1.0),
        "+y": (1, 1.0),
        "-y": (1, -1.0),
        "+z": (2, 1.0),
        "-z": (2, -1.0),
    }

    @classmethod
    def allowed_call_keys(cls) -> set[str]:
        return {
            "approach_axis",
            "approach_axis_frame",
            "world_aabb_approach_rotation_deg",
            "world_aabb_center_offset",
            "world_aabb_direction",
            "world_aabb_surface_offset",
        }

    def _generate_raw_candidates(
        self,
        mesh,
        common_context: GraspContext,
        private_context: dict[str, object] | None = None,
    ) -> list[GraspCandidate]:
        private_context = dict(private_context or {})
        surface_offset = float(private_context.get("world_aabb_surface_offset", 0.012))
        center_offset = private_context.get("world_aabb_center_offset")
        if center_offset is None:
            center_offset = np.zeros(3, dtype=np.float64)
        else:
            center_offset = np.asarray(center_offset, dtype=np.float64).reshape(-1)
            if center_offset.shape != (3,):
                raise ValueError(
                    "WorldAABBGraspEngine world_aabb_center_offset must have shape (3,)."
                )
        selected_direction = private_context.get("world_aabb_direction")
        if selected_direction is not None:
            selected_direction = str(selected_direction).lower()
            if selected_direction not in self._DIRECTION_TO_AXIS:
                raise ValueError(
                    "WorldAABBGraspEngine world_aabb_direction must be one of "
                    f"{sorted(self._DIRECTION_TO_AXIS)}."
                )

        world_mesh = merge_trimesh(mesh)
        world_mesh.apply_transform(
            make_transform(common_context.object_pos, common_context.object_quat_wxyz)
        )
        bounds = np.asarray(world_mesh.bounds, dtype=np.float64)
        world_center = 0.5 * (bounds[0] + bounds[1])
        shifted_world_center = world_center + center_offset
        extents = bounds[1] - bounds[0]
        world_axes = np.eye(3, dtype=np.float64)
        approach_rotation_deg = float(
            private_context.get("world_aabb_approach_rotation_deg", 0.0)
        )
        pose_approach_override = _parse_world_approach_axis(
            private_context.get("approach_axis"),
            frame=private_context.get("approach_axis_frame", "world"),
        )

        candidates = []
        for axis_idx in range(3):
            remaining_axes = [idx for idx in range(3) if idx != axis_idx]
            closing_idx = min(remaining_axes, key=lambda idx: extents[idx])
            base_width = np.clip(
                extents[closing_idx] + common_context.width_clearance,
                common_context.min_gripper_width,
                common_context.max_gripper_width,
            )
            world_face_offset = 0.5 * extents[axis_idx] + surface_offset

            for direction in (-1.0, 1.0):
                direction_name = f"{'+' if direction > 0 else '-'}{'xyz'[axis_idx]}"
                if (
                    selected_direction is not None
                    and direction_name != selected_direction
                ):
                    continue
                world_surface_normal = world_axes[:, axis_idx] * direction
                motion_approach = -world_surface_normal
                pose_approach = (
                    motion_approach
                    if pose_approach_override is None
                    else pose_approach_override
                )
                world_closing = _resolve_closing_axis(
                    world_axes[:, closing_idx],
                    approach_axis=pose_approach,
                )
                width = base_width
                if pose_approach_override is not None:
                    width = _estimate_width_from_closing_axis(
                        world_closing,
                        extents=extents,
                        common_context=common_context,
                    )
                if approach_rotation_deg != 0.0:
                    world_closing = _rotate_about_axis(
                        world_closing,
                        axis=pose_approach,
                        angle_rad=np.deg2rad(approach_rotation_deg),
                    )
                    world_closing = normalize(
                        world_closing
                        - pose_approach * np.dot(world_closing, pose_approach)
                    )
                    width = _estimate_width_from_closing_axis(
                        world_closing,
                        extents=extents,
                        common_context=common_context,
                    )
                grasp_center_world = (
                    shifted_world_center + world_surface_normal * world_face_offset
                )
                vertical_penalty = 0.25 * abs(
                    float(
                        np.dot(
                            motion_approach,
                            np.array([0.0, 0.0, 1.0], dtype=np.float64),
                        )
                    )
                )
                score = float(
                    1.5
                    - width / max(common_context.max_gripper_width, 1e-6)
                    - vertical_penalty
                )

                hand_rotmat = build_hand_rotmat(pose_approach, world_closing)
                hand_quat = rotmat_to_quat_wxyz(hand_rotmat)
                metadata = {
                    "bounds": bounds,
                    "world_center": world_center,
                    "center_offset": center_offset,
                    "shifted_world_center": shifted_world_center,
                    "extents": extents,
                    "axis_idx": axis_idx,
                    "direction": direction,
                    "direction_name": direction_name,
                    "closing_idx": closing_idx,
                    "surface_offset": surface_offset,
                    "approach_rotation_deg": approach_rotation_deg,
                }
                if pose_approach_override is not None:
                    metadata.update(
                        {
                            "approach_axis_override": True,
                            "approach_axis_frame": str(
                                private_context.get("approach_axis_frame", "world")
                            ).lower(),
                            "requested_approach_axis": private_context.get(
                                "approach_axis"
                            ),
                            "resolved_world_pose_approach_axis": pose_approach,
                            "motion_approach_axis": motion_approach,
                        }
                    )
                candidates.append(
                    GraspCandidate(
                        pos=grasp_center_world,
                        rot=hand_quat,
                        width=float(width),
                        score=score,
                        source=self.name,
                        is_world_frame=True,
                        label=(
                            f"world_aabb_axis{axis_idx}_"
                            f"{'neg' if direction < 0 else 'pos'}"
                        ),
                        pregrasp_pos=grasp_center_world
                        - motion_approach * common_context.pregrasp_offset,
                        approach_axis=pose_approach,
                        closing_axis=normalize(world_closing),
                        metadata=metadata,
                    )
                )
        return candidates


def _parse_world_approach_axis(
    axis_spec: object,
    *,
    frame: object,
) -> np.ndarray | None:
    if axis_spec is None:
        return None

    frame_name = str(frame).strip().lower()
    if frame_name != "world":
        raise ValueError("WorldAABBGraspEngine approach_axis_frame must be 'world'.")
    return normalize(_parse_axis_vector(axis_spec))


def _resolve_closing_axis(closing_axis, *, approach_axis) -> np.ndarray:
    projected = _project_perpendicular(closing_axis, approach_axis)
    if projected is not None:
        return projected

    for fallback_axis in np.eye(3, dtype=np.float64):
        projected = _project_perpendicular(fallback_axis, approach_axis)
        if projected is not None:
            return projected

    raise ValueError("WorldAABBGraspEngine could not resolve a closing axis.")
