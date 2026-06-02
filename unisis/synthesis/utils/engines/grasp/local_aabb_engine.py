from __future__ import annotations

import numpy as np

from .base import BaseGraspEngine
from .geometry import (
    build_hand_rotmat,
    merge_trimesh,
    normalize,
    rotmat_to_quat_wxyz,
)
from .models import GraspCandidate, GraspContext


class LocalAABBGraspEngine(BaseGraspEngine):
    """Generate grasp candidates from a local axis-aligned bounding box."""

    name = "local_aabb"
    _DIRECTION_TO_AXIS = {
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
            "local_aabb_approach_rotation_deg",
            "local_aabb_center_offset",
            "local_aabb_direction",
            "local_aabb_surface_offset",
        }

    def _generate_raw_candidates(
        self,
        mesh,
        common_context: GraspContext,
        private_context: dict[str, object] | None = None,
    ) -> list[GraspCandidate]:
        private_context = dict(private_context or {})
        surface_offset = float(private_context.get("local_aabb_surface_offset", 0.012))
        center_offset = private_context.get("local_aabb_center_offset")
        if center_offset is None:
            center_offset = np.zeros(3, dtype=np.float64)
        else:
            center_offset = np.asarray(center_offset, dtype=np.float64).reshape(-1)
            if center_offset.shape != (3,):
                raise ValueError(
                    "LocalAABBGraspEngine local_aabb_center_offset must have shape (3,)."
                )
        selected_direction = private_context.get("local_aabb_direction")
        if selected_direction is not None:
            selected_direction = str(selected_direction).lower()
            if selected_direction not in self._DIRECTION_TO_AXIS:
                raise ValueError(
                    "LocalAABBGraspEngine local_aabb_direction must be one of "
                    f"{sorted(self._DIRECTION_TO_AXIS)}."
                )
        mesh = merge_trimesh(mesh)
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        local_center = 0.5 * (bounds[0] + bounds[1])
        shifted_local_center = local_center + center_offset
        extents = bounds[1] - bounds[0]
        local_axes = np.eye(3, dtype=np.float64)
        approach_rotation_deg = float(
            private_context.get("local_aabb_approach_rotation_deg", 0.0)
        )

        candidates = []
        for axis_idx in range(3):
            remaining_axes = [idx for idx in range(3) if idx != axis_idx]
            closing_idx = min(remaining_axes, key=lambda idx: extents[idx])
            width = np.clip(
                extents[closing_idx] + common_context.width_clearance,
                common_context.min_gripper_width,
                common_context.max_gripper_width,
            )
            local_face_offset = 0.5 * extents[axis_idx] + surface_offset

            for direction in (-1.0, 1.0):
                direction_name = f"{'+' if direction > 0 else '-'}{'xyz'[axis_idx]}"
                if (
                    selected_direction is not None
                    and direction_name != selected_direction
                ):
                    continue
                local_surface_normal = local_axes[:, axis_idx] * direction
                local_approach = -local_surface_normal
                local_closing = local_axes[:, closing_idx]
                if approach_rotation_deg != 0.0:
                    local_closing = _rotate_about_axis(
                        local_closing,
                        axis=local_approach,
                        angle_rad=np.deg2rad(approach_rotation_deg),
                    )
                    local_closing = normalize(
                        local_closing
                        - local_approach * np.dot(local_closing, local_approach)
                    )
                    width = np.clip(
                        float(np.sum(np.abs(local_closing) * extents))
                        + common_context.width_clearance,
                        common_context.min_gripper_width,
                        common_context.max_gripper_width,
                    )
                grasp_center_local = (
                    shifted_local_center + local_surface_normal * local_face_offset
                )
                vertical_penalty = 0.25 * abs(
                    float(
                        np.dot(
                            local_approach,
                            np.array([0.0, 0.0, 1.0], dtype=np.float64),
                        )
                    )
                )
                score = float(
                    1.5
                    - width / max(common_context.max_gripper_width, 1e-6)
                    - vertical_penalty
                )

                hand_rotmat = build_hand_rotmat(local_approach, local_closing)
                hand_quat = rotmat_to_quat_wxyz(hand_rotmat)
                candidates.append(
                    GraspCandidate(
                        pos=grasp_center_local,
                        rot=hand_quat,
                        width=float(width),
                        score=score,
                        source=self.name,
                        label=(
                            f"local_aabb_axis{axis_idx}_"
                            f"{'neg' if direction < 0 else 'pos'}"
                        ),
                        pregrasp_pos=grasp_center_local
                        - local_approach * common_context.pregrasp_offset,
                        approach_axis=local_approach,
                        closing_axis=normalize(local_closing),
                        metadata={
                            "bounds": bounds,
                            "local_center": local_center,
                            "center_offset": center_offset,
                            "shifted_local_center": shifted_local_center,
                            "extents": extents,
                            "axis_idx": axis_idx,
                            "direction": direction,
                            "direction_name": direction_name,
                            "closing_idx": closing_idx,
                            "surface_offset": surface_offset,
                            "approach_rotation_deg": approach_rotation_deg,
                        },
                    )
                )
        return candidates


def _rotate_about_axis(vec, *, axis, angle_rad: float) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float64)
    axis = normalize(axis)
    return (
        vec * np.cos(angle_rad)
        + np.cross(axis, vec) * np.sin(angle_rad)
        + axis * np.dot(axis, vec) * (1.0 - np.cos(angle_rad))
    )
