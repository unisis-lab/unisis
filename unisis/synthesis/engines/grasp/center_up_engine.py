from __future__ import annotations

import numpy as np

from .base import BaseGraspEngine
from .geometry import (
    build_hand_rotmat,
    merge_trimesh,
    normalize,
    rotmat_to_quat_wxyz,
    transform_point,
)
from .models import GraspCandidate, GraspContext


class CenterUpGraspEngine(BaseGraspEngine):
    """Generate one simple top-down grasp inside the upper half of the object."""

    name = "center_up"

    def _generate_raw_candidates(
        self,
        mesh,
        common_context: GraspContext,
        private_context: dict[str, object] | None = None,
    ) -> list[GraspCandidate]:
        mesh = merge_trimesh(mesh)
        # Bounding box corners: [[min_x, min_y, min_z], [max_x, max_y, max_z]].
        # The input mesh is assumed to still be in the object's local frame.
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        # Bounding-box center used as the reference point for the grasp.
        local_center = 0.5 * (bounds[0] + bounds[1])
        # Bounding-box extents [size_x, size_y, size_z], later used to estimate
        # a simple gripper width.
        extents = bounds[1] - bounds[0]
        local_grasp_center = local_center.copy()
        # Z coordinate of the top surface in the local frame.
        top_surface_z = bounds[1, 2]
        # Z coordinate of the geometric center in the local frame.
        center_z = local_center[2]
        # Relative position of the grasp point along the segment from center to
        # top surface. 0.0 stays at center, 1.0 reaches the top surface.
        # 0.65 keeps the point near the top while still remaining inside.
        grasp_ratio = 0.65
        local_grasp_center[2] = center_z + (top_surface_z - center_z) * grasp_ratio

        # Transform the local grasp point into world coordinates.
        grasp_center_world = transform_point(
            common_context.object_pos,
            common_context.object_quat_wxyz,
            local_grasp_center,
        )

        # Use a fixed top-down grasp pose: the hand approaches along world -Z.
        world_approach = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        # Use a fixed horizontal closing axis for a simple API smoke test.
        world_closing = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        hand_rotmat = build_hand_rotmat(world_approach, world_closing)
        hand_quat = rotmat_to_quat_wxyz(hand_rotmat)

        # Estimate a gripper width from the smaller horizontal extent and add a
        # small clearance margin, then clamp it to the supported width range.
        width = np.clip(
            min(extents[0], extents[1]) + common_context.width_clearance,
            common_context.min_gripper_width,
            common_context.max_gripper_width,
        )

        return [
            GraspCandidate(
                pos=grasp_center_world,
                rot=hand_quat,
                width=float(width),
                score=1.0,
                source=self.name,
                is_world_frame=True,
                label="center_top_down",
                # Move backward along -approach. Since approach = -Z, the
                # pregrasp position ends up directly above the grasp point.
                pregrasp_pos=grasp_center_world
                - world_approach * common_context.pregrasp_offset,
                approach_axis=world_approach,
                closing_axis=normalize(world_closing),
                metadata={
                    "local_center": local_center,
                    "local_grasp_center": local_grasp_center,
                    "extents": extents,
                    "top_surface_z": top_surface_z,
                    "grasp_ratio": grasp_ratio,
                },
            )
        ]
