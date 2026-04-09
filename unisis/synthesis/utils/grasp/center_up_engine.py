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
        self, mesh, context: GraspContext
    ) -> list[GraspCandidate]:
        mesh = merge_trimesh(mesh)
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        local_center = 0.5 * (bounds[0] + bounds[1])
        extents = bounds[1] - bounds[0]
        local_grasp_center = local_center.copy()
        top_surface_z = bounds[1, 2]
        center_z = local_center[2]
        grasp_ratio = 0.65
        local_grasp_center[2] = center_z + (top_surface_z - center_z) * grasp_ratio

        grasp_center_world = transform_point(
            context.object_pos,
            context.object_quat_wxyz,
            local_grasp_center,
        )

        world_approach = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        world_closing = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        hand_rotmat = build_hand_rotmat(world_approach, world_closing)
        hand_quat = rotmat_to_quat_wxyz(hand_rotmat)

        width = np.clip(
            min(extents[0], extents[1]) + context.width_clearance,
            context.min_gripper_width,
            context.max_gripper_width,
        )

        return [
            GraspCandidate(
                pos=grasp_center_world,
                rot=hand_quat,
                width=float(width),
                score=1.0,
                source=self.name,
                label="center_top_down",
                pregrasp_pos=grasp_center_world
                - world_approach * context.pregrasp_offset,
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
