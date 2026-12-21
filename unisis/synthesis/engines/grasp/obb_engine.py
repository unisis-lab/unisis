from __future__ import annotations

import numpy as np

from .base import BaseGraspEngine
from .geometry import (
    build_hand_rotmat,
    merge_trimesh,
    normalize,
    rotmat_to_quat_wxyz,
    transform_dir,
    transform_point,
)
from .models import GraspCandidate, GraspContext


class OBBGraspEngine(BaseGraspEngine):
    """Generate grasp candidates from an oriented bounding box."""

    name = "obb"

    @classmethod
    def allowed_call_keys(cls) -> set[str]:
        return {"obb_surface_offset"}

    def _generate_raw_candidates(
        self,
        mesh,
        common_context: GraspContext,
        private_context: dict[str, object] | None = None,
    ) -> list[GraspCandidate]:
        private_context = dict(private_context or {})
        obb_surface_offset = float(private_context.get("obb_surface_offset", 0.012))
        mesh = merge_trimesh(mesh)
        obb = mesh.bounding_box_oriented
        obb_tf = np.asarray(obb.primitive.transform, dtype=np.float64)
        obb_extents = np.asarray(obb.primitive.extents, dtype=np.float64)
        obb_center = obb_tf[:3, 3]
        obb_axes = np.asarray(obb_tf[:3, :3], dtype=np.float64)

        candidates = []
        for axis_idx in range(3):
            remaining_axes = [idx for idx in range(3) if idx != axis_idx]
            closing_idx = min(remaining_axes, key=lambda idx: obb_extents[idx])
            width = np.clip(
                obb_extents[closing_idx] + common_context.width_clearance,
                common_context.min_gripper_width,
                common_context.max_gripper_width,
            )
            local_face_offset = 0.5 * obb_extents[axis_idx] + obb_surface_offset

            for direction in (-1.0, 1.0):
                local_surface_normal = obb_axes[:, axis_idx] * direction
                local_closing = obb_axes[:, closing_idx]
                grasp_center_local = (
                    obb_center + local_surface_normal * local_face_offset
                )

                world_surface_normal = normalize(
                    transform_dir(common_context.object_quat_wxyz, local_surface_normal)
                )
                world_approach = -world_surface_normal
                world_closing = normalize(
                    transform_dir(common_context.object_quat_wxyz, local_closing)
                )
                grasp_center_world = transform_point(
                    common_context.object_pos,
                    common_context.object_quat_wxyz,
                    grasp_center_local,
                )
                vertical_penalty = 0.25 * abs(
                    float(
                        np.dot(
                            world_approach,
                            np.array([0.0, 0.0, 1.0], dtype=np.float64),
                        )
                    )
                )
                score = float(
                    1.5
                    - width / max(common_context.max_gripper_width, 1e-6)
                    - vertical_penalty
                )

                hand_rotmat = build_hand_rotmat(world_approach, world_closing)
                hand_quat = rotmat_to_quat_wxyz(hand_rotmat)
                candidates.append(
                    GraspCandidate(
                        pos=grasp_center_world,
                        rot=hand_quat,
                        width=float(width),
                        score=score,
                        source=self.name,
                        is_world_frame=True,
                        label=f"obb_axis{axis_idx}_{'neg' if direction < 0 else 'pos'}",
                        pregrasp_pos=grasp_center_world
                        - world_approach * common_context.pregrasp_offset,
                        approach_axis=world_approach,
                        closing_axis=world_closing,
                        metadata={"axis_idx": axis_idx},
                    )
                )
        return candidates
