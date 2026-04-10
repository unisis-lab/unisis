from __future__ import annotations

import numpy as np

from .base import BaseGraspEngine
from .geometry import (
    _require_trimesh,
    build_hand_rotmat,
    merge_trimesh,
    normalize,
    rotmat_to_quat_wxyz,
    transform_dir,
    transform_point,
)
from .models import GraspCandidate, GraspContext


class SurfaceSamplingGraspEngine(BaseGraspEngine):
    """Generate grasp candidates by sampling mesh surfaces."""

    name = "surface_sampling"

    def _generate_raw_candidates(
        self, mesh, context: GraspContext
    ) -> list[GraspCandidate]:
        trimesh = _require_trimesh()
        mesh = merge_trimesh(mesh)
        if mesh.faces.shape[0] == 0:
            return []

        rng = np.random.default_rng(context.random_seed)
        sample_count = max(
            context.surface_sample_count, context.surface_candidate_count
        )
        points_local, face_idx = trimesh.sample.sample_surface(mesh, sample_count)
        normals_local = mesh.face_normals[np.asarray(face_idx, dtype=np.int64)]

        candidate_indices = rng.choice(
            sample_count,
            size=min(context.surface_candidate_count, sample_count),
            replace=False,
        )

        candidates = []
        width = float(
            np.clip(
                context.surface_fixed_width,
                context.min_gripper_width,
                context.max_gripper_width,
            )
        )
        for candidate_idx in candidate_indices:
            normal_local = normalize(normals_local[candidate_idx])
            if np.linalg.norm(normal_local) < 1e-8:
                continue

            tangent_seed = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(np.dot(tangent_seed, normal_local)) > 0.9:
                tangent_seed = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            tangent_a = normalize(np.cross(normal_local, tangent_seed))
            tangent_b = normalize(np.cross(normal_local, tangent_a))
            yaw = rng.uniform(-np.pi, np.pi)
            closing_local = normalize(np.cos(yaw) * tangent_a + np.sin(yaw) * tangent_b)
            approach_local = -normal_local

            grasp_center_local = (
                np.asarray(points_local[candidate_idx], dtype=np.float64)
                + approach_local * context.surface_inset
            )
            world_approach = normalize(
                transform_dir(context.object_quat_wxyz, approach_local)
            )
            world_closing = normalize(
                transform_dir(context.object_quat_wxyz, closing_local)
            )
            grasp_center_world = transform_point(
                context.object_pos,
                context.object_quat_wxyz,
                grasp_center_local,
            )

            hand_rotmat = build_hand_rotmat(world_approach, world_closing)
            hand_quat = rotmat_to_quat_wxyz(hand_rotmat)
            alignment = abs(
                float(
                    np.dot(
                        normalize(normal_local),
                        np.array([0.0, 0.0, 1.0], dtype=np.float64),
                    )
                )
            )
            candidates.append(
                GraspCandidate(
                    pos=grasp_center_world,
                    rot=hand_quat,
                    width=width,
                    score=float(0.4 + 0.6 * (1.0 - alignment)),
                    source=self.name,
                    label=f"surface_{candidate_idx}",
                    pregrasp_pos=grasp_center_world
                    - world_approach * context.pregrasp_offset,
                    approach_axis=world_approach,
                    closing_axis=world_closing,
                    metadata={"surface_index": int(candidate_idx)},
                )
            )
        return candidates
