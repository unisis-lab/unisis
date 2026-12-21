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

    @classmethod
    def allowed_call_keys(cls) -> set[str]:
        return {
            "surface_sample_count",
            "surface_candidate_count",
            "surface_fixed_width",
            "surface_inset",
        }

    def _generate_raw_candidates(
        self,
        mesh,
        common_context: GraspContext,
        private_context: dict[str, object] | None = None,
    ) -> list[GraspCandidate]:
        private_context = dict(private_context or {})
        surface_sample_count = int(private_context.get("surface_sample_count", 200))
        surface_candidate_count = int(
            private_context.get("surface_candidate_count", 64)
        )
        surface_fixed_width = float(private_context.get("surface_fixed_width", 0.055))
        surface_inset = float(private_context.get("surface_inset", 0.008))
        trimesh = _require_trimesh()
        mesh = merge_trimesh(mesh)
        if mesh.faces.shape[0] == 0:
            return []

        rng = np.random.default_rng(common_context.random_seed)
        sample_count = max(surface_sample_count, surface_candidate_count)
        points_local, face_idx = trimesh.sample.sample_surface(
            mesh, sample_count, seed=common_context.random_seed
        )
        normals_local = mesh.face_normals[np.asarray(face_idx, dtype=np.int64)]

        candidate_indices = rng.choice(
            sample_count,
            size=min(surface_candidate_count, sample_count),
            replace=False,
        )

        candidates = []
        width = float(
            np.clip(
                surface_fixed_width,
                common_context.min_gripper_width,
                common_context.max_gripper_width,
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
                + approach_local * surface_inset
            )
            world_approach = normalize(
                transform_dir(common_context.object_quat_wxyz, approach_local)
            )
            world_closing = normalize(
                transform_dir(common_context.object_quat_wxyz, closing_local)
            )
            grasp_center_world = transform_point(
                common_context.object_pos,
                common_context.object_quat_wxyz,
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
                    is_world_frame=True,
                    label=f"surface_{candidate_idx}",
                    pregrasp_pos=grasp_center_world
                    - world_approach * common_context.pregrasp_offset,
                    approach_axis=world_approach,
                    closing_axis=world_closing,
                    metadata={"surface_index": int(candidate_idx)},
                )
            )
        return candidates
