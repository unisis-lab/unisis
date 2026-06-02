from __future__ import annotations

import numpy as np

from ..grasp.geometry import rotmat_to_quat_wxyz
from .base import BasePlacementRegionEngine
from .geometry import WORLD_UP, mesh_to_world, object_footprint_half_extents, to_numpy
from .models import PlacementContext, PlacementRegionCandidate


class SupportSurfaceRegionEngine(BasePlacementRegionEngine):
    """Generate regions from upward-facing target support surfaces."""

    name = "support_surface"

    def __init__(self, *, max_tilt_deg: float = 25.0, height_tol: float = 0.035):
        self.max_tilt_deg = float(max_tilt_deg)
        self.height_tol = float(height_tol)

    def _generate_raw_candidates(
        self,
        object_mesh,
        target_mesh,
        context: PlacementContext,
    ) -> list[PlacementRegionCandidate]:
        if context.relation != "on":
            return []

        placement_kwargs = dict(context.metadata.get("placement_kwargs", {}))
        clearance = float(placement_kwargs.get("clearance", 0.005))
        xy_offset = to_numpy(placement_kwargs.get("xy_offset", (0.0, 0.0))).reshape(-1)
        if xy_offset.shape != (2,):
            raise ValueError("placement_kwargs['xy_offset'] must have shape (2,).")

        mesh_world = mesh_to_world(
            target_mesh,
            context.target_pos,
            context.target_quat_wxyz,
        )
        face_normals = np.asarray(mesh_world.face_normals, dtype=np.float64)
        triangles = np.asarray(mesh_world.triangles, dtype=np.float64)
        centers = triangles.mean(axis=1)
        up_dot = face_normals @ WORLD_UP
        normal_threshold = float(np.cos(np.deg2rad(self.max_tilt_deg)))
        upward = up_dot >= normal_threshold
        if not np.any(upward):
            return []

        upward_centers = centers[upward]
        max_height = float(np.max(upward_centers[:, 2]))
        top_mask = upward & (centers[:, 2] >= max_height - self.height_tol)
        if not np.any(top_mask):
            return []

        vertices = triangles[top_mask].reshape(-1, 3)
        xy_min = vertices[:, :2].min(axis=0)
        xy_max = vertices[:, :2].max(axis=0)
        xy_center = 0.5 * (xy_min + xy_max)
        half_xy = 0.5 * (xy_max - xy_min)
        object_half_xy = object_footprint_half_extents(object_mesh)
        available_half_xy = half_xy - object_half_xy - clearance
        if np.any(available_half_xy < -0.005):
            return []

        clamped_offset = np.clip(
            xy_offset,
            -np.maximum(available_half_xy, 0.0),
            np.maximum(available_half_xy, 0.0),
        )
        center_pos = np.array(
            [xy_center[0], xy_center[1], max_height], dtype=np.float64
        )
        placement_point = np.array(
            [
                xy_center[0] + clamped_offset[0],
                xy_center[1] + clamped_offset[1],
                max_height + clearance,
            ],
            dtype=np.float64,
        )
        quat_wxyz = rotmat_to_quat_wxyz(np.eye(3, dtype=np.float64))
        half_size = np.array([half_xy[0], half_xy[1], 0.0025], dtype=np.float64)
        area = float(max(0.0, 4.0 * half_xy[0] * half_xy[1]))
        flatness = float(np.mean(up_dot[top_mask]))

        return [
            PlacementRegionCandidate(
                center_pos=center_pos,
                quat_wxyz=quat_wxyz,
                half_size=half_size,
                placement_point=placement_point,
                approach_dir=-WORLD_UP.copy(),
                relation=context.relation,
                score=1.0 + area + flatness,
                source=self.name,
                label="top_support_surface",
                metadata={
                    "support_height": max_height,
                    "support_xy_min": xy_min,
                    "support_xy_max": xy_max,
                    "available_half_xy": available_half_xy,
                    "requested_xy_offset": xy_offset,
                    "clamped_xy_offset": clamped_offset,
                },
            )
        ]
