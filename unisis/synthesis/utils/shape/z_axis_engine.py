from __future__ import annotations

import numpy as np

from ..grasp.geometry import merge_trimesh, normalize, transform_dir, transform_point
from .base import BaseShapeEngine
from .models import ShapeContext, ShapeFeature


class ZAlignedShapeEngine(BaseShapeEngine):
    """Interpret the mesh local +Z direction as the primary shape direction."""

    name = "z_axis"

    def _extract_raw_features(self, mesh, context: ShapeContext) -> list[ShapeFeature]:
        mesh = merge_trimesh(mesh)
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        local_center = 0.5 * (bounds[0] + bounds[1])
        world_center = transform_point(
            context.object_pos,
            context.object_quat_wxyz,
            local_center,
        )
        world_axis = normalize(
            transform_dir(
                context.object_quat_wxyz,
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
            )
        )
        return [
            ShapeFeature(
                center_pos=world_center,
                axis_dir=world_axis,
                score=1.0,
                source=self.name,
                label="local_z_axis",
                metadata={
                    "local_center": local_center,
                    "bounds": bounds,
                },
            )
        ]
