from __future__ import annotations

import numpy as np

from ..grasp.geometry import merge_trimesh, normalize, transform_dir, transform_point
from .base import BaseShapeEngine
from .models import ShapeContext, ShapeFeature


class ZAlignedShapeEngine(BaseShapeEngine):
    """Interpret the mesh local +Z direction as the primary shape direction."""

    name = "z_axis"

    def __init__(self, feature_point: str = "center") -> None:
        feature_point = str(feature_point).lower()
        if feature_point not in {"center", "top", "bottom"}:
            raise ValueError(
                "ZAlignedShapeEngine feature_point must be 'center', 'top', or 'bottom'."
            )
        self.feature_point = feature_point

    def _extract_raw_features(self, mesh, context: ShapeContext) -> list[ShapeFeature]:
        mesh = merge_trimesh(mesh)
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        local_center = 0.5 * (bounds[0] + bounds[1])
        primary_axis_local = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        feature_center = local_center.copy()
        if self.feature_point == "top":
            feature_center[2] = bounds[1, 2]
        elif self.feature_point == "bottom":
            feature_center[2] = bounds[0, 2]

        world_center = transform_point(
            context.object_pos,
            context.object_quat_wxyz,
            feature_center,
        )
        world_axis = normalize(
            transform_dir(
                context.object_quat_wxyz,
                primary_axis_local,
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
                    "feature_center": feature_center,
                    "feature_point": self.feature_point,
                    "primary_axis_local": primary_axis_local,
                    "bounds": bounds,
                },
            )
        ]
