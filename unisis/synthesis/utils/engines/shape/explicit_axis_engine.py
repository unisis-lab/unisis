from __future__ import annotations

from typing import Any

import numpy as np

from ..grasp.geometry import merge_trimesh, normalize, transform_dir, transform_point
from .base import BaseShapeEngine
from .models import ShapeContext, ShapeFeature


class ExplicitAxisShapeEngine(BaseShapeEngine):
    """Use a caller-provided local feature point and axis."""

    name = "explicit_axis"

    def __init__(self, local_center: Any, local_axis_dir: Any = (0.0, 0.0, 1.0)):
        center = np.asarray(local_center, dtype=np.float64).reshape(-1)
        axis = np.asarray(local_axis_dir, dtype=np.float64).reshape(-1)
        if center.shape != (3,):
            raise ValueError("local_center must have shape (3,).")
        if axis.shape != (3,):
            raise ValueError("local_axis_dir must have shape (3,).")
        self.local_center = center
        self.local_axis_dir = normalize(axis)

    def _extract_raw_features(
        self,
        mesh: Any,
        context: ShapeContext,
    ) -> list[ShapeFeature]:
        mesh = merge_trimesh(mesh)
        world_center = transform_point(
            context.object_pos,
            context.object_quat_wxyz,
            self.local_center,
        )
        world_axis = normalize(
            transform_dir(context.object_quat_wxyz, self.local_axis_dir)
        )
        return [
            ShapeFeature(
                center_pos=world_center,
                axis_dir=world_axis,
                score=1.0,
                source=self.name,
                label="explicit_local_axis",
                metadata={
                    "local_center": self.local_center.copy(),
                    "local_axis_dir": self.local_axis_dir.copy(),
                    "bounds": np.asarray(mesh.bounds, dtype=np.float64),
                },
            )
        ]
