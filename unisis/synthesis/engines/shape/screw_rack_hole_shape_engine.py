from __future__ import annotations

import numpy as np

from ..grasp.geometry import merge_trimesh, normalize, transform_dir, transform_point
from .base import BaseShapeEngine
from .models import ShapeContext, ShapeFeature


class ScrewRackHoleShapeEngine(BaseShapeEngine):
    """Manual hole parser for the screw rack mesh.

    The current implementation keeps the hole centers hard-coded in the rack's
    local frame so we can quickly validate screw-to-rack insertion.
    """

    name = "screw_rack_hole"

    LOCAL_AXIS_DIR = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    LOCAL_HOLE_CENTERS = (
        np.array([0.0, 0.01, -0.04], dtype=np.float64),
        np.array([0.0, 0.01, -0.02], dtype=np.float64),
        np.array([0.0, 0.01, 0.0], dtype=np.float64),
        np.array([0.0, 0.01, 0.02], dtype=np.float64),
        np.array([0.0, 0.01, 0.04], dtype=np.float64),
    )

    def __init__(self, hole_index: int = 2):
        if not 0 <= int(hole_index) < len(self.LOCAL_HOLE_CENTERS):
            raise ValueError(
                f"hole_index must be in [0, {len(self.LOCAL_HOLE_CENTERS) - 1}], "
                f"got {hole_index!r}."
            )
        self.hole_index = int(hole_index)

    def _extract_raw_features(self, mesh, context: ShapeContext) -> list[ShapeFeature]:
        mesh = merge_trimesh(mesh)
        bounds = np.asarray(mesh.bounds, dtype=np.float64)

        local_center = (
            self.LOCAL_HOLE_CENTERS[self.hole_index].astype(np.float64).copy()
        )
        local_axis_dir = normalize(self.LOCAL_AXIS_DIR.astype(np.float64).copy())

        world_center = transform_point(
            context.object_pos,
            context.object_quat_wxyz,
            local_center,
        )
        world_axis = normalize(transform_dir(context.object_quat_wxyz, local_axis_dir))

        return [
            ShapeFeature(
                center_pos=world_center,
                axis_dir=world_axis,
                score=1.0,
                source=self.name,
                label=f"manual_screw_rack_hole_{self.hole_index}",
                metadata={
                    "hole_index": self.hole_index,
                    "local_center": local_center,
                    "local_axis_dir": local_axis_dir,
                    "local_hole_centers": np.stack(self.LOCAL_HOLE_CENTERS, axis=0),
                    "bounds": bounds,
                },
            )
        ]
