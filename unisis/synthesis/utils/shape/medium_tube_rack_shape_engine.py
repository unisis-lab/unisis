from __future__ import annotations

import numpy as np

from ..grasp.geometry import merge_trimesh, normalize, transform_dir, transform_point
from .base import BaseShapeEngine
from .models import ShapeContext, ShapeFeature


class MediumTubeRackShapeEngine(BaseShapeEngine):
    """Special-case shape parser for `medium_tube_and_rack.glb`.

    The local feature center and primary direction are intentionally hard-coded so
    they can be tuned quickly while debugging this specific rack mesh.
    """

    name = "medium_tube_rack"

    # Tune these two values by hand for the rack mesh.
    LOCAL_CENTER = np.array([-0.01, 0.11, 0.045], dtype=np.float64)
    LOCAL_AXIS_DIR = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _extract_raw_features(self, mesh, context: ShapeContext) -> list[ShapeFeature]:
        mesh = merge_trimesh(mesh)
        bounds = np.asarray(mesh.bounds, dtype=np.float64)

        local_center = self.LOCAL_CENTER.astype(np.float64).copy()
        local_axis_dir = normalize(self.LOCAL_AXIS_DIR.astype(np.float64).copy())

        world_center = transform_point(
            context.object_pos,
            context.object_quat_wxyz,
            local_center,
        )
        world_axis = normalize(
            transform_dir(
                context.object_quat_wxyz,
                local_axis_dir,
            )
        )

        return [
            ShapeFeature(
                center_pos=world_center,
                axis_dir=world_axis,
                score=1.0,
                source=self.name,
                label="manual_rack_feature",
                metadata={
                    "local_center": local_center,
                    "local_axis_dir": local_axis_dir,
                    "bounds": bounds,
                },
            )
        ]
