from __future__ import annotations

import numpy as np

from ..grasp.geometry import merge_trimesh, normalize, transform_dir, transform_point
from .base import BaseShapeEngine
from .models import ShapeContext, ShapeFeature


class PcaShapeEngine(BaseShapeEngine):
    """Estimate the primary shape direction from mesh vertices using PCA."""

    name = "pca_axis"

    def _extract_raw_features(self, mesh, context: ShapeContext) -> list[ShapeFeature]:
        mesh = merge_trimesh(mesh)
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("PcaShapeEngine expects mesh vertices with shape (N, 3).")
        if vertices.shape[0] < 3:
            raise ValueError("PcaShapeEngine requires at least three vertices.")

        local_center = vertices.mean(axis=0)
        centered_vertices = vertices - local_center
        covariance = (
            centered_vertices.T @ centered_vertices / max(1, vertices.shape[0] - 1)
        )
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        primary_axis_local = normalize(eigenvectors[:, int(np.argmax(eigenvalues))])

        # Keep the sign stable by preferring alignment with local +Z when possible.
        local_z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if np.dot(primary_axis_local, local_z_axis) < 0.0:
            primary_axis_local *= -1.0

        world_center = transform_point(
            context.object_pos,
            context.object_quat_wxyz,
            local_center,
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
                score=float(eigenvalues.max()),
                source=self.name,
                label="pca_primary_axis",
                metadata={
                    "local_center": local_center,
                    "primary_axis_local": primary_axis_local,
                    "eigenvalues": eigenvalues,
                    "eigenvectors": eigenvectors,
                },
            )
        ]
