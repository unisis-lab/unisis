from __future__ import annotations

import numpy as np

from ..grasp.geometry import normalize, quat_to_rotmat_wxyz, to_numpy
from .base import BasePlacementRegionEngine
from .geometry import (
    parse_axis_spec,
    placement_point_from_box_region,
    transform_points,
)
from .models import PlacementContext, PlacementRegionCandidate


class ContainerVolumeRegionEngine(BasePlacementRegionEngine):
    """Generate approximate accessible inner regions from target geometry."""

    name = "container_volume"

    def __init__(self, *, wall_margin_ratio: float = 0.08):
        self.wall_margin_ratio = float(wall_margin_ratio)

    def _generate_raw_candidates(
        self,
        object_mesh,
        target_mesh,
        context: PlacementContext,
    ) -> list[PlacementRegionCandidate]:
        if context.relation != "in":
            return []

        placement_kwargs = dict(context.metadata.get("placement_kwargs", {}))
        clearance = float(placement_kwargs.get("clearance", 0.005))
        bottom_clearance = float(placement_kwargs.get("bottom_clearance", 0.01))
        xy_offset = to_numpy(placement_kwargs.get("xy_offset", (0.0, 0.0))).reshape(-1)
        if xy_offset.shape != (2,):
            raise ValueError("placement_kwargs['xy_offset'] must have shape (2,).")

        bounds = np.asarray(target_mesh.bounds, dtype=np.float64)
        extents = bounds[1] - bounds[0]
        if np.any(extents <= 0.0):
            return []

        object_bounds = np.asarray(object_mesh.bounds, dtype=np.float64)
        object_extents = object_bounds[1] - object_bounds[0]
        margin = np.maximum(
            np.full(3, clearance, dtype=np.float64),
            extents * self.wall_margin_ratio,
        )
        inner_min = bounds[0] + margin
        inner_max = bounds[1] - margin
        inner_min[:2] += 0.5 * object_extents[:2]
        inner_max[:2] -= 0.5 * object_extents[:2]
        if np.any(inner_max <= inner_min):
            return []

        center_local = 0.5 * (inner_min + inner_max)
        half_size = 0.5 * (inner_max - inner_min)
        clamped_offset = np.clip(
            xy_offset,
            -np.maximum(half_size[:2], 0.0),
            np.maximum(half_size[:2], 0.0),
        )

        target_rot = quat_to_rotmat_wxyz(context.target_quat_wxyz)
        center_pos = transform_points(
            context.target_pos,
            context.target_quat_wxyz,
            center_local[None, :],
        )[0]
        region_quat = context.target_quat_wxyz.copy()
        placement_point = placement_point_from_box_region(
            center_pos=center_pos,
            quat_wxyz=region_quat,
            half_size=half_size,
            relation=context.relation,
            clearance=clearance,
            bottom_clearance=bottom_clearance,
            xy_offset=clamped_offset,
        )

        approach_axis_spec = placement_kwargs.get("approach_axis")
        if approach_axis_spec is not None:
            approach_dir = parse_axis_spec(approach_axis_spec, region_quat)
        else:
            opening_axis_local = _infer_opening_axis_local(target_mesh)
            approach_dir = -(target_rot @ opening_axis_local)
        approach_dir = normalize(approach_dir)

        volume = float(np.prod(np.maximum(2.0 * half_size, 0.0)))
        return [
            PlacementRegionCandidate(
                center_pos=center_pos,
                quat_wxyz=region_quat,
                half_size=half_size,
                placement_point=placement_point,
                approach_dir=approach_dir,
                relation=context.relation,
                score=1.0 + volume,
                source=self.name,
                label="approx_inner_volume",
                metadata={
                    "target_bounds": bounds,
                    "inner_min": inner_min,
                    "inner_max": inner_max,
                    "requested_xy_offset": xy_offset,
                    "clamped_xy_offset": clamped_offset,
                },
            )
        ]


def _infer_opening_axis_local(target_mesh) -> np.ndarray:
    axes = [
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, -1.0, 0.0], dtype=np.float64),
    ]
    bounds = np.asarray(target_mesh.bounds, dtype=np.float64)
    triangles = np.asarray(target_mesh.triangles, dtype=np.float64)
    centers = triangles.mean(axis=1)
    normals = np.asarray(target_mesh.face_normals, dtype=np.float64)
    areas = np.asarray(target_mesh.area_faces, dtype=np.float64)
    extents = bounds[1] - bounds[0]
    scores = []
    for axis in axes:
        axis_index = int(np.argmax(np.abs(axis)))
        side_value = (
            bounds[1, axis_index] if axis[axis_index] > 0 else bounds[0, axis_index]
        )
        tol = max(0.005, 0.08 * float(extents[axis_index]))
        near_side = np.abs(centers[:, axis_index] - side_value) <= tol
        outward = normals @ axis > 0.35
        covered_area = float(np.sum(areas[near_side & outward]))
        prior = -0.01 if axis[2] > 0.0 else 0.0
        scores.append((covered_area + prior, axis))
    return min(scores, key=lambda item: item[0])[1].copy()
