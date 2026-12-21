from __future__ import annotations

from itertools import product
from typing import ClassVar

import numpy as np

from .base import BaseGraspEngine
from .geometry import (
    build_hand_rotmat,
    make_transform,
    merge_trimesh,
    normalize,
    rotmat_to_quat_wxyz,
    transform_dir,
    transform_point,
)
from .models import GraspCandidate, GraspContext


class WorldCenterUpGraspEngine(BaseGraspEngine):
    """Generate one simple top-down grasp using world-space up/down."""

    name = "world_center_up"
    _WORLD_CLOSING_AXES: ClassVar[dict[str, np.ndarray]] = {
        "world_x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "world_y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    }
    _OBJECT_CLOSING_AXES: ClassVar[dict[str, np.ndarray]] = {
        "object_x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "object_y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    }
    _OBJECT_EXTENT_CLOSING_AXES: ClassVar[dict[str, str]] = {
        "object_short_axis": "short",
        "object_long_axis": "long",
    }

    @classmethod
    def allowed_call_keys(cls) -> set[str]:
        return {"closing_axis", "world_top_inset"}

    @classmethod
    def _supported_closing_axes(cls) -> list[str]:
        return sorted(
            {
                *cls._WORLD_CLOSING_AXES,
                *cls._OBJECT_CLOSING_AXES,
                *cls._OBJECT_EXTENT_CLOSING_AXES,
            }
        )

    @classmethod
    def _pick_horizontal_local_axis(
        cls,
        local_extents: np.ndarray,
        *,
        object_quat_wxyz: np.ndarray,
        pick: str,
    ) -> np.ndarray:
        local_extents = np.asarray(local_extents, dtype=np.float64)
        horizontal_scores = []
        for axis_index in range(3):
            local_axis = np.zeros(3, dtype=np.float64)
            local_axis[axis_index] = 1.0
            world_axis = transform_dir(object_quat_wxyz, local_axis)
            horizontal_scores.append(float(np.linalg.norm(world_axis[:2])))

        # The mesh's local Z axis is not necessarily its vertical axis. Select
        # the two axes currently closest to the world horizontal plane before
        # comparing their extents, so a near-vertical thickness axis cannot be
        # projected and normalized into an unrelated horizontal direction.
        horizontal_indices = sorted(
            range(3),
            key=lambda axis_index: (-horizontal_scores[axis_index], axis_index),
        )[:2]
        if pick == "short":
            axis_index = min(
                horizontal_indices,
                key=lambda index: (local_extents[index], index),
            )
        elif pick == "long":
            axis_index = max(
                horizontal_indices,
                key=lambda index: (local_extents[index], -index),
            )
        else:
            raise ValueError(f"Unsupported horizontal local axis pick {pick!r}.")
        local_axis = np.zeros(3, dtype=np.float64)
        local_axis[axis_index] = 1.0
        return local_axis

    def _project_local_axis_to_horizontal(
        self,
        local_axis: np.ndarray,
        *,
        object_quat_wxyz: np.ndarray,
        strategy_name: str,
    ) -> np.ndarray:
        world_axis = transform_dir(object_quat_wxyz, local_axis)
        horizontal_axis = world_axis.copy()
        horizontal_axis[2] = 0.0
        if np.linalg.norm(horizontal_axis) < 1e-6:
            raise ValueError(
                f"WorldCenterUpGraspEngine closing_axis={strategy_name!r} "
                "is parallel to world Z and cannot be used for a top-down grasp."
            )
        return normalize(horizontal_axis)

    def _resolve_world_closing_axis(
        self,
        strategy: object,
        *,
        object_quat_wxyz: np.ndarray,
        local_extents: np.ndarray,
    ) -> np.ndarray:
        strategy_name = str(strategy)
        if strategy_name in self._WORLD_CLOSING_AXES:
            return self._WORLD_CLOSING_AXES[strategy_name].copy()

        if strategy_name in self._OBJECT_CLOSING_AXES:
            return self._project_local_axis_to_horizontal(
                self._OBJECT_CLOSING_AXES[strategy_name],
                object_quat_wxyz=object_quat_wxyz,
                strategy_name=strategy_name,
            )

        if strategy_name in self._OBJECT_EXTENT_CLOSING_AXES:
            local_axis = self._pick_horizontal_local_axis(
                local_extents,
                object_quat_wxyz=object_quat_wxyz,
                pick=self._OBJECT_EXTENT_CLOSING_AXES[strategy_name],
            )
            return self._project_local_axis_to_horizontal(
                local_axis,
                object_quat_wxyz=object_quat_wxyz,
                strategy_name=strategy_name,
            )

        raise ValueError(
            "WorldCenterUpGraspEngine closing_axis must be one of "
            f"{self._supported_closing_axes()}."
        )

    def _generate_raw_candidates(
        self,
        mesh,
        common_context: GraspContext,
        private_context: dict[str, object] | None = None,
    ) -> list[GraspCandidate]:
        private_context = dict(private_context or {})
        mesh = merge_trimesh(mesh)
        # Build the local AABB corners and transform them into world space.
        # The final grasp pose is defined entirely with respect to world up/down.
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        local_extents = bounds[1] - bounds[0]
        local_corners = np.asarray(list(product(*zip(bounds[0], bounds[1]))))
        world_corners = np.asarray(
            [
                transform_point(
                    common_context.object_pos,
                    common_context.object_quat_wxyz,
                    local_corner,
                )
                for local_corner in local_corners
            ],
            dtype=np.float64,
        )

        world_bounds = np.vstack([world_corners.min(axis=0), world_corners.max(axis=0)])
        world_center = 0.5 * (world_bounds[0] + world_bounds[1])
        world_extents = world_bounds[1] - world_bounds[0]
        world_mesh = mesh.copy()
        world_mesh.apply_transform(
            make_transform(common_context.object_pos, common_context.object_quat_wxyz)
        )

        # First try a vertical ray through the world-space center. If the center
        # line does not intersect the object, fall back to the nearest surface
        # point near the top-center target.
        ray_origin = np.array(
            [world_center[0], world_center[1], world_bounds[1, 2] + 0.1],
            dtype=np.float64,
        )
        ray_direction = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        hit_locations, _, _ = world_mesh.ray.intersects_location(
            ray_origins=[ray_origin],
            ray_directions=[ray_direction],
        )

        if len(hit_locations) > 0:
            top_contact_world = hit_locations[np.argmax(hit_locations[:, 2])]
        else:
            target_point = np.array(
                [world_center[0], world_center[1], world_bounds[1, 2]],
                dtype=np.float64,
            )
            nearest_points, _, _ = world_mesh.nearest.on_surface([target_point])
            top_contact_world = np.asarray(nearest_points[0], dtype=np.float64)

        # Keep the grasp point strictly below the contacted top surface by a
        # small inset. Allow callers to override the inset explicitly for
        # special scenes; otherwise use a simple size-based heuristic.
        top_inset = private_context.get("world_top_inset")
        if top_inset is None:
            top_inset = min(max(world_extents[2] * 0.1, 0.005), 0.02)
        else:
            top_inset = float(top_inset)
        grasp_center_world = np.asarray(top_contact_world, dtype=np.float64).copy()
        grasp_center_world[2] -= top_inset

        # Use a fixed top-down grasp pose: the hand approaches along world -Z.
        world_approach = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        # Use a configurable horizontal closing axis while keeping the
        # top-down approach fixed in world space.
        world_closing = self._resolve_world_closing_axis(
            private_context.get("closing_axis", "world_x"),
            object_quat_wxyz=common_context.object_quat_wxyz,
            local_extents=local_extents,
        )
        hand_rotmat = build_hand_rotmat(world_approach, world_closing)
        hand_quat = rotmat_to_quat_wxyz(hand_rotmat)

        # Estimate a gripper width from the smaller horizontal extent and add a
        # small clearance margin, then clamp it to the supported width range.
        width = np.clip(
            min(
                world_extents[0],
                world_extents[1],
                local_extents[0],
                local_extents[1],
            )
            + common_context.width_clearance,
            common_context.min_gripper_width,
            common_context.max_gripper_width,
        )

        return [
            GraspCandidate(
                pos=grasp_center_world,
                rot=hand_quat,
                width=float(width),
                score=1.0,
                source=self.name,
                is_world_frame=True,
                label="world_center_top_down",
                # Move backward along -approach. Since approach = -Z, the
                # pregrasp position ends up directly above the grasp point.
                pregrasp_pos=grasp_center_world
                - world_approach * common_context.pregrasp_offset,
                approach_axis=world_approach,
                closing_axis=normalize(world_closing),
                metadata={
                    "world_center": world_center,
                    "world_bounds": world_bounds,
                    "world_extents": world_extents,
                    "top_contact_world": top_contact_world,
                    "local_bounds": bounds,
                    "local_extents": local_extents,
                    "top_inset": top_inset,
                    "closing_axis": private_context.get("closing_axis", "world_x"),
                },
            )
        ]
