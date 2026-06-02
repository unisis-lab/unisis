from __future__ import annotations

from itertools import product

import numpy as np

from .base import BaseGraspEngine
from .geometry import (
    build_hand_rotmat,
    make_transform,
    merge_trimesh,
    normalize,
    rotmat_to_quat_wxyz,
    transform_point,
)
from .models import GraspCandidate, GraspContext


class WorldCenterUpGraspEngine(BaseGraspEngine):
    """Generate one simple top-down grasp using world-space up/down."""

    name = "world_center_up"
    _WORLD_CLOSING_AXES = {
        "world_x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "world_y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    }

    @classmethod
    def allowed_call_keys(cls) -> set[str]:
        return {"closing_axis", "world_top_inset"}

    def _resolve_world_closing_axis(self, strategy: object) -> np.ndarray:
        strategy_name = str(strategy)
        if strategy_name in self._WORLD_CLOSING_AXES:
            return self._WORLD_CLOSING_AXES[strategy_name].copy()

        # TODO: Support object_x/object_y by projecting the object's local axes
        # into the world horizontal plane.
        # TODO: Support object_short_axis/object_long_axis by choosing from the
        # local XY extents before projecting the selected axis into world space.
        if strategy_name in {
            "object_x",
            "object_y",
            "object_short_axis",
            "object_long_axis",
        }:
            raise ValueError(
                f"WorldCenterUpGraspEngine closing_axis={strategy_name!r} is planned but not implemented yet."
            )

        raise ValueError(
            "WorldCenterUpGraspEngine closing_axis must be one of "
            f"{sorted(self._WORLD_CLOSING_AXES)}."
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
            private_context.get("closing_axis", "world_x")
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
