from __future__ import annotations

from typing import Any

import numpy as np

from .base import BasePlacementRegionEngine
from .geometry import (
    WORLD_UP,
    placement_point_from_box_region,
    raise_placement_point_to_mesh_support,
    to_numpy,
)
from .models import PlacementContext, PlacementRegionCandidate


class PointGoalRegionEngine(BasePlacementRegionEngine):
    """Generate placement regions from an explicit world-space goal point."""

    name = "point_goal"

    def __init__(
        self,
        *,
        max_tilt_deg: float = 25.0,
        snap_goal_to_mesh: bool = True,
        default_half_size: list[float] | tuple[float, float, float] | None = None,
    ):
        self.max_tilt_deg = float(max_tilt_deg)
        self.snap_goal_to_mesh = bool(snap_goal_to_mesh)
        if default_half_size is None:
            default_half_size = [0.1, 0.1, 0.1]
        half = to_numpy(default_half_size).reshape(-1)
        if half.shape != (3,):
            raise ValueError("default_half_size must have shape (3,).")
        self.default_half_size = half.astype(np.float64)

    @classmethod
    def allowed_init_keys(cls) -> frozenset[str]:
        return frozenset({"max_tilt_deg", "snap_goal_to_mesh", "default_half_size"})

    @classmethod
    def allowed_context_keys(cls) -> frozenset[str]:
        return frozenset({"goal_point", "goal_half_size"})

    def _read_point_goal_context(self, context: PlacementContext) -> dict[str, Any]:
        contexts = context.metadata.get("placement_engine_contexts", {})
        if not isinstance(contexts, dict):
            return {}
        point_ctx = contexts.get(self.name, {})
        return point_ctx if isinstance(point_ctx, dict) else {}

    def _parse_goal_point(self, raw: Any) -> np.ndarray | None:
        if raw is None:
            return None
        try:
            point = to_numpy(raw).reshape(-1)[:3]
        except (TypeError, ValueError):
            return None
        if point.shape != (3,):
            return None
        return np.asarray(point, dtype=np.float64)

    def _parse_half_size(self, raw: Any) -> np.ndarray:
        if raw is None:
            return self.default_half_size.copy()
        half = to_numpy(raw).reshape(-1)
        if half.shape != (3,):
            raise ValueError("goal_half_size must have shape (3,).")
        return np.asarray(half, dtype=np.float64)

    def _generate_raw_candidates(
        self,
        object_mesh,
        target_mesh,
        context: PlacementContext,
    ) -> list[PlacementRegionCandidate]:
        del object_mesh
        point_ctx = self._read_point_goal_context(context)
        goal_point = self._parse_goal_point(point_ctx.get("goal_point"))
        if goal_point is None:
            return []

        placement_kwargs = dict(context.metadata.get("placement_kwargs", {}))
        clearance = float(placement_kwargs.get("clearance", 0.005))
        bottom_clearance = float(placement_kwargs.get("bottom_clearance", 0.01))
        half_size = self._parse_half_size(point_ctx.get("goal_half_size"))
        quat_wxyz = to_numpy(context.target_quat_wxyz).reshape(4)
        center_pos = goal_point.copy()
        relation = context.relation

        if relation == "on":
            placement_point = center_pos.copy()
            mesh_snap_debug: dict[str, float | None] = {}
            if self.snap_goal_to_mesh:
                placement_point, mesh_snap_debug = (
                    raise_placement_point_to_mesh_support(
                        placement_point,
                        target_mesh=target_mesh,
                        target_pos=context.target_pos,
                        target_quat_wxyz=context.target_quat_wxyz,
                        center_pos=center_pos,
                        quat_wxyz=quat_wxyz,
                        half_size=half_size,
                        clearance=clearance,
                        max_tilt_deg=self.max_tilt_deg,
                    )
                )
            else:
                placement_point[2] = float(center_pos[2]) + clearance
            approach_dir = -WORLD_UP.copy()
        elif relation == "in":
            placement_point = placement_point_from_box_region(
                center_pos=center_pos,
                quat_wxyz=quat_wxyz,
                half_size=half_size,
                relation=relation,
                clearance=clearance,
                bottom_clearance=bottom_clearance,
                xy_offset=(0.0, 0.0),
            )
            approach_dir = -WORLD_UP.copy()
            mesh_snap_debug = {}
        else:
            return []

        approach_norm = float(np.linalg.norm(approach_dir))
        if approach_norm < 1.0e-8:
            return []

        return [
            PlacementRegionCandidate(
                center_pos=center_pos,
                quat_wxyz=quat_wxyz,
                half_size=half_size,
                placement_point=placement_point,
                approach_dir=approach_dir / approach_norm,
                relation=relation,
                score=3.0,
                source=self.name,
                label="point_goal",
                metadata={
                    "goal_point": goal_point.tolist(),
                    "goal_half_size": half_size.tolist(),
                    "mesh_snap": mesh_snap_debug,
                    "snap_goal_to_mesh": self.snap_goal_to_mesh,
                },
            )
        ]
