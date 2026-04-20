from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class GraspContext:
    """Shared configuration for grasp candidate generation.

    Parameters placed at the top level of ``grasp_kwargs`` should map to this
    context. Engine-specific constructor arguments belong under
    ``grasp_kwargs["grasp_engine"][engine_name]`` instead of being added here.
    """

    budget: int = 32
    object_pos: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    object_quat_wxyz: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )
    pregrasp_offset: float = 0.08
    width_clearance: float = 0.01
    max_gripper_width: float = 0.078
    min_gripper_width: float = 0.005
    obb_surface_offset: float = 0.01
    surface_sample_count: int = 200
    surface_candidate_count: int = 80
    surface_fixed_width: float = 0.055
    surface_inset: float = 0.008
    world_top_inset: float | None = None
    random_seed: int = 0
    dedup_pos_tol: float = 0.008
    dedup_rot_tol_deg: float = 12.0
    dedup_width_tol: float = 0.006
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraspCandidate:
    """Backend-agnostic grasp candidate."""

    pos: np.ndarray
    rot: np.ndarray
    width: float
    score: float
    source: str
    is_world_frame: bool = False
    label: str = ""
    pregrasp_pos: np.ndarray | None = None
    approach_axis: np.ndarray | None = None
    closing_axis: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
