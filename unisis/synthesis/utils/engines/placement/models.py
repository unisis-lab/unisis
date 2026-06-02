from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PlacementContext:
    """Shared configuration for placement region generation."""

    relation: str
    budget: int = 1
    target_object_name: str | None = None
    target_site_name: str | None = None
    target_link_name: str | None = None
    region_name: str | None = None
    object_pos: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    object_quat_wxyz: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )
    target_pos: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    target_quat_wxyz: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )
    object_mesh_bounds: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlacementRegionCandidate:
    """Backend-agnostic candidate region for placement primitives."""

    center_pos: np.ndarray
    quat_wxyz: np.ndarray
    half_size: np.ndarray | None
    placement_point: np.ndarray
    approach_dir: np.ndarray
    relation: str
    score: float
    source: str
    label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
