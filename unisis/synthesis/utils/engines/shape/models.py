from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ShapeContext:
    """Shared configuration for shape feature extraction."""

    object_pos: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    object_quat_wxyz: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ShapeFeature:
    """A parsed shape feature derived from mesh geometry."""

    center_pos: np.ndarray
    axis_dir: np.ndarray
    score: float
    source: str
    label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
