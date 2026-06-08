from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ArticulationContext:
    """Shared configuration for articulation engines."""

    budget: int = 1
    num_waypoints: int = 100
    gripper_width: float | None = None


@dataclass
class ApproachCandidate:
    """Pre-contact push alignment pose (fingertip-middle frame, not EE)."""

    push_center_pos: np.ndarray
    hand_quat: np.ndarray
    push_direction: np.ndarray
    contact_point: np.ndarray
    score: float = 1.0
    source: str = "push"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecuteSpec:
    """Push target in fingertip-middle / grasp-center coordinates."""

    target_push_center: np.ndarray
    target_hand_quat: np.ndarray
    push_direction: np.ndarray
    distance: float
    step_size: float
    control_mode: str = "position_velocity"
    rotation_axis: np.ndarray | None = None
    rotation_axis_point: np.ndarray | None = None
    rotation_angle_rad: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
