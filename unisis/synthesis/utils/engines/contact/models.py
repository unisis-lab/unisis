from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ContactContext:
    """Shared configuration for contact candidate generation."""

    # High-level contact mode, e.g. "axis_to_hole" or "surface_to_surface".
    contact_mode: str = "axis_to_hole"
    # Candidate budget requested from the contact engine.
    budget: int = 8
    # Distance to pull back from the final contact pose when generating the
    # pre-contact pose.
    precontact_offset: float = 0.02
    # Maximum distance allowed for the final contact approach motion.
    max_approach_distance: float = 0.05
    # Current world position of the grasped object.
    grasped_object_pos: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    # Current world orientation of the grasped object in WXYZ quaternion format.
    grasped_object_quat_wxyz: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )
    # Current world position of the target object.
    target_object_pos: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    # Current world orientation of the target object in WXYZ quaternion format.
    target_object_quat_wxyz: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )
    # Positional tolerance used when de-duplicating similar candidates.
    dedup_pos_tol: float = 0.005
    # Rotational tolerance in degrees used when de-duplicating similar candidates.
    dedup_rot_tol_deg: float = 10.0
    # Mode-specific extra settings passed through to the contact engine.
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ContactCandidate:
    """Backend-agnostic contact candidate for assembly-style tasks."""

    object_contact_pos: np.ndarray
    object_contact_quat: np.ndarray
    object_precontact_pos: np.ndarray
    object_precontact_quat: np.ndarray
    approach_dir: np.ndarray
    score: float
    source: str
    label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
