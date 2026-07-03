from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class StepEvalContext:
    """Mutable state carried across steps within one pick-place run."""

    source_object: str
    basket_object: str
    baseline_object_z: float | None = None
    pre_lift_object_z: float | None = None
    checks: list[dict[str, Any]] = field(default_factory=list)
