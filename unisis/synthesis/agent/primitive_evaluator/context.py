from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PrimitiveEvalContext:
    """Mutable state carried across primitives within one subtask run."""

    source_object: str
    basket_object: str
    placement_plan_primitives: list[dict[str, Any]] = field(default_factory=list)
    baseline_object_z: float | None = None
    pre_lift_object_z: float | None = None
    checks: list[dict[str, Any]] = field(default_factory=list)
