"""Sensor registration records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SensorRecord:
    """Registered sensor; config remains mutable for camera pose updates."""

    backend_obj: Any
    config: dict[str, Any]
    kind: str
    entity_idx: int | None = None
    link_idx_local: int | None = None
