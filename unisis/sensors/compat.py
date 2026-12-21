"""No-op sensor stubs and empty output helpers for unsupported backend sensors."""

from __future__ import annotations

from typing import Any


class UnisisNoopSensor:
    """Placeholder handle so Unity / YAML registration can proceed without physics I/O."""

    unisis_noop_sensor: bool = True

    def __init__(self, *, kind: str, reason: str = "") -> None:
        self.kind = str(kind)
        self.reason = str(reason)


def empty_camera_output() -> dict[str, Any]:
    return {"rgb": None, "depth": None}


def empty_tactile_output() -> dict[str, Any]:
    import numpy as np

    return {"displacement": np.zeros((0, 3), dtype=np.float64), "n_probes": 0}
