"""Backend capability warnings and no-op sensor stubs (English logs).

Unsupported YAML sensors must soft-fail at the Unisis layer with an orange
warning, not raise from a backend adapter after create/build has begun.
"""

from __future__ import annotations

import sys
from typing import Any, Set

_ORANGE = "\033[38;5;208m"
_BOLD = "\033[1m"
_RESET = "\033[0m"

_WARNED: Set[str] = set()


def _supports_color(stream: Any = None) -> bool:
    stream = stream if stream is not None else sys.stderr
    return bool(getattr(stream, "isatty", lambda: False)())


def format_orange(message: str) -> str:
    if not _supports_color():
        return message
    return f"{_ORANGE}{_BOLD}{message}{_RESET}"


def log_backend_unsupported(
    feature: str,
    backend: str,
    *,
    detail: str = "",
    once_key: str | None = None,
) -> None:
    """Print an orange English warning about a backend capability gap."""
    key = once_key or f"{backend}:{feature}"
    if key in _WARNED:
        return
    _WARNED.add(key)
    msg = (
        f"[Unisis] WARNING: {feature} is not available on backend={backend!r}."
    )
    if detail:
        msg = f"{msg} {detail}"
    print(format_orange(msg), file=sys.stderr, flush=True)


def backend_supports_tactile(backend: str) -> bool:
    return str(backend or "").strip().lower() == "genesis"


def backend_supports_physics_cameras(backend: str) -> bool:
    """True when the physics backend can produce RGB/depth itself (not Unity-only).

    Currently only Genesis has a real entity/scene camera path. Newton and MuJoCo
    register no-op handles until adapters gain real implementations.
    """
    name = str(backend or "").strip().lower()
    return name == "genesis"


class UnisisNoopSensor:
    """Placeholder handle so Unity / YAML registration can proceed without physics I/O."""

    unisis_noop_sensor: bool = True

    def __init__(self, *, kind: str, reason: str = "") -> None:
        self.kind = str(kind)
        self.reason = str(reason)


def is_noop_sensor(obj: Any) -> bool:
    return bool(getattr(obj, "unisis_noop_sensor", False))


def empty_camera_output() -> dict[str, Any]:
    return {"rgb": None, "depth": None}


def empty_tactile_output() -> dict[str, Any]:
    import numpy as np

    return {"displacement": np.zeros((0, 3), dtype=np.float64), "n_probes": 0}
