"""
Round scene-state floats before Unity wire JSON to cut payload size and parse cost.
Unity consumes float32; full Python float precision is unnecessary for visuals.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional

POSE_DECIMALS = 4
QUAT_DECIMALS = 5
COLOR_DECIMALS = 4
DEFAULT_FLOAT_DECIMALS = 4

_POSE_KEYS = frozenset(
    {
        "position",
        "init_pos",
        "scene_origin_x",
        "scene_origin_y",
        "scene_origin_z",
    }
)
_QUAT_KEYS = frozenset({"rotation", "init_quat"})
_COLOR_KEYS = frozenset({"color"})


def _decimals_for_key(key: Optional[str]) -> int:
    if key is None:
        return DEFAULT_FLOAT_DECIMALS
    k = key.strip().lower().replace("-", "_")
    if k in _POSE_KEYS:
        return POSE_DECIMALS
    if k in _QUAT_KEYS:
        return QUAT_DECIMALS
    if k in _COLOR_KEYS:
        return COLOR_DECIMALS
    return DEFAULT_FLOAT_DECIMALS


def _round_float(value: float, decimals: int) -> float:
    return round(float(value), decimals)


def round_state_for_wire(value: Any, key: Optional[str] = None) -> Any:
    """Recursively round floats in scene-state payloads (dicts/lists)."""
    if isinstance(value, Mapping):
        return {k: round_state_for_wire(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        decimals = _decimals_for_key(key)
        out = []
        for item in value:
            if isinstance(item, bool):
                out.append(item)
            elif isinstance(item, int) and not isinstance(item, bool):
                out.append(item)
            elif isinstance(item, float):
                out.append(_round_float(item, decimals))
            else:
                out.append(round_state_for_wire(item, key))
        return out
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return _round_float(value, _decimals_for_key(key))
    return value


def serialize_scene_state(state: Dict[str, Any]) -> str:
    """Serialize scene state JSON line for Unity TCP sync."""
    rounded = round_state_for_wire(state)
    return json.dumps(rounded, separators=(",", ":")) + "\n"
