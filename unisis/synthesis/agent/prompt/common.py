"""Shared prompt formatting helpers."""

from __future__ import annotations

import json
from typing import Any

from unisis.synthesis.agent.serialize import to_json_safe

COORDINATE_FRAME = (
    "Coordinate frame: world +x and +y are horizontal tabletop axes, +z points upward"
)


def json_block(data: Any, *, compact: bool = True) -> str:
    safe = to_json_safe(data)
    if compact:
        return json.dumps(safe, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(safe, indent=2, ensure_ascii=False)


def round_positions(positions: dict[str, Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for name, pos in positions.items():
        try:
            out[str(name)] = [round(float(x), 2) for x in pos[:3]]
        except (TypeError, ValueError, IndexError):
            continue
    return out


def slim_tunable_params(primitives: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract grasp/lift/place numbers for revise context."""
    out: dict[str, Any] = {}
    for primitive in primitives:
        tool = str(primitive.get("tool", ""))
        params = (
            primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
        )
        if tool == "grasp_object" and params:
            out["grasp"] = {
                k: params[k]
                for k in (
                    "object_name",
                    "grasp_engine",
                    "pregrasp_offset",
                    "world_top_inset",
                )
                if k in params
            }
        elif tool == "move_relative_pose" and params.get("grasped_object_name"):
            out["lift"] = {k: params[k] for k in ("dx", "dy", "dz") if k in params}
        elif tool == "put_into_region" and params:
            out["place"] = {
                k: params[k]
                for k in (
                    "target_object_name",
                    "region",
                    "bottom_clearance",
                    "preplace_offset",
                )
                if k in params
            }
        elif tool == "settle" and params:
            out["settle"] = params.get("steps")
    return out
