"""Helpers for Unisis backend snapshots (physics + optional control overlay)."""

from __future__ import annotations

from typing import Any

PHYSICS_KEY = "physics"
CONTROL_KEY = "control"
STEP_INDEX_KEY = "step_index"


def is_unisis_backend_snapshot(state: Any) -> bool:
    return isinstance(state, dict) and PHYSICS_KEY in state


def pack_backend_snapshot(
    physics: Any,
    *,
    control: dict[str, list[float]] | None = None,
    step_index: int | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {PHYSICS_KEY: physics}
    if control is not None:
        out[CONTROL_KEY] = control
    if step_index is not None:
        out[STEP_INDEX_KEY] = int(step_index)
    return out


def unpack_backend_snapshot(
    state: Any,
) -> tuple[Any, dict[str, list[float]] | None, int | None]:
    """Return (physics, control_forces, step_index). Legacy SimState passes through."""
    if is_unisis_backend_snapshot(state):
        physics = state[PHYSICS_KEY]
        control = state.get(CONTROL_KEY)
        step_index = state.get(STEP_INDEX_KEY)
        if step_index is None:
            step_index = getattr(physics, "_unisis_captured_step_index", None)
        if control is not None and not isinstance(control, dict):
            control = None
        return physics, control, step_index
    return state, None, getattr(state, "_unisis_captured_step_index", None)
