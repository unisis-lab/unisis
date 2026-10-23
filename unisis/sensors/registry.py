"""Resolve RGB camera / tactile adapters by Unisis backend name."""

from __future__ import annotations

from typing import Any

_CAMERA_ADAPTERS: dict[str, Any] = {}
_TACTILE_ADAPTERS: dict[str, Any] = {}


def _load_adapter(name: str) -> Any:
    if name == "genesis":
        from unisis.sensors.adapters import genesis as mod

        return mod
    if name == "newton":
        from unisis.sensors.adapters import newton as mod

        return mod
    if name in ("mujoco", "libero_mujoco"):
        from unisis.sensors.adapters import mujoco as mod

        return mod
    raise KeyError(f"No sensor adapter for backend={name!r}")


def get_camera_adapter(backend: str) -> Any:
    """Return the camera adapter module for ``genesis`` / ``newton`` / ``mujoco`` / ``libero_mujoco``."""
    name = str(backend or "").strip().lower()
    if not name:
        raise KeyError("backend name is empty")
    if name not in _CAMERA_ADAPTERS:
        _CAMERA_ADAPTERS[name] = _load_adapter(name)
    return _CAMERA_ADAPTERS[name]


def get_tactile_adapter(backend: str) -> Any:
    """Return the tactile adapter module for ``genesis`` / ``newton`` / ``mujoco`` / ``libero_mujoco``."""
    name = str(backend or "").strip().lower()
    if not name:
        raise KeyError("backend name is empty")
    if name not in _TACTILE_ADAPTERS:
        _TACTILE_ADAPTERS[name] = _load_adapter(name)
    return _TACTILE_ADAPTERS[name]
