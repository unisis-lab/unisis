"""Parse ``scene`` YAML fields that only affect the Unity client (offset, click mode, cache profile)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


def unity_visual_offset_from_scene_raw(
    raw: Dict[str, Any],
) -> Optional[Tuple[float, float, float]]:
    off = raw.get("offset")
    if off is None:
        return None
    if isinstance(off, (list, tuple)) and len(off) >= 3:
        try:
            return (float(off[0]), float(off[1]), float(off[2]))
        except (TypeError, ValueError):
            return None
    return None


def unity_click_god_view_from_scene_raw(raw: Dict[str, Any]) -> bool:
    unity = raw.get("unity")
    if isinstance(unity, dict):
        mode = unity.get("click_mode")
        if isinstance(mode, str):
            key = mode.strip().lower().replace("-", "_")
            if key in ("god_view", "godview", "god"):
                return True
        if bool(unity.get("click_god_view") or unity.get("god_view_on_click")):
            return True
    return bool(raw.get("unity_click_god_view") or raw.get("god_view_on_click"))


def unity_sync_port_from_scene_raw(raw: Dict[str, Any]) -> Optional[int]:
    unity = raw.get("unity")
    if isinstance(unity, dict) and unity.get("sync_port") is not None:
        try:
            return int(unity["sync_port"])
        except (TypeError, ValueError):
            return None
    if raw.get("unity_sync_port") is not None:
        try:
            return int(raw["unity_sync_port"])
        except (TypeError, ValueError):
            return None
    return None


def unity_cache_profile_from_scene_raw(raw: Dict[str, Any]) -> Optional[str]:
    from unisis.engine.data.collectors.mesh_cache import sanitize_cache_key

    unity = raw.get("unity")
    if isinstance(unity, dict):
        profile = unity.get("cache_profile") or unity.get("offline_cache_profile")
        if profile:
            return sanitize_cache_key(str(profile))
    profile = raw.get("unity_cache_profile") or raw.get("offline_cache_profile")
    if profile:
        return sanitize_cache_key(str(profile))
    return None


def apply_unity_scene_client_settings(sim: Any, raw: Dict[str, Any]) -> None:
    sim.set_unity_visual_scene_offset(unity_visual_offset_from_scene_raw(raw))
    sim.set_unity_click_god_view(unity_click_god_view_from_scene_raw(raw))
    profile = unity_cache_profile_from_scene_raw(raw)
    port = unity_sync_port_from_scene_raw(raw)
    if profile is not None or port is not None:
        sim.set_unity_scene_cache_meta(cache_profile=profile, sync_port=port)
