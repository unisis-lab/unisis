"""
Offline Unity scene cache: manifest + existing per-entity mesh JSON under outputs/render_mesh_data/.

After the first successful materialize, Unity can load ``outputs/render_mesh_data/scenes/<profile>/manifest.json``
without a live Python sync for that profile.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from unisis.engine.data.collectors.mesh_cache import (
    mesh_cache_dir,
    mesh_json_path,
    sanitize_cache_key,
)
from unisis.scene.entities import BaseEntity
from unisis.validation.unity_scene_client import (
    resolve_unity_cache_profile,
    unity_click_god_view_from_scene_raw,
    unity_sync_port_from_scene_raw,
    unity_visual_offset_from_scene_raw,
)

_MANIFEST_VERSION = 1


def scene_manifest_dir(project_root: str, profile: str) -> str:
    safe = sanitize_cache_key(profile)
    return os.path.join(mesh_cache_dir(project_root), "scenes", safe)


def scene_manifest_path(project_root: str, profile: str) -> str:
    return os.path.join(scene_manifest_dir(project_root, profile), "manifest.json")


def manifest_exists(project_root: str, profile: str) -> bool:
    return os.path.isfile(scene_manifest_path(project_root, profile))


def _normalize_color(surface_color: Any) -> Optional[List[float]]:
    if surface_color is None:
        return None
    if isinstance(surface_color, (list, tuple)) and len(surface_color) >= 3:
        rgba = [float(surface_color[i]) for i in range(min(4, len(surface_color)))]
        if len(rgba) == 3:
            rgba.append(1.0)
        return rgba
    return None


def _shape_params_from_entity_cfg(ent: Dict[str, Any]) -> Dict[str, Any]:
    et = str(ent.get("type", "")).lower()
    params: Dict[str, Any] = {}
    if et == "box" and ent.get("size") is not None:
        params["size"] = list(ent["size"])[:3]
    elif et == "sphere" and ent.get("radius") is not None:
        params["radius"] = float(ent["radius"])
    elif et == "cylinder":
        if ent.get("radius") is not None:
            params["radius"] = float(ent["radius"])
        if ent.get("height") is not None:
            params["height"] = float(ent["height"])
    elif et == "plane" and ent.get("size") is not None:
        raw = ent["size"]
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            params["size"] = [float(raw[0]), float(raw[1])]
        elif isinstance(raw, (list, tuple)) and len(raw) >= 1:
            s = float(raw[0])
            params["size"] = [s, s]
    elif et == "mesh":
        fp = ent.get("file")
        if fp:
            params["file"] = str(fp)
        if ent.get("scale") is not None:
            sc = ent["scale"]
            if isinstance(sc, (list, tuple)) and len(sc) >= 3:
                params["scale_vec"] = [float(sc[0]), float(sc[1]), float(sc[2])]
            else:
                params["scale"] = float(sc)
    return params


def _rotation_for_manifest(ent: Dict[str, Any]) -> Optional[List[float]]:
    if "rotation" in ent:
        rot = ent["rotation"]
        if isinstance(rot, (list, tuple)) and len(rot) >= 4:
            return [float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])]
    return None


def _entity_backend_idx(entity: BaseEntity, fallback: int) -> int:
    idx = getattr(entity, "idx", None)
    if idx is not None:
        return int(idx)
    be = getattr(entity, "_backend_entity", None) or getattr(
        entity, "backend_entity", None
    )
    if be is not None and getattr(be, "idx", None) is not None:
        return int(be.idx)
    return int(fallback)


def _resolve_sync_port_for_manifest(raw: Dict[str, Any], sim: Any) -> int:
    port = unity_sync_port_from_scene_raw(raw)
    if port is not None:
        return int(port)
    service = getattr(sim, "_service", None)
    if service is not None:
        svc_port = getattr(service, "port", None)
        if svc_port is not None:
            return int(svc_port)
    return 0


def build_scene_manifest_payload(
    raw: Dict[str, Any],
    *,
    profile: str,
    project_root: str,
    entities_by_id: Dict[str, BaseEntity],
    source_yaml: Optional[str] = None,
    sim: Any = None,
) -> Dict[str, Any]:
    offset = unity_visual_offset_from_scene_raw(raw)
    origin_active = 1 if offset is not None else 0
    ox, oy, oz = offset if offset is not None else (0.0, 0.0, 0.0)

    entity_states: List[Dict[str, Any]] = []
    entity_list = raw.get("entities") or []

    for yaml_idx, ent_cfg in enumerate(entity_list):
        cfg = dict(ent_cfg)
        eid = str(cfg.get("id") or f"entity_{yaml_idx}")
        et = str(cfg.get("type", "box")).lower()
        entity = entities_by_id.get(eid)
        idx = _entity_backend_idx(entity, yaml_idx) if entity is not None else yaml_idx

        state: Dict[str, Any] = {
            "idx": idx,
            "uid": str(idx),
            "name": eid,
            "shape_type": et,
            "shape_params": _shape_params_from_entity_cfg(cfg),
            "tags": [],
        }
        pos = cfg.get("position")
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            state["position"] = [float(pos[0]), float(pos[1]), float(pos[2])]
        rot = _rotation_for_manifest(cfg)
        if rot is not None:
            state["rotation"] = rot
        color = _normalize_color(cfg.get("surface_color"))
        if color is not None:
            state["color"] = color

        if et == "mesh":
            cache_key = sanitize_cache_key(eid)
            rel = os.path.relpath(
                mesh_json_path(project_root, cache_key), project_root
            ).replace("\\", "/")
            if os.path.isfile(mesh_json_path(project_root, cache_key)):
                state["mesh_json_relative"] = rel
            else:
                state["mesh_json_relative"] = rel

        entity_states.append(state)

    sync_port = (
        _resolve_sync_port_for_manifest(raw, sim)
        if sim is not None
        else (unity_sync_port_from_scene_raw(raw) or 0)
    )

    return {
        "version": _MANIFEST_VERSION,
        "profile": sanitize_cache_key(profile),
        "project_root": os.path.abspath(project_root),
        "source_yaml": source_yaml,
        "written_at": datetime.now(timezone.utc).isoformat(),
        "sync_port": int(sync_port),
        "scene_origin_active": origin_active,
        "scene_origin_x": ox,
        "scene_origin_y": oy,
        "scene_origin_z": oz,
        "click_god_view": 1 if unity_click_god_view_from_scene_raw(raw) else 0,
        "entities": entity_states,
    }


def write_scene_manifest(
    project_root: str,
    profile: str,
    payload: Dict[str, Any],
) -> str:
    out_dir = scene_manifest_dir(project_root, profile)
    os.makedirs(out_dir, exist_ok=True)
    path = scene_manifest_path(project_root, profile)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    print(
        f"[UnitySceneCache] Wrote offline manifest ({len(payload.get('entities') or [])} entities): {path}",
        flush=True,
    )
    return path


def export_offline_scene_manifest(
    raw: Dict[str, Any],
    entities_by_id: Dict[str, BaseEntity],
    *,
    project_root: str,
    profile: Optional[str] = None,
    source_yaml: Optional[str] = None,
    sim: Any = None,
) -> Optional[str]:
    """Write manifest.json when ``scene.unity.cache_profile`` is set."""
    profile = profile or resolve_unity_cache_profile(raw)
    if not profile:
        return None
    payload = build_scene_manifest_payload(
        raw,
        profile=profile,
        project_root=project_root,
        entities_by_id=entities_by_id,
        source_yaml=source_yaml,
        sim=sim,
    )
    if int(payload.get("sync_port") or 0) <= 0:
        print(
            "[UnitySceneCache] Skip manifest: no sync port (set scene.unity.sync_port or run with --unity-port)",
            flush=True,
        )
        return None
    return write_scene_manifest(project_root, profile, payload)


def _resolve_project_root(sim: Any) -> str:
    plugin = getattr(sim, "_unity_plugin", None)
    server = getattr(plugin, "server", None) if plugin is not None else None
    collector = (
        getattr(server, "mesh_data_collector", None) if server is not None else None
    )
    root = getattr(collector, "project_root", None) if collector is not None else None
    if root:
        return str(root)
    return os.getcwd()


def try_export_offline_scene_manifest_after_materialize(
    sim: Any,
    raw: Dict[str, Any],
    entities_by_id: Dict[str, BaseEntity],
    *,
    bundle_path: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    profile = resolve_unity_cache_profile(
        raw,
        str(bundle_path) if bundle_path is not None else None,
    )
    if not profile:
        return None
    project_root = _resolve_project_root(sim)
    source = str(bundle_path) if bundle_path is not None else None
    return export_offline_scene_manifest(
        raw,
        entities_by_id,
        project_root=str(project_root),
        profile=profile,
        source_yaml=source,
        sim=sim,
    )
