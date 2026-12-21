"""
Persistent Unity mesh JSON cache: stable keys, source fingerprint, skip re-collect on hit.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

_MESH_CACHE_PREFIX = "mesh_"
_META_SUFFIX = ".meta.json"
MESH_CACHE_SCHEMA_VERSION = 8

# Bright red, bold — easy to spot in terminal logs.
_RED = "\033[91m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def sanitize_cache_key(raw: str) -> str:
    key = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw).strip())
    key = key.strip("._-")
    return key or "entity"


def mesh_cache_dir(project_root: str) -> str:
    return os.path.join(project_root, "outputs", "render_mesh_data")


def mesh_json_path(project_root: str, cache_key: str) -> str:
    safe = sanitize_cache_key(cache_key)
    return os.path.join(
        mesh_cache_dir(project_root), f"{_MESH_CACHE_PREFIX}{safe}.json"
    )


def mesh_meta_path(project_root: str, cache_key: str) -> str:
    safe = sanitize_cache_key(cache_key)
    return os.path.join(
        mesh_cache_dir(project_root), f"{_MESH_CACHE_PREFIX}{safe}{_META_SUFFIX}"
    )


def log_mesh_cache_hit(path: str) -> None:
    logger.info(f"{_RED}{_BOLD}[UnityMeshCache] CACHE HIT — reusing existing JSON "
        f"(delete manually to force rebuild):{_RESET}{_RED} {path}{_RESET}")


def log_mesh_cache_write(path: str) -> None:
    logger.info(f"{_RED}{_BOLD}[UnityMeshCache] CACHE WRITE — new JSON written "
        f"(delete manually to invalidate):{_RESET}{_RED} {path}{_RESET}")


def _file_stat_token(path: str) -> str:
    abs_path = os.path.abspath(os.path.normpath(os.fspath(path)))
    try:
        st = os.stat(abs_path)
        return f"{abs_path}:{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        return abs_path


def _color_overrides_for_entity(
    entity_idx: int, link_color_overrides: Optional[Dict[Any, Any]]
) -> str:
    if not link_color_overrides:
        return ""
    parts: list[str] = []
    for key in sorted(link_color_overrides.keys()):
        if not isinstance(key, tuple) or len(key) != 2:
            continue
        idx, link_name = key
        if int(idx) != int(entity_idx):
            continue
        color = link_color_overrides[key]
        parts.append(f"{link_name}:{tuple(color)}")
    return "|".join(parts)


def compute_source_fingerprint(
    backend_entity: Any,
    *,
    entity_idx: int,
    link_color_overrides: Optional[Dict[Any, Any]] = None,
    project_root: Optional[str] = None,
) -> str:
    """Cheap pre-collect fingerprint: morph source files + params + per-link colors."""
    parts: list[str] = [
        f"idx={entity_idx}", f"schema={MESH_CACHE_SCHEMA_VERSION}",
        f"backend={type(backend_entity).__module__}.{type(backend_entity).__name__}",
    ]
    # Entity config retains source paths for backends without a Genesis morph.
    config = getattr(backend_entity, "config", None) or getattr(backend_entity, "_config", None)
    if isinstance(config, dict):
        parts.append(json.dumps(config, sort_keys=True, default=str))
        for key in ("file", "urdf", "mjcf", "mesh"):
            if config.get(key):
                parts.append(f"config.{key}:{_file_stat_token(os.fspath(config[key]))}")

    morph = getattr(backend_entity, "_morph", None)
    if morph is not None:
        parts.append(type(morph).__name__)
        for attr in ("file", "urdf", "mjcf", "xml", "mesh"):
            raw = getattr(morph, attr, None)
            if raw:
                parts.append(f"{attr}:{_file_stat_token(os.fspath(raw))}")
        for attr in (
            "scale",
            "pos",
            "size",
            "lower",
            "upper",
            "fixed",
            "convexify",
            "decimate",
            "isaacgym",
        ):
            val = getattr(morph, attr, None)
            if val is not None:
                parts.append(f"{attr}={val!r}")

        if type(morph).__name__ == "MJCF" and project_root:
            from unisis.engine.data.resolvers.mjcf_texture import (
                _resolve_mjcf_path,
                mjcf_texture_fingerprint_tokens,
            )

            resolved = _resolve_mjcf_path(morph, project_root)
            if resolved:
                tex_tokens = mjcf_texture_fingerprint_tokens(resolved)
                if tex_tokens:
                    parts.append(f"mjcf_textures={'|'.join(tex_tokens)}")

    model = getattr(backend_entity, "_model", None)
    if model is not None:
        for attr in ("xml_path", "model_path"):
            raw = getattr(model, attr, None)
            if raw:
                parts.append(f"model.{attr}:{_file_stat_token(os.fspath(raw))}")

    color_part = _color_overrides_for_entity(entity_idx, link_color_overrides)
    if color_part:
        parts.append(f"link_colors={color_part}")

    payload = "\n".join(str(p) for p in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resolve_cache_key(
    entity: Any,
    backend_entity: Any,
    entity_idx: int,
    *,
    link_color_overrides: Optional[Dict[Any, Any]] = None,
) -> str:
    """Prefer YAML / Unisis entity id; fallback to source fingerprint."""
    eid = None
    try:
        eid = getattr(entity, "id", None)
    except Exception:
        eid = None
    if eid:
        return sanitize_cache_key(str(eid))

    name = getattr(backend_entity, "name", None) or getattr(
        backend_entity, "_name", None
    )
    if name and not str(name).startswith("Entity_"):
        return sanitize_cache_key(str(name))

    fp = compute_source_fingerprint(
        backend_entity,
        entity_idx=entity_idx,
        link_color_overrides=link_color_overrides,
    )
    return f"auto_{fp[:24]}"


def compute_mesh_content_hash(mesh_data: Dict[str, Any]) -> str:
    """Hash exported geometry (links/geoms) for meta storage and debugging."""
    h = hashlib.sha256()

    def _feed(obj: Any) -> None:
        if isinstance(obj, dict):
            for key in sorted(obj.keys()):
                if key.startswith("_"):
                    continue
                h.update(str(key).encode("utf-8"))
                _feed(obj[key])
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _feed(item)
        elif isinstance(obj, float):
            h.update(repr(round(obj, 6)).encode("utf-8"))
        else:
            h.update(repr(obj).encode("utf-8"))

    links = mesh_data.get("links") or []
    _feed(links)
    return h.hexdigest()


def _read_meta(meta_path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _write_meta(meta_path: str, meta: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=os.path.dirname(meta_path),
        prefix=".meta.",
        suffix=".tmp",
        delete=False,
    ) as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
        tmp = f.name
    os.replace(tmp, meta_path)


def _patch_runtime_entity_fields(
    mesh_data: Dict[str, Any],
    *,
    entity_idx: int,
    entity_uid: str,
    entity_name: Optional[str] = None,
) -> Dict[str, Any]:
    out = dict(mesh_data)
    out["entity_idx"] = int(entity_idx)
    out["entity_uid"] = str(entity_uid)
    if entity_name is not None:
        out["entity_name"] = str(entity_name)
    return out


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    filename = os.path.basename(path)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=os.path.dirname(path),
        prefix=f".{filename}.",
        suffix=".tmp",
        delete=False,
    ) as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
        tmp_path = f.name
    os.replace(tmp_path, path)


def try_load_cached_mesh(
    project_root: str,
    cache_key: str,
    *,
    source_fingerprint: str,
    entity_idx: int,
    entity_uid: str,
    entity_name: Optional[str] = None,
) -> Optional[Tuple[Dict[str, Any], str, str]]:
    """
    Return (mesh_data, abs_path, rel_path) when cache exists and fingerprint matches.
    """
    json_path = mesh_json_path(project_root, cache_key)
    meta_path = mesh_meta_path(project_root, cache_key)
    if not os.path.isfile(json_path):
        return None

    meta = _read_meta(meta_path)
    if meta is None or meta.get("source_fingerprint") != source_fingerprint:
        return None
    if int(meta.get("schema_version", 1) or 1) < MESH_CACHE_SCHEMA_VERSION:
        return None

    stored_hash = meta.get("content_hash")
    try:
        with open(json_path, encoding="utf-8") as f:
            mesh_data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(mesh_data, dict) or not mesh_data.get("links"):
        return None

    if stored_hash:
        current_hash = compute_mesh_content_hash(mesh_data)
        if current_hash != stored_hash:
            return None

    mesh_data = _patch_runtime_entity_fields(
        mesh_data,
        entity_idx=entity_idx,
        entity_uid=entity_uid,
        entity_name=entity_name,
    )
    relative_path = os.path.relpath(json_path, project_root).replace("\\", "/")
    log_mesh_cache_hit(json_path)
    return mesh_data, json_path, relative_path


def save_mesh_cache(
    project_root: str,
    cache_key: str,
    mesh_data: Dict[str, Any],
    *,
    source_fingerprint: str,
) -> Tuple[str, str]:
    """Write mesh JSON + meta sidecar; return (abs_path, rel_path)."""
    json_path = mesh_json_path(project_root, cache_key)
    meta_path = mesh_meta_path(project_root, cache_key)
    content_hash = compute_mesh_content_hash(mesh_data)

    payload = dict(mesh_data)
    payload["_unity_mesh_cache"] = {
        "cache_key": sanitize_cache_key(cache_key),
        "source_fingerprint": source_fingerprint,
        "content_hash": content_hash,
        "written_at": datetime.now(timezone.utc).isoformat(),
    }

    _atomic_write_json(json_path, payload)
    _write_meta(
        meta_path,
        {
            "cache_key": sanitize_cache_key(cache_key),
            "source_fingerprint": source_fingerprint,
            "content_hash": content_hash,
            "schema_version": MESH_CACHE_SCHEMA_VERSION,
            "mesh_json": os.path.basename(json_path),
            "written_at": payload["_unity_mesh_cache"]["written_at"],
        },
    )
    relative_path = os.path.relpath(json_path, project_root).replace("\\", "/")
    log_mesh_cache_write(json_path)
    return json_path, relative_path
