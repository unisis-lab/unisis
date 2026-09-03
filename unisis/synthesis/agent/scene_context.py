"""Build scene summaries for the LLM from YAML metadata and loaded entities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from unisis.synthesis.utils import UnisisBaseEnv
from unisis.synthesis.utils.api.queries.state_queries import (
    get_eef_pose,
    get_object_pose,
    get_object_position,
)
from unisis.synthesis.utils.engines.grasp.geometry import extract_entity_trimesh
from unisis.synthesis.utils.engines.placement.site_engine import _load_mjcf_sites

_SUPPORT_SURFACE_SUFFIXES = ("_top", "_surface")


def _load_yaml_doc(yaml_path: Path) -> dict[str, Any]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    return doc if isinstance(doc, dict) else {}


def _load_scene_doc(yaml_path: Path) -> dict[str, Any]:
    doc = _load_yaml_doc(yaml_path)
    if isinstance(doc.get("scene"), dict):
        return doc["scene"]
    return doc


def _parse_xyz(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    try:
        values = np.asarray(raw, dtype=np.float64).reshape(-1)[:3]
    except (TypeError, ValueError):
        return None
    if values.shape != (3,):
        return None
    return [float(x) for x in values]


def _normalize_support_label(raw: str) -> str:
    parts = str(raw or "").strip().lower().replace("-", " ").replace("_", " ").split()
    return "_".join(parts)


def _resolve_support_entity(
    shared_support_surface: str,
    known_entities: list[str] | None = None,
) -> str:
    """Map a task support-surface label to a scene entity id when possible."""
    name = str(shared_support_surface or "").strip()
    if not name:
        return ""

    known = sorted(
        {str(entity_id).strip() for entity_id in (known_entities or []) if entity_id},
        key=len,
        reverse=True,
    )
    known_set = set(known)
    normalized = _normalize_support_label(name)

    if name in known_set:
        return name
    for entity_id in known:
        if entity_id.lower() == normalized:
            return entity_id

    for suffix in _SUPPORT_SURFACE_SUFFIXES:
        if name.endswith(suffix):
            stripped = name[: -len(suffix)]
            if stripped in known_set:
                return stripped
            stripped_norm = _normalize_support_label(stripped)
            for entity_id in known:
                if entity_id.lower() == stripped_norm:
                    return entity_id

    prefix_matches = [
        entity_id
        for entity_id in known
        if normalized == entity_id.lower()
        or normalized.startswith(f"{entity_id.lower()}_")
        or name.startswith(f"{entity_id}_")
    ]
    if prefix_matches:
        return prefix_matches[0]

    for suffix in _SUPPORT_SURFACE_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _parse_task_goal(
    yaml_doc: dict[str, Any],
    *,
    known_entities: list[str] | None = None,
) -> dict[str, Any] | None:
    task = yaml_doc.get("task")
    if not isinstance(task, dict):
        return None
    goal_point = _parse_xyz(task.get("goal_point"))
    if goal_point is None:
        return None
    source_object = str(task.get("target_id") or "").strip()
    support_raw = str(
        task.get("shared_support_surface") or task.get("surface") or ""
    ).strip()
    target_container = (
        _resolve_support_entity(support_raw, known_entities=known_entities)
        if support_raw
        else ""
    )
    if not source_object or not target_container:
        return None
    out: dict[str, Any] = {
        "source_object": source_object,
        "target_container": target_container,
        "goal_point": goal_point,
    }
    goal_half_size = _parse_xyz(task.get("goal_half_size"))
    if goal_half_size is not None:
        out["goal_half_size"] = goal_half_size
    return out


def _container_mjcf_regions(
    env: UnisisBaseEnv,
    container_names: list[str],
) -> dict[str, list[str]]:
    """MJCF site names on each container entity, for placement region selection."""
    out: dict[str, list[str]] = {}
    for name in container_names:
        entity = env.entities_by_name.get(name)
        if entity is None:
            continue
        try:
            sites = _load_mjcf_sites(entity)
        except Exception:
            continue
        if sites:
            out[name] = sorted(sites.keys())
    return out


def build_scene_context(
    env: UnisisBaseEnv,
    *,
    scene_yaml_path: Path,
    task_text: str,
) -> dict[str, Any]:
    """Return a JSON-serializable scene snapshot for prompts."""
    yaml_doc = _load_yaml_doc(scene_yaml_path)
    scene_doc = _load_scene_doc(scene_yaml_path)
    metadata = (
        scene_doc.get("metadata") if isinstance(scene_doc.get("metadata"), dict) else {}
    )
    object_ids = [str(x) for x in (metadata.get("object_ids") or [])]
    fixture_ids = [str(x) for x in (metadata.get("fixture_ids") or [])]
    language = str(metadata.get("language") or "").strip()

    known_entities = sorted(env.entities_by_name.keys())
    manipulable = [name for name in object_ids if name in env.entities_by_name]
    if not manipulable:
        manipulable = [
            name
            for name in known_entities
            if name not in fixture_ids
            and name != "franka"
            and not name.startswith("table")
        ]

    positions: dict[str, list[float]] = {}
    for name in manipulable:
        try:
            pos = np.asarray(get_object_position(env, name), dtype=np.float64).reshape(
                -1
            )[:3]
            positions[name] = [float(x) for x in pos]
        except Exception:
            continue

    baskets = [n for n in manipulable if "basket" in n.lower()]
    containers = [
        n
        for n in (*manipulable, *fixture_ids)
        if any(
            k in n.lower()
            for k in (
                "basket",
                "tray",
                "caddy",
                "cabinet",
                "plate",
                "stove",
                "microwave",
                "drawer",
                "table",
                "desk",
                "shelf",
                "counter",
                "stand",
            )
        )
    ]
    container_regions = _container_mjcf_regions(env, containers)
    task_goal = _parse_task_goal(yaml_doc, known_entities=known_entities)
    out: dict[str, Any] = {
        "task_text": task_text,
        "scene_yaml": str(scene_yaml_path),
        "metadata_language": language,
        "object_ids": object_ids,
        "manipulable_objects": manipulable,
        "baskets": baskets,
        "containers": containers,
        "container_regions": container_regions,
        "default_basket": baskets[0] if baskets else "basket_1",
        "default_region": "contain_region",
        "object_positions": positions,
        "known_entities": known_entities,
    }
    if task_goal is not None:
        out["task_goal"] = task_goal
    return out


def _round_xyz(value: Any, *, digits: int = 3) -> list[float]:
    return [
        round(float(x), digits)
        for x in np.asarray(value, dtype=np.float64).reshape(-1)[:3]
    ]


def _round_quat_wxyz(value: Any, *, digits: int = 4) -> list[float]:
    return [
        round(float(x), digits)
        for x in np.asarray(value, dtype=np.float64).reshape(-1)[:4]
    ]


def _round_scalar(value: Any, *, digits: int = 3) -> float:
    return round(float(value), digits)


def _object_obb_lwh_m(env: UnisisBaseEnv, object_name: str) -> dict[str, float] | None:
    """Oriented bounding box edge lengths sorted as length >= width >= height (meters)."""
    entity = env.entities_by_name.get(str(object_name or "").strip())
    if entity is None:
        return None
    mesh = extract_entity_trimesh(entity, prefer_visual=False)
    obb = mesh.bounding_box_oriented
    extents = np.asarray(obb.primitive.extents, dtype=np.float64).reshape(-1)
    if extents.shape != (3,):
        return None
    length_m, width_m, height_m = sorted((float(x) for x in extents), reverse=True)
    return {
        "length_m": _round_scalar(length_m),
        "width_m": _round_scalar(width_m),
        "height_m": _round_scalar(height_m),
    }


def build_primitive_scene_snapshot(
    env: UnisisBaseEnv,
    *,
    object_name: str,
    include_object_obb: bool = False,
) -> dict[str, Any]:
    """Live gripper + manipulated object pose snapshot for primitive revise prompts."""
    name = str(object_name or "").strip()
    out: dict[str, Any] = {"object": {"name": name}}
    if name:
        try:
            pos, quat = get_object_pose(env, name)
            out["object"]["position"] = _round_xyz(pos)
            out["object"]["quaternion_wxyz"] = _round_quat_wxyz(quat)
            if include_object_obb:
                try:
                    obb = _object_obb_lwh_m(env, name)
                    if obb is not None:
                        out["object"]["obb"] = obb
                except Exception as exc:
                    out["object"]["obb_error"] = str(exc)
        except Exception as exc:
            out["object"]["error"] = str(exc)
    try:
        ee_pos, ee_quat = get_eef_pose(env)
        out["eef"] = {
            "position": _round_xyz(ee_pos),
            "quaternion_wxyz": _round_quat_wxyz(ee_quat),
        }
    except Exception as exc:
        out["eef"] = {"error": str(exc)}
    return out
