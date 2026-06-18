"""Build scene summaries for the LLM from YAML metadata and loaded entities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from unisis.synthesis.utils import UnisisBaseEnv
from unisis.synthesis.utils.api.queries.state_queries import get_object_position


def _load_scene_doc(yaml_path: Path) -> dict[str, Any]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    if isinstance(doc.get("scene"), dict):
        return doc["scene"]
    return doc if isinstance(doc, dict) else {}


def build_scene_context(
    env: UnisisBaseEnv,
    *,
    scene_yaml_path: Path,
    task_text: str,
) -> dict[str, Any]:
    """Return a JSON-serializable scene snapshot for prompts."""
    scene_doc = _load_scene_doc(scene_yaml_path)
    metadata = scene_doc.get("metadata") if isinstance(scene_doc.get("metadata"), dict) else {}
    object_ids = [str(x) for x in (metadata.get("object_ids") or [])]
    fixture_ids = [str(x) for x in (metadata.get("fixture_ids") or [])]
    language = str(metadata.get("language") or "").strip()

    known_entities = sorted(env.entities_by_name.keys())
    manipulable = [name for name in object_ids if name in env.entities_by_name]
    if not manipulable:
        manipulable = [
            name
            for name in known_entities
            if name not in fixture_ids and name != "franka" and not name.startswith("table")
        ]

    positions: dict[str, list[float]] = {}
    for name in manipulable:
        try:
            pos = np.asarray(get_object_position(env, name), dtype=np.float64).reshape(-1)[:3]
            positions[name] = [float(x) for x in pos]
        except Exception:
            continue

    baskets = [n for n in manipulable if "basket" in n.lower()]
    containers = [
        n
        for n in (*manipulable, *fixture_ids)
        if any(k in n.lower() for k in ("basket", "tray", "caddy", "cabinet", "plate"))
    ]
    return {
        "task_text": task_text,
        "scene_yaml": str(scene_yaml_path),
        "metadata_language": language,
        "object_ids": object_ids,
        "manipulable_objects": manipulable,
        "baskets": baskets,
        "containers": containers,
        "default_basket": baskets[0] if baskets else "basket_1",
        "default_region": "contain_region",
        "object_positions": positions,
        "known_entities": known_entities,
    }
