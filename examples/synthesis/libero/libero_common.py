from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_PREDICATE_PATTERN = re.compile(r"\((On|In|Open|Close|Turnon|Turnoff)\s+([^()]+?)\)")


@dataclass(frozen=True)
class LiberoPredicate:
    name: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class LiberoSceneSpec:
    path: Path
    language: str
    goal: str
    fixture_ids: tuple[str, ...]
    entity_ids: tuple[str, ...]
    predicates: tuple[LiberoPredicate, ...]
    camera: dict[str, Any]
    pre_task_settle_steps: int
    native_reference: dict[str, Any] = field(default_factory=dict)


def load_libero_scene_spec(scene_yaml_path: str | Path) -> LiberoSceneSpec:
    path = Path(scene_yaml_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as f:
        scene_config = yaml.safe_load(f)

    metadata = scene_config.get("metadata", {})
    goal = str(metadata.get("goal", ""))
    predicates = tuple(
        LiberoPredicate(name=name, args=tuple(args.split()))
        for name, args in _PREDICATE_PATTERN.findall(goal)
    )
    entity_ids = tuple(
        entity["id"]
        for entity in scene_config.get("entities", [])
        if isinstance(entity, dict) and "id" in entity
    )
    return LiberoSceneSpec(
        path=path,
        language=str(metadata.get("language", "")),
        goal=goal,
        fixture_ids=tuple(str(item) for item in metadata.get("fixture_ids", [])),
        entity_ids=entity_ids,
        predicates=predicates,
        camera=scene_config.get("camera", {}),
        pre_task_settle_steps=int(metadata.get("pre_task_settle_steps", 200)),
        native_reference=dict(metadata.get("native_reference") or {}),
    )
