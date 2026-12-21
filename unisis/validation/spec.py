"""
Load task + optional scene documents from YAML (schema unisis.validation/v1).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from unisis.validation.conditions import (
    ConditionNode,
    parse_condition_node,
    parse_root_condition,
)

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None

SCHEMA_V1 = "unisis.validation/v1"


@dataclass
class TerminationSpec:
    """When an episode stops in online evaluation; also caps offline trajectory length."""

    max_steps: int = 1_000_000
    stop_on_unsafe: bool = True
    success_hold_steps: int = 1


@dataclass
class StageSpec:
    name: str
    when: ConditionNode


@dataclass
class TaskSpec:
    name: str
    description: str
    signals: Dict[str, str]
    stages: List[StageSpec]
    success: ConditionNode
    safety_fail: List[ConditionNode]
    safety_warn: List[ConditionNode]
    termination: TerminationSpec
    # Declares which scene entity position feeds object_pos / object.height (required if object.height is used).
    tracked_entity_id: Optional[str] = None
    # Episodes may record any id in this list (e.g. multi-target teleop --track). Defaults to [tracked_entity_id].
    tracked_entity_allowlist: Optional[List[str]] = None
    # Optional: hazard ontology tags (machine ids) for indexing / agent deduplication; does not affect evaluation.
    ontology_tags: Optional[List[str]] = None
    # Optional: human-readable task intent for agents to avoid duplicate scenarios.
    task_definition: Optional[str] = None
    # Optional: id of the sub-template pattern used to author this task.
    subtemplate_id: Optional[str] = None


@dataclass
class SceneSpec:
    """Serializable scene recipe for ValidationEngine.materialize_scene."""

    raw: Dict[str, Any]


def _normalize_signals(raw: Any) -> Dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, str] = {}
    for k, v in raw.items():
        if isinstance(v, str):
            out[str(k)] = v
        elif isinstance(v, dict) and "primitive" in v:
            out[str(k)] = str(v["primitive"])
        else:
            raise ValueError(f"signals.{k}: expected string or {{primitive: ...}}")
    return out


def _parse_stages(raw: Any) -> List[StageSpec]:
    if not raw:
        return []
    stages: List[StageSpec] = []
    for s in raw:
        name = str(s["name"])
        when = parse_condition_node(s["when"])
        stages.append(StageSpec(name=name, when=when))
    return stages


def _parse_fail_warn_list(raw: Any) -> List[ConditionNode]:
    if not raw:
        return []
    return [parse_condition_node(x) for x in raw]


def task_from_dict(doc: Dict[str, Any], default_name: str = "task") -> TaskSpec:
    schema = doc.get("schema", SCHEMA_V1)
    if schema != SCHEMA_V1 and schema is not None:
        raise ValueError(f"Unsupported schema {schema!r}, expected {SCHEMA_V1}")

    term = doc.get("termination") or {}
    termination = TerminationSpec(
        max_steps=int(term.get("max_steps", 1_000_000)),
        stop_on_unsafe=bool(term.get("stop_on_unsafe", True)),
        success_hold_steps=max(1, int(term.get("success_hold_steps", 1))),
    )

    success_raw = doc.get("success")
    if success_raw is None:
        raise ValueError("Task document missing 'success'")
    success = parse_root_condition(success_raw)

    safety = doc.get("safety") or {}
    signals = _normalize_signals(doc.get("signals", {}))
    uses_object_signal = any(str(v).startswith("object.") for v in signals.values())
    track_raw = doc.get("tracked_entity_id")
    track_id: Optional[str] = None
    if track_raw is not None and str(track_raw).strip() != "":
        track_id = str(track_raw).strip()
    allow_raw = doc.get("tracked_entity_allowlist")
    allowlist: Optional[List[str]] = None
    if allow_raw is not None:
        if not isinstance(allow_raw, list):
            raise ValueError(
                "tracked_entity_allowlist must be a list of entity id strings"
            )
        allowlist = [str(x) for x in allow_raw]
    if uses_object_signal:
        if not track_id:
            raise ValueError(
                "Task must set 'tracked_entity_id' when any signal uses primitive 'object.*'"
            )
        if allowlist is None:
            allowlist = [track_id]
        if track_id not in allowlist:
            raise ValueError(
                f"tracked_entity_id {track_id!r} must appear in tracked_entity_allowlist"
            )
    else:
        allowlist = None
        track_id = None

    ontology_raw = doc.get("ontology_tags")
    ontology_tags: Optional[List[str]] = None
    if ontology_raw is not None:
        if not isinstance(ontology_raw, list):
            raise ValueError("ontology_tags must be a list of strings")
        ontology_tags = [str(x).strip() for x in ontology_raw if str(x).strip()]

    task_definition: Optional[str] = None
    if doc.get("task_definition") is not None:
        task_definition = str(doc.get("task_definition")).strip() or None

    subtemplate_id: Optional[str] = None
    if doc.get("subtemplate_id") is not None:
        subtemplate_id = str(doc.get("subtemplate_id")).strip() or None

    return TaskSpec(
        name=str(doc.get("name", default_name)),
        description=str(doc.get("description", "")),
        signals=signals,
        stages=_parse_stages(doc.get("stages", [])),
        success=success,
        safety_fail=_parse_fail_warn_list(safety.get("fail_if")),
        safety_warn=_parse_fail_warn_list(safety.get("warn_if")),
        termination=termination,
        tracked_entity_id=track_id,
        tracked_entity_allowlist=allowlist,
        ontology_tags=ontology_tags,
        task_definition=task_definition,
        subtemplate_id=subtemplate_id,
    )


def load_task_yaml(path: str | Path) -> TaskSpec:
    if yaml is None:
        raise RuntimeError("PyYAML is required: pip install pyyaml")
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    if not isinstance(doc, dict):
        raise ValueError("Task YAML root must be a mapping")
    return task_from_dict(doc, default_name=path.stem)


def _merge_root_scene_options(
    doc: Dict[str, Any], scene: Dict[str, Any]
) -> Dict[str, Any]:
    merged = dict(scene)
    for key in ("offset", "sim_options", "rigid_options"):
        if merged.get(key) is None and doc.get(key) is not None:
            merged[key] = doc[key]
    return merged


def load_scene_yaml(path: str | Path, *, log_timing: bool = False) -> SceneSpec:
    if yaml is None:
        raise RuntimeError("PyYAML is required")
    path = Path(path)
    t0 = time.perf_counter()
    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    if not isinstance(doc, dict):
        raise ValueError("Scene YAML root must be a mapping")
    if "scene" in doc:
        if not isinstance(doc["scene"], dict):
            raise ValueError("scene must be a mapping")
        scene = _merge_root_scene_options(doc, doc["scene"])
    else:
        scene = dict(doc)
    if not isinstance(scene, dict):
        raise ValueError("scene must be a mapping")
    if log_timing:
        total = time.perf_counter() - t0
        n_ent = len(scene.get("entities", [])) if isinstance(scene, dict) else 0
        from unisis.validation.load_timing import emit_parse_acceptance

        emit_parse_acceptance(
            path,
            total,
            yaml_read_s=total,
            spec_build_s=0.0,
            entity_count=n_ent,
            has_task=False,
        )
    return SceneSpec(raw=dict(scene))


def _implicit_scene_only_task(default_name: str) -> TaskSpec:
    """Placeholder task when YAML has scene: but no task/success (long run, no success criteria)."""
    return TaskSpec(
        name=str(default_name),
        description="Scene-only YAML (no task block); success is disabled, run until max_steps or interrupt.",
        signals={},
        stages=[],
        success=parse_root_condition({"any": []}),
        safety_fail=[],
        safety_warn=[],
        termination=TerminationSpec(
            max_steps=1_000_000,
            stop_on_unsafe=False,
            success_hold_steps=1,
        ),
        tracked_entity_id=None,
        tracked_entity_allowlist=None,
    )


def load_bundle(
    path: str | Path, *, log_timing: bool = False
) -> tuple[Optional[SceneSpec], TaskSpec]:
    """Load YAML: task-only, or combined with top-level scene: and task: (or task fields at root).

    If only scene: is present, a placeholder task is used (no success, long step cap).

    log_timing: green stderr summary for parse-to-SceneSpec/TaskSpec only (no engine build).
    """
    if yaml is None:
        raise RuntimeError("PyYAML is required")
    path = Path(path)
    t_all = time.perf_counter()
    t0 = time.perf_counter()
    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    yaml_read_s = time.perf_counter() - t0
    if not isinstance(doc, dict):
        raise ValueError("YAML root must be a mapping")

    t1 = time.perf_counter()
    scene_spec: Optional[SceneSpec] = None
    if "scene" in doc:
        if not isinstance(doc["scene"], dict):
            raise ValueError("'scene' must be a mapping")
        scene_spec = SceneSpec(raw=_merge_root_scene_options(doc, doc["scene"]))
    elif (
        isinstance(doc.get("entities"), list)
        and "task" not in doc
        and "success" not in doc
    ):
        scene_spec = SceneSpec(raw=dict(doc))

    if "task" in doc:
        task_doc = doc["task"]
        if not isinstance(task_doc, dict):
            raise ValueError("'task' must be a mapping")
        task = task_from_dict(
            task_doc, default_name=str(task_doc.get("name", path.stem))
        )
        result = scene_spec, task
    elif "success" in doc:
        task_part = {k: v for k, v in doc.items() if k != "scene"}
        task = task_from_dict(task_part, default_name=str(doc.get("name", path.stem)))
        result = scene_spec, task
    elif scene_spec is not None:
        result = scene_spec, _implicit_scene_only_task(path.stem)
    else:
        result = None, load_task_yaml(path)

    if log_timing:
        spec_build_s = time.perf_counter() - t1
        scene, task = result
        n_ent = 0
        if scene is not None:
            n_ent = len(scene.raw.get("entities", []))
        has_task = bool(doc.get("task") or "success" in doc)
        from unisis.validation.load_timing import emit_parse_acceptance

        emit_parse_acceptance(
            path,
            time.perf_counter() - t_all,
            yaml_read_s=yaml_read_s,
            spec_build_s=spec_build_s,
            entity_count=n_ent,
            has_task=has_task,
        )
    return result
