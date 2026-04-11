from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class SceneSpec:
    """Structured scene definition produced by the LLM pipeline."""

    name: str
    summary: str
    objects: list[dict[str, Any]] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SubtaskSpec:
    """Smallest executable unit for a generated task."""

    id: str
    title: str
    description: str
    success_criteria: list[str] = field(default_factory=list)
    required_objects: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SubtaskCodeSpec:
    """Generated API-level code for executing a subtask inside a runtime."""

    function_name: str
    code: str
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TaskSpec:
    """Task definition grounded in a generated scene."""

    name: str
    goal: str
    scene_name: str
    subtasks: list[SubtaskSpec] = field(default_factory=list)
    success_criteria: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def scene_from_dict(payload: dict[str, Any]) -> SceneSpec:
    return SceneSpec(
        name=payload["name"],
        summary=payload["summary"],
        objects=list(payload.get("objects", [])),
        constraints=list(payload.get("constraints", [])),
        metadata=dict(payload.get("metadata", {})),
    )


def subtask_from_dict(payload: dict[str, Any]) -> SubtaskSpec:
    return SubtaskSpec(
        id=payload["id"],
        title=payload["title"],
        description=payload["description"],
        success_criteria=list(payload.get("success_criteria", [])),
        required_objects=list(payload.get("required_objects", [])),
        metadata=dict(payload.get("metadata", {})),
    )


def subtask_code_from_dict(payload: dict[str, Any]) -> SubtaskCodeSpec:
    return SubtaskCodeSpec(
        function_name=payload["function_name"],
        code=payload["code"],
        summary=payload.get("summary", ""),
        metadata=dict(payload.get("metadata", {})),
    )


def task_from_dict(payload: dict[str, Any]) -> TaskSpec:
    return TaskSpec(
        name=payload["name"],
        goal=payload["goal"],
        scene_name=payload["scene_name"],
        subtasks=[
            subtask_from_dict(subtask_payload)
            for subtask_payload in payload.get("subtasks", [])
        ],
        success_criteria=list(payload.get("success_criteria", [])),
        metadata=dict(payload.get("metadata", {})),
    )
