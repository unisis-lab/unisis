from __future__ import annotations

import json
from typing import Any

from .prompts import (
    SCENE_SYSTEM_PROMPT,
    SUBTASK_SYSTEM_PROMPT,
    TASK_SYSTEM_PROMPT,
    build_scene_prompt,
    build_subtask_prompt,
    build_task_prompt,
)
from .query import OpenAIClient
from .schema import SceneSpec, TaskSpec, scene_from_dict, task_from_dict
from .verifier import ValidationResult, verify_generation_bundle


def generate_scene(
    client: OpenAIClient,
    requirements: dict[str, Any],
    *,
    model: str | None = None,
) -> SceneSpec:
    payload = _generate_json(
        client,
        system=SCENE_SYSTEM_PROMPT,
        user_prompt=build_scene_prompt(requirements),
        stage="scene",
        model=model,
    )
    return scene_from_dict(payload)


def generate_task(
    client: OpenAIClient,
    scene: SceneSpec,
    task_requirements: dict[str, Any],
    *,
    model: str | None = None,
) -> TaskSpec:
    payload = _generate_json(
        client,
        system=TASK_SYSTEM_PROMPT,
        user_prompt=build_task_prompt(scene.to_dict(), task_requirements),
        stage="task",
        model=model,
    )
    return task_from_dict(payload)


def generate_subtasks(
    client: OpenAIClient,
    scene: SceneSpec,
    task: TaskSpec,
    decomposition_requirements: dict[str, Any] | None = None,
    *,
    model: str | None = None,
) -> TaskSpec:
    payload = _generate_json(
        client,
        system=SUBTASK_SYSTEM_PROMPT,
        user_prompt=build_subtask_prompt(
            scene.to_dict(),
            task.to_dict(),
            decomposition_requirements,
        ),
        stage="subtask",
        model=model,
    )
    updated_payload = task.to_dict()
    updated_payload["subtasks"] = payload.get("subtasks", [])
    return task_from_dict(updated_payload)


def generate_bundle(
    client: OpenAIClient,
    *,
    scene_requirements: dict[str, Any],
    task_requirements: dict[str, Any],
    decomposition_requirements: dict[str, Any] | None = None,
    model: str | None = None,
) -> tuple[SceneSpec, TaskSpec, ValidationResult]:
    scene = generate_scene(client, scene_requirements, model=model)
    task = generate_task(client, scene, task_requirements, model=model)
    task = generate_subtasks(
        client,
        scene,
        task,
        decomposition_requirements,
        model=model,
    )
    validation = verify_generation_bundle(scene, task)
    return scene, task, validation


def _generate_json(
    client: OpenAIClient,
    *,
    system: str,
    user_prompt: str,
    stage: str,
    model: str | None = None,
) -> dict[str, Any]:
    raw_response = client.query(
        system=system,
        user_prompt=user_prompt,
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
    )
    try:
        return json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse {stage} response as JSON: {exc}") from exc
