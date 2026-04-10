from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .prompts import (
    SCENE_SYSTEM_PROMPT,
    SUBTASK_API_SYSTEM_PROMPT,
    SUBTASK_SYSTEM_PROMPT,
    TASK_SYSTEM_PROMPT,
    build_scene_prompt,
    build_subtask_api_prompt,
    build_subtask_prompt,
    build_task_prompt,
)
from .query import OpenAIClient
from .schema import (
    SceneSpec,
    SubtaskCodeSpec,
    SubtaskSpec,
    TaskSpec,
    scene_from_dict,
    subtask_code_from_dict,
    task_from_dict,
)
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


def generate_subtask_api_code(
    client: OpenAIClient,
    scene: SceneSpec,
    task: TaskSpec,
    subtask: SubtaskSpec,
    *,
    runtime_path: str | Path | None = None,
    examples: list[dict[str, str]] | None = None,
    save_path: str | Path | None = None,
    model: str | None = None,
) -> SubtaskCodeSpec:
    runtime_source = None
    if runtime_path is not None:
        runtime_source = Path(runtime_path).read_text(encoding="utf-8")

    from .prompts.subtask_api import load_subtask_api_examples

    payload = _generate_json(
        client,
        system=SUBTASK_API_SYSTEM_PROMPT,
        user_prompt=build_subtask_api_prompt(
            scene_payload=scene.to_dict(),
            task_payload=task.to_dict(),
            subtask_payload=subtask.to_dict(),
            runtime_source=runtime_source,
            examples=examples if examples is not None else load_subtask_api_examples(),
        ),
        stage="subtask_api_code",
        model=model,
    )
    code_spec = subtask_code_from_dict(payload)

    output_path = Path(save_path) if save_path is not None else None
    if output_path is not None and output_path.suffix != ".py":
        output_path = output_path.with_suffix(".py")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(code_spec.code, encoding="utf-8")

    return code_spec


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
