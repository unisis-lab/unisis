from __future__ import annotations

import json
from typing import Any

SUBTASK_SYSTEM_PROMPT = """
You decompose a task into a short, ordered list of subtasks.
Return valid JSON only.
Subtasks must reference objects that exist in the scene.
""".strip()


def build_subtask_prompt(
    scene_payload: dict[str, Any],
    task_payload: dict[str, Any],
    decomposition_requirements: dict[str, Any] | None = None,
) -> str:
    return (
        "Decompose the task into subtasks.\n"
        "Scene:\n"
        f"{json.dumps(scene_payload, indent=2, ensure_ascii=True)}\n\n"
        "Task:\n"
        f"{json.dumps(task_payload, indent=2, ensure_ascii=True)}\n\n"
        "Additional requirements:\n"
        f"{json.dumps(decomposition_requirements or {}, indent=2, ensure_ascii=True)}\n\n"
        "Return a JSON object with key 'subtasks'. Each subtask should contain:\n"
        "- id\n"
        "- title\n"
        "- description\n"
        "- success_criteria\n"
        "- required_objects\n"
        "- metadata"
    )
