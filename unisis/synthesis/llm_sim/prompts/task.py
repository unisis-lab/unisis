from __future__ import annotations

import json
from typing import Any

TASK_SYSTEM_PROMPT = """
You generate structured task specifications grounded in a scene.
Return valid JSON only.
Each task should be feasible with the provided objects and constraints.
""".strip()


def build_task_prompt(
    scene_payload: dict[str, Any],
    task_requirements: dict[str, Any],
) -> str:
    return (
        "Generate a task specification for the scene below.\n"
        "Scene:\n"
        f"{json.dumps(scene_payload, indent=2, ensure_ascii=True)}\n\n"
        "Task requirements:\n"
        f"{json.dumps(task_requirements, indent=2, ensure_ascii=True)}\n\n"
        "Return a JSON object with keys:\n"
        "- name\n"
        "- goal\n"
        "- scene_name\n"
        "- success_criteria\n"
        "- metadata"
    )
