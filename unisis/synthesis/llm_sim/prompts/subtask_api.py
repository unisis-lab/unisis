from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SUBTASK_API_SYSTEM_PROMPT = """
You write Python helper functions that execute one subtask using unisis synthesis APIs.
Return valid JSON only.
Prefer high-level APIs from unisis.synthesis.utils.api over low-level simulator code.
Generate a single Python function that can be dynamically loaded by the runtime.
""".strip()

API_REFERENCE = """
Available high-level APIs from unisis.synthesis.utils.api:
- grasp_object(env, name)
- move_eef_to(env, position, orientation=None)
- release_grasp(env)
- open_gripper(env)
- close_gripper(env)
- get_object_pose(env, name)
- get_object_position(env, name)
- get_eef_pose(env)
- check_grasped(env)
- compute_distance(...)
- is_on_top_of(...)
- is_inside(...)
- step(env, steps=1)
""".strip()


def _examples_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "examples"


def load_subtask_api_examples(limit: int | None = None) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    for example_path in sorted(_examples_dir().glob("*.py")):
        examples.append(
            {
                "path": str(example_path),
                "source": example_path.read_text(encoding="utf-8"),
            }
        )
        if limit is not None and len(examples) >= limit:
            break
    return examples


def build_subtask_api_prompt(
    *,
    scene_payload: dict[str, Any],
    task_payload: dict[str, Any],
    subtask_payload: dict[str, Any],
    runtime_source: str | None = None,
    examples: list[dict[str, str]] | None = None,
) -> str:
    prompt_parts = [
        "Generate Python code that implements the given subtask using the runtime.",
        "Scene:",
        json.dumps(scene_payload, indent=2, ensure_ascii=True),
        "",
        "Task:",
        json.dumps(task_payload, indent=2, ensure_ascii=True),
        "",
        "Subtask:",
        json.dumps(subtask_payload, indent=2, ensure_ascii=True),
        "",
        API_REFERENCE,
    ]

    if runtime_source:
        prompt_parts.extend(
            [
                "",
                "Runtime loader/executor:",
                "```python",
                runtime_source,
                "```",
            ]
        )

    if examples:
        prompt_parts.append("")
        prompt_parts.append("Python examples:")
        for index, example in enumerate(examples, start=1):
            prompt_parts.extend(
                [
                    f"Example {index}: {example['path']}",
                    "```python",
                    example["source"],
                    "```",
                ]
            )

    prompt_parts.extend(
        [
            "",
            "Return a JSON object with keys:",
            "- function_name",
            "- summary",
            "- code",
            "- metadata",
            "",
            "The code should define exactly one Python function matching function_name.",
            "The generated function must accept a single argument: env.",
        ]
    )

    return "\n".join(prompt_parts)
