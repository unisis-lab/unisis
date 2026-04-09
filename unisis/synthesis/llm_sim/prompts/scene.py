from __future__ import annotations

import json
from typing import Any

SCENE_SYSTEM_PROMPT = """
You generate structured simulation scene specifications.
Return valid JSON only.
Keep scenes concrete, compact, and physically plausible.
""".strip()


def build_scene_prompt(requirements: dict[str, Any]) -> str:
    return (
        "Generate a scene specification for simulation.\n"
        "Use the following requirements:\n"
        f"{json.dumps(requirements, indent=2, ensure_ascii=True)}\n\n"
        "Return a JSON object with keys:\n"
        "- name\n"
        "- summary\n"
        "- objects\n"
        "- constraints\n"
        "- metadata"
    )
