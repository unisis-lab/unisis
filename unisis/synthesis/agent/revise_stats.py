"""Write concise primitive-revise metrics for an Agent experiment run."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from unisis.synthesis.agent.runner_types import TaskAgentResult
from unisis.synthesis.agent.serialize import to_json_safe


def build_revise_stats(
    result: TaskAgentResult,
    *,
    run_id: str,
    task_text: str,
    scene_yaml_path: Path,
) -> dict[str, Any]:
    """Build a JSON-safe summary where one event equals one actual revise turn."""
    events = to_json_safe(result.revise_events)
    by_tool = Counter(str(event.get("tool") or "unknown") for event in events)
    by_reason = Counter(str(event.get("reason") or "unknown") for event in events)
    return {
        "schema_version": 1,
        "run_id": run_id,
        "task_text": task_text,
        "scene_yaml": str(scene_yaml_path),
        "success": result.success,
        "attempts": result.attempts,
        "revise_count": len(events),
        "revise_count_by_tool": dict(sorted(by_tool.items())),
        "revise_count_by_reason": dict(sorted(by_reason.items())),
        "events": events,
    }


def write_revise_stats_json(
    result: TaskAgentResult,
    *,
    run_id: str,
    task_text: str,
    scene_yaml_path: Path,
    output_path: Path,
) -> Path:
    """Write the standalone revise statistics JSON for one Agent run."""
    payload = build_revise_stats(
        result,
        run_id=run_id,
        task_text=task_text,
        scene_yaml_path=scene_yaml_path,
    )
    path = output_path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path
