"""Task-level decomposition prompts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from unisis.synthesis.agent.prompt.common import json_block, round_positions

TASK_ACTIONS = ("pick_place", "set_turn_state", "open", "close", "unsupported")

SYSTEM_DECOMPOSE_TASK = (
    "Context: A task-level planner decomposes natural-language robot manipulation "
    "tasks into ordered subtasks.\n"
    """

Constraints:
- Output ONLY JSON, no prose.
- Do not output operation primitives, tool names, or primitive params.
- Each subgoal must be independently meaningful and ordered by execution dependency.
- Use action only from: pick_place, set_turn_state, open, close, unsupported.

Output schema:
{
  "task_summary": "...",
  "subgoals": [
    {
      "id": "subtask_1",
      "instruction": "...",
      "action": "...",
      "resolved": {},
      "args": {},
      "depends_on": []
    }
  ]
}

Resolved fields:
- pick_place: source_object, target_container, target_region.
- set_turn_state: target_object, target_link, desired_state ("on" or "off").
- open/close: target_object, optional target_link.
- unsupported: include reason in args.reason.

Rules:
- For "put X on/in Y", use action=pick_place.
- For pick_place, set target_container to Y and target_region to the best matching
  target region when the task names one; otherwise leave target_region empty.
- For on/onto/on-top placement, prefer targets such as plate, stove, cabinet top,
  or tray surface; for in/inside/into placement, prefer basket, drawer, compartment,
  microwave interior, or similar container regions.
- For "turn on/off X", use action=set_turn_state.
- For set_turn_state, set desired_state to "on" or "off".
- For stove turn-state subtasks, set target_link to "button".
- For "open/close X", use action=open or close.
- Preserve natural-language order unless a later subtask clearly depends on an earlier
  state change."""
)


@dataclass(frozen=True, slots=True)
class TaskDecomposePrompt:
    system: str
    user: str


def _build_targets(scene: dict[str, Any]) -> list[dict[str, Any]]:
    containers = scene.get("containers") or scene.get("baskets") or []
    regions_by_id = scene.get("container_regions")
    if not isinstance(regions_by_id, dict):
        regions_by_id = {}
    return [
        {"id": str(name), "regions": list(regions_by_id.get(name, []))}
        for name in containers
    ]


def _build_user_prompt(scene: dict[str, Any]) -> str:
    return (
        f"task:{scene['task_text']}\n"
        f"metadata_language:{json_block(scene.get('metadata_language', ''))}\n"
        f"manipulable:{json_block(scene['manipulable_objects'])}\n"
        f"targets:{json_block(_build_targets(scene))}\n"
        f"known_entities:{json_block(scene.get('known_entities', []))}\n"
        f"positions:{json_block(round_positions(scene.get('object_positions', {})))}"
    )


def build_task_decompose_prompt(scene: dict[str, Any]) -> TaskDecomposePrompt:
    """Build system/user prompts for task-level subgoal decomposition."""
    return TaskDecomposePrompt(
        system=SYSTEM_DECOMPOSE_TASK,
        user=_build_user_prompt(scene),
    )
