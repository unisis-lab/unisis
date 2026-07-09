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
      "resolved": {"goal_point": [x, y, z] optional},
      "args": {},
      "depends_on": []
    }
  ]
}

Resolved fields:
- pick_place: source_object, target_container, target_region, optional goal_point.
- set_turn_state: target_object, target_link, desired_state ("on" or "off").
- open/close: target_object, optional target_link.
- unsupported: include reason in args.reason.

Rules:
- For "put X on/in Y", use action=pick_place.
- For pick_place, set target_container to Y and target_region to the best matching
  target region when the task names one; otherwise leave target_region empty.
- When the user prompt provides task_goal, and a pick_place subgoal moves
  task_goal.source_object, copy task_goal.source_object into resolved.source_object,
  task_goal.target_container into resolved.target_container, copy
  task_goal.goal_point verbatim (a 3-number [x, y, z] list) into resolved.goal_point,
  and leave resolved.target_region empty. Also copy task_goal.goal_half_size into
  resolved.goal_half_size when present. Never invent or round goal_point numbers.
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
    parts = [
        f"task:{scene['task_text']}",
        f"metadata_language:{json_block(scene.get('metadata_language', ''))}",
        f"manipulable:{json_block(scene['manipulable_objects'])}",
        f"targets:{json_block(_build_targets(scene))}",
        f"known_entities:{json_block(scene.get('known_entities', []))}",
        f"positions:{json_block(round_positions(scene.get('object_positions', {})))}",
    ]
    task_goal = scene.get("task_goal")
    if isinstance(task_goal, dict):
        parts.insert(1, f"task_goal:{json_block(task_goal)}")
    return "\n".join(parts)


def build_task_decompose_prompt(scene: dict[str, Any]) -> TaskDecomposePrompt:
    """Build system/user prompts for task-level subgoal decomposition."""
    return TaskDecomposePrompt(
        system=SYSTEM_DECOMPOSE_TASK,
        user=_build_user_prompt(scene),
    )
