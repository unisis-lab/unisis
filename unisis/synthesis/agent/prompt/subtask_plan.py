"""Initial subtask resolve + primitive plan prompts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from unisis.synthesis.agent.primitive_registry import compact_tool_schema
from unisis.synthesis.agent.prompt.common import (
    COORDINATE_FRAME,
    json_block,
    round_positions,
)

_COMPACT_TOOLS = compact_tool_schema()

_PICK_PLACE_GUIDANCE = (
    "Typical pick-and-place step sequence (adapt only when the scene clearly requires it):\n"
    "1. open_gripper\n"
    "2. grasp_object\n"
    "3. close_gripper\n"
    "4. move_relative_pose (grasped_object_name set, dz > 0)\n"
    "5. put_into_region\n"
    "6. open_gripper\n"
    "7. move_relative_pose (no grasped_object_name, dz > 0)\n"
    "Why:\n"
    "- open_gripper (1): gripper must be open before approaching a new object.\n"
    "- grasp_object + close_gripper (2–3): approach and secure the source object.\n"
    "- move_relative_pose with grasp (4): lift clear of the table before transport.\n"
    "- put_into_region (5): move the held object into the target container region.\n"
    "- open_gripper (6): release the object after placement.\n"
    "- move_relative_pose without grasp (7): retreat the arm after release.\n"
)

_FIRST_TRY = (
    "pregrasp_offset=0.08,world_top_inset=0.1,"
    "grasp_force=(-20,-20),lift_dz=0.2,bottom_clearance=0.12,"
    "preplace_offset=0.1,settle=80"
)

SYSTEM_RESOLVE_AND_PLAN = f"""Context: Pre-written operation primitives control a Franka arm in simulation to complete manipulation tasks.
Subtask: pick-and-place — grasp one source object, place it into a target region on a scene entity, then settle.

Constraints:
- Output ONLY JSON, no prose.
- Do not use bound_object or weld.

Output schema:
{{"source_object":"<id>","target_container":"<id>","steps":[{{"tool":"...","params":{{...}}}}]}}

{COORDINATE_FRAME}

Tools: {_COMPACT_TOOLS}

Resolve ids:
- source_object: pick from manipulable.
- target_container: pick from targets[].id (basket, tray, caddy, cabinet, plate, stove, ...).
- put_into_region.params.region: must be one of that target's regions.

Plan ordered atomic steps. {_PICK_PLACE_GUIDANCE}

Params:
- Omit numeric params → default 0.
- Set explicit numbers on grasp_object, lift move_relative_pose(dz), put_into_region, settle.
- First-try: {_FIRST_TRY}"""


@dataclass(frozen=True, slots=True)
class SubtaskPlanPrompt:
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
        f"manipulable:{json_block(scene['manipulable_objects'])}\n"
        f"targets:{json_block(_build_targets(scene))}\n"
        f"positions:{json_block(round_positions(scene.get('object_positions', {})))}"
    )


def build_subtask_plan_prompt(scene: dict[str, Any]) -> SubtaskPlanPrompt:
    """Build system/user prompts for the initial subtask resolve + plan LLM call."""
    return SubtaskPlanPrompt(
        system=SYSTEM_RESOLVE_AND_PLAN,
        user=_build_user_prompt(scene),
    )
