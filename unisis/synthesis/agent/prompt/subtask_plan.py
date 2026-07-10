"""Initial subtask resolve + primitive plan prompts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from unisis.synthesis.agent.primitive_registry import primitive_schema
from unisis.synthesis.agent.prompt.common import (
    COORDINATE_FRAME,
    json_block,
    round_positions,
)

_PICK_PLACE_TOOLS = (
    "open_gripper",
    "grasp_object",
    "close_gripper",
    "move_relative_pose",
    "put_into_region",
    "put_on_region",
)

_SET_TURN_STATE_TOOLS = (
    "grasp_object_link",
    "close_gripper",
    "move_joint_relative_pose",
    "open_gripper",
)


def _tool_contract(tools: tuple[str, ...]) -> str:
    return "\n".join(f"- {primitive_schema(tool)}" for tool in tools)


_PICK_PLACE_TOOL_CONTRACT = _tool_contract(_PICK_PLACE_TOOLS)
_SET_TURN_STATE_TOOL_CONTRACT = _tool_contract(_SET_TURN_STATE_TOOLS)

_FIRST_TRY = (
    "pregrasp_offset=0.15,world_top_inset/rim_depth=0.02,"
    "grasp_force=(-20,-20),dz=0.2,bottom_clearance=0.12,"
    "preplace_offset=0.15"
)

_COMMON_SYSTEM_PREFIX = (
    "Context: Pre-written operation primitives control a Franka arm in simulation "
    "to complete manipulation tasks.\n"
    "Robot hardware constraints:\n"
    "- The robot is a Franka Panda with a parallel two-finger gripper on hand.\n"
    "- Maximum fingertip opening is about 0.078 m.\n"
    "Subtask: plan one ordered primitive sequence for the already-classified "
    "current subgoal.\n"
    "\n"
    "Constraints:\n"
    "- Output ONLY JSON, no prose.\n"
    "- Do not use bound_object or weld.\n"
    f"- {COORDINATE_FRAME}\n"
)

SYSTEM_PICK_PLACE_PLAN = (
    _COMMON_SYSTEM_PREFIX
    + f"""\
Action: pick_place

Output contract:
{{
  "source_object": "...",
  "target_container": "...",
  "target_region": "...",
  "steps": [{{"tool": "...", "params": {{...}}}}]
}}
Use only the tools in the tool contract. Do not add prose or redundant steps.

Resolved bindings:
- If resolved_hint provides source_object, target_container, or target_region, copy each present value verbatim.
- Otherwise, select source_object from manipulable and target_container from targets[].id.
- target_region must be empty or an exact region listed for target_container; never invent a name.
- grasp_object.params.object_name, carrying move_relative_pose.params.grasped_object_name,
  and put_*.params.grasped_object_name must equal source_object.
- put_*.params.target_object_name must equal target_container.
- The retreat move_relative_pose must omit grasped_object_name.

Tool contract:
{_PICK_PLACE_TOOL_CONTRACT}

Planning policy:
- Use this ordered sequence unless the scene clearly requires a variation:
  open_gripper, grasp_object, close_gripper, lift with move_relative_pose(dz > 0),
  exactly one put_into_region or put_on_region, open_gripper, retreat with move_relative_pose(dz > 0).
- Use put_on_region for placement onto a support surface. Use put_into_region for placement inside a container.
- Placement priority: goal_point in resolved_hint -> put_on_region with point_goal and no region;
  otherwise target_region -> exact params.region and no placement_engine;
  otherwise omit both region and placement_engine for default geometry placement.
- For point_goal, copy resolved_hint.goal_point verbatim to
  placement_engine.point_goal.context.goal_point. Also copy goal_half_size when present.
- Specify only needed parameters. First-try values: {_FIRST_TRY}"""
)

SYSTEM_SET_TURN_STATE_PLAN = (
    _COMMON_SYSTEM_PREFIX
    + f"""\
Action: set_turn_state

Output contract:
{{
  "target_object": "...",
  "target_link": "...",
  "desired_state": "on|off",
  "steps": [{{"tool": "...", "params": {{...}}}}]
}}
Use only the tools in the tool contract. Do not add prose or redundant steps.

Resolved bindings:
- If resolved_hint provides target_object, target_link, or desired_state, copy each present value verbatim.
- Otherwise select target_object from known_entities and target_link from its switch/link, usually button;
  desired_state must be on or off.
- grasp_object_link.params.object_name must equal target_object.
- grasp_object_link.params.link_name must equal target_link.
- move_joint_relative_pose.params.joint_name is joint7 for the stove button.
- move_joint_relative_pose.params.joint_delta_deg is -90 for on and +90 for off.

Tool contract:
{_SET_TURN_STATE_TOOL_CONTRACT}

Planning policy:
- Use this ordered sequence: grasp_object_link, close_gripper, move_joint_relative_pose, open_gripper.
- First-try values: close_gripper.grasp_force=(-200,-200), move_joint_relative_pose.joint_name=joint7."""
)

SYSTEM_UNSUPPORTED_SUBTASK_PLAN = (
    _COMMON_SYSTEM_PREFIX
    + """\
Action: unsupported

Output schema:
{"steps":[]}

This subtask action is not executable yet. Return an empty step list."""
)


def _system_prompt_for_action(subgoal: Any | None) -> str:
    action = str(getattr(subgoal, "action", "") or "pick_place")
    if action == "set_turn_state":
        return SYSTEM_SET_TURN_STATE_PLAN
    if action == "pick_place":
        return SYSTEM_PICK_PLACE_PLAN
    return SYSTEM_UNSUPPORTED_SUBTASK_PLAN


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


def _build_user_prompt(
    scene: dict[str, Any],
    *,
    subgoal: Any | None = None,
) -> str:
    task_text = scene["task_text"]
    parts = []
    if subgoal is not None:
        task_text = str(getattr(subgoal, "instruction", "") or task_text)
        parts.append(f"subgoal:{json_block(getattr(subgoal, 'id', '') or '')}")
        parts.append(
            f"subgoal_action:{json_block(getattr(subgoal, 'action', '') or '')}"
        )
        resolved = getattr(subgoal, "resolved", {}) or {}
        if resolved:
            parts.append(f"resolved_hint:{json_block(resolved)}")
    parts.extend(
        [
            f"task:{task_text}",
            f"manipulable:{json_block(scene['manipulable_objects'])}",
            f"targets:{json_block(_build_targets(scene))}",
            f"known_entities:{json_block(scene.get('known_entities', []))}",
            f"positions:{json_block(round_positions(scene.get('object_positions', {})))}",
        ]
    )
    return "\n".join(parts)


def build_subtask_plan_prompt(
    scene: dict[str, Any],
    *,
    subgoal: Any | None = None,
) -> SubtaskPlanPrompt:
    """Build system/user prompts for the initial subtask resolve + plan LLM call."""
    return SubtaskPlanPrompt(
        system=_system_prompt_for_action(subgoal),
        user=_build_user_prompt(scene, subgoal=subgoal),
    )
