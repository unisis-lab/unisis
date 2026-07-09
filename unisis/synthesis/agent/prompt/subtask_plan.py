"""Initial subtask resolve + primitive plan prompts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from unisis.synthesis.agent.prompt.common import (
    COORDINATE_FRAME,
    json_block,
    round_positions,
)

_PICK_PLACE_GUIDANCE = (
    "Typical pick-and-place step sequence (adapt only when the scene clearly requires it):\n"
    "1. open_gripper\n"
    "2. grasp_object\n"
    "3. close_gripper\n"
    "4. move_relative_pose (grasped_object_name set, dz > 0)\n"
    "5. put_into_region OR put_on_region\n"
    "6. open_gripper\n"
    "7. move_relative_pose (no grasped_object_name, dz > 0)\n"
    "Why:\n"
    "- open_gripper (1): gripper must be open before approaching a new object.\n"
    "- grasp_object + close_gripper (2–3): approach and secure the source object.\n"
    "- move_relative_pose with grasp (4): lift clear of the table before transport.\n"
    "- put_into_region (5a): move the held object into the target container region.\n"
    "- put_on_region (5b): move the held object onto the target support surface.\n"
    "- open_gripper (6): release the object after placement.\n"
    "- move_relative_pose without grasp (7): retreat the arm after release.\n"
    "Placement primitive choice:\n"
    "- Use put_on_region for on/onto/on top of/left or right of a support surface.\n"
    "- Use put_into_region for in/inside/into a container, drawer, or compartment.\n"
)

_SET_TURN_STATE_GUIDANCE = (
    "Typical set_turn_state step sequence for a stove button:\n"
    "1. grasp_object_link (object_name target_object, link_name target_link)\n"
    "2. close_gripper\n"
    "3. move_joint_relative_pose (joint_name=joint7, joint_delta_deg=-90 "
    "for desired_state=on, "
    "+90 for desired_state=off)\n"
    "4. open_gripper\n"
    "First-try params:\n"
    "- close_gripper: grasp_force=(-200,-200)\n"
    "- move_joint_relative_pose: joint_name=joint7"
)

_FIRST_TRY = (
    "pregrasp_offset=0.15,world_top_inset=-0.1,"
    "grasp_force=(-20,-20),lift_dz=0.2,bottom_clearance=0.12,"
    "preplace_offset=0.15,settle=80"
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

Output schema:
{{
  "source_object": "...",
  "target_container": "...",
  "target_region": "...",
  "steps": [{{"tool": "...", "params": {{...}}}}]
}}

Allowed primitives:
- open_gripper
- grasp_object
- close_gripper
- move_relative_pose
- put_into_region
- put_on_region

Resolve ids:
- source_object: pick from manipulable, or reuse resolved_hint.source_object.
- target_container: pick from targets[].id, or reuse resolved_hint.target_container.
  Examples: basket, tray, caddy, cabinet, plate, stove.
- target_region: use one of that target's provided regions only when the task specifies a region; otherwise leave empty.
- put_into_region.params.grasped_object_name must equal source_object.
- put_into_region.params.target_object_name must equal target_container.
- put_into_region.params.region is optional. Set it only when target_region is provided by scene context; otherwise omit it. Never invent a region name.
- put_on_region.params.grasped_object_name must equal source_object.
- put_on_region.params.target_object_name must equal target_container.
- put_on_region.params.region is optional. Set it only when target_region is provided by scene context; otherwise omit it. Never invent a region name.
- Placement engine choice for put_on_region / put_into_region.params.placement_engine:
  - When resolved_hint includes goal_point: use put_on_region, omit region, and set
    placement_engine.point_goal with goal_point copied verbatim from resolved_hint
    into placement_engine.point_goal.context.goal_point. Also copy
    resolved_hint.goal_half_size into context when present. Example:
    "placement_engine":{{"point_goal":{{"init":{{"snap_goal_to_mesh":true}},
    "context":{{"goal_point":[-0.06,0.08,0.5413]}}}}}}
  - When target_region is provided (MJCF site from targets[].regions): set params.region
    to that exact site name and omit placement_engine.
  - Otherwise omit both region and placement_engine to use the default geometry engine.
- Use put_on_region when the subgoal places the object onto a support surface.
- Use put_into_region when the subgoal places the object inside a container region.

Plan ordered atomic steps.
{_PICK_PLACE_GUIDANCE}

Params:
- Omit numeric params → default 0.
- Set explicit numbers on grasp_object, lift move_relative_pose(dz), put_into_region or put_on_region, settle.
- First-try: {_FIRST_TRY}"""
)

SYSTEM_SET_TURN_STATE_PLAN = (
    _COMMON_SYSTEM_PREFIX
    + f"""\
Action: set_turn_state

Output schema:
{{
  "target_object": "...",
  "target_link": "...",
  "desired_state": "on|off",
  "steps": [{{"tool": "...", "params": {{...}}}}]
}}

Allowed primitives:
- grasp_object_link
- close_gripper
- move_joint_relative_pose
- open_gripper

Resolve ids:
- target_object: pick from known scene entities, or reuse resolved_hint.target_object.
- target_link: use the target switch/link, usually button for stove.
- desired_state: reuse resolved_hint.desired_state; only "on" or "off".
- grasp_object_link.params.object_name must equal target_object.
- grasp_object_link.params.link_name must equal target_link.
- move_joint_relative_pose.params.joint_name should be "joint7" for the stove button.
- move_joint_relative_pose.params.joint_delta_deg must be -90 for desired_state=on,
  and +90 for desired_state=off.

Plan ordered atomic steps.
{_SET_TURN_STATE_GUIDANCE}"""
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
