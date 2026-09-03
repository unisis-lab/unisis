"""Primitive parameter revision prompts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from unisis.synthesis.agent.primitive_registry import primitive_revision_prompt
from unisis.synthesis.agent.prompt.common import (
    COORDINATE_FRAME,
    json_block,
    round_positions,
    slim_tunable_params,
)

_FAILURE_SUMMARY_KEYS = (
    "success",
    "reason",
    "message",
    "candidate_points",
    "subtask_root_cause_reason",
    "downstream_failed_index",
    "downstream_failed_tool",
    "downstream_check",
)

_GEOMETRY_JUDGMENT_KEYS = (
    "xy_distance_m",
    "z_relative_m",
    "ee_object_xy_distance_m",
    "ee_object_distance_m",
    "ee_target_distance_m",
    "ee_target_tolerance_m",
    "failed_stage",
    "preview_reason",
    "rot_err_deg",
    "lift_delta_m",
    "object_z_m",
    "baseline_z_m",
    "xy_offset_m",
    "z_offset_m",
)

_GEOMETRY_BLOCK_JUDGMENT_KEYS = (
    "xy_offset_m",
    "z_offset_m",
    "ee_yaw_deg",
    "angle_closing_vs_long_deg",
    "angle_closing_vs_short_deg",
)


def _build_geometry_judgment(primitive_check: dict[str, Any]) -> dict[str, Any]:
    judgment: dict[str, Any] = {}
    for key in _GEOMETRY_JUDGMENT_KEYS:
        if key in primitive_check and primitive_check[key] is not None:
            judgment[key] = primitive_check[key]
    geometry = primitive_check.get("geometry")
    if isinstance(geometry, dict):
        for key in _GEOMETRY_BLOCK_JUDGMENT_KEYS:
            if key in geometry and geometry[key] is not None:
                judgment.setdefault(key, geometry[key])
    return judgment


def slim_primitive_check(primitive_check: dict[str, Any]) -> dict[str, Any]:
    out = {k: primitive_check[k] for k in _FAILURE_SUMMARY_KEYS if k in primitive_check}
    judgment = _build_geometry_judgment(primitive_check)
    if judgment:
        out["geometry_judgment"] = judgment
    return out


def system_revise_primitive(tool: str) -> str:
    """Build a tool-specific system prompt for primitive parameter revision."""
    primitive_prompt = primitive_revision_prompt(tool)
    return (
        "Context: pre-written operation primitives are invoked in the simulation "
        "engine to control a Franka robotic arm and complete manipulation tasks.\n"
        "Robot hardware constraints:\n"
        "- The robot is a Franka Panda with a parallel two-finger gripper on hand.\n"
        "- Maximum fingertip opening is about 0.078 m.\n"
        "Revise ONE failed primitive. Output ONLY JSON:\n"
        '{"analysis":{"scene_analysis":"...","failure_analysis":"...",'
        '"todo_analysis":"..."},"tool":"'
        f'{str(tool or "")}","params":{{...}}}}\n'
        "First write analysis.scene_analysis: analyze the current scene and what "
        "changed after the attempted operation. Then write "
        "analysis.failure_analysis: explain why this primitive failed. Then write "
        "analysis.todo_analysis: describe the strategy for the next grasp/retry. "
        "Finally propose revised params.\n"
        "If visual_guidance is provided, treat it as additional evidence from "
        "rendered images. Do not assume image content beyond visual_guidance.\n"
        "Return the complete params object for the revised primitive. Params omitted "
        "from the new object are removed from the primitive; params set to an empty "
        "string are also removed.\n"
        f"{COORDINATE_FRAME}\n"
        f"{primitive_prompt}\n"
        "Only change this primitive's params. Do not add, remove, reorder, or "
        "switch primitives. Keep tool unchanged."
    )


@dataclass(frozen=True, slots=True)
class RevisePrimitivePrompt:
    system: str
    user: str


def _scene_positions_block(
    scene: dict[str, Any],
    resolved: dict[str, Any],
) -> dict[str, list[float]]:
    positions = scene.get("object_positions") or {}
    if not isinstance(positions, dict):
        return {}
    names = [
        str(resolved.get("source_object", "") or ""),
        str(resolved.get("target_container", "") or ""),
    ]
    rounded = round_positions(positions)
    return {name: rounded[name] for name in names if name in rounded}


def _build_user_prompt(
    resolved: dict[str, Any],
    *,
    primitive_index: int,
    failed_primitive: dict[str, Any],
    primitive_check: dict[str, Any],
    fail_index: int | None = None,
    fail_tool: str = "",
    prior_learning_successes: list[dict[str, Any]] | None = None,
    prior_failure_reasons: list[str] | None = None,
    human_guidance: str | None = None,
    visual_guidance: dict[str, Any] | None = None,
    scene: dict[str, Any] | None = None,
    scene_before: dict[str, Any] | None = None,
    scene_after: dict[str, Any] | None = None,
) -> str:
    header = f"revise_primitive:{primitive_index}"
    if fail_index is not None and fail_tool:
        header += f" fail_at:{fail_index} tool:{fail_tool}"
    parts = [
        header,
        f"resolved:{json_block(resolved)}",
        f"failed_primitive:{json_block(failed_primitive)}",
        f"failure:{json_block(slim_primitive_check(primitive_check))}",
    ]
    if scene_before is not None:
        parts.append(f"scene_before:{json_block(scene_before)}")
    if scene_after is not None:
        parts.append(f"scene_after:{json_block(scene_after)}")
    if visual_guidance:
        parts.append(f"visual_guidance:{json_block(visual_guidance)}")
    if scene is not None:
        positions = _scene_positions_block(scene, resolved)
        if positions:
            parts.append(f"scene_positions:{json_block(positions)}")
    if prior_failure_reasons:
        parts.append(f"prior_fail_reasons:{json_block(prior_failure_reasons)}")
    if prior_learning_successes:
        slim = [
            {
                "run": s.get("run"),
                "params": slim_tunable_params(s.get("primitives") or []),
            }
            for s in prior_learning_successes
        ]
        parts.append(f"prior_ok_params:{json_block(slim)}")
    guidance = str(human_guidance or "").strip()
    if guidance:
        parts.append(f"human_guidance:{json_block(guidance)}")
    return "\n".join(parts)


def build_revise_primitive_prompt(
    scene: dict[str, Any],
    resolved: dict[str, Any],
    *,
    primitive_index: int,
    failed_primitive: dict[str, Any],
    primitive_check: dict[str, Any],
    locked_primitives: list[dict[str, Any]],
    remaining_primitives: list[dict[str, Any]],
    fail_index: int | None = None,
    fail_tool: str = "",
    prior_learning_successes: list[dict[str, Any]] | None = None,
    prior_failure_reasons: list[str] | None = None,
    human_guidance: str | None = None,
    visual_guidance: dict[str, Any] | None = None,
    scene_before: dict[str, Any] | None = None,
    scene_after: dict[str, Any] | None = None,
) -> RevisePrimitivePrompt:
    """Build system/user prompts for primitive parameter revision."""
    del locked_primitives, remaining_primitives  # kept for caller API compatibility
    tool = str(failed_primitive.get("tool", ""))
    user = _build_user_prompt(
        resolved,
        primitive_index=primitive_index,
        failed_primitive=failed_primitive,
        primitive_check=primitive_check,
        fail_index=fail_index,
        fail_tool=fail_tool,
        prior_learning_successes=prior_learning_successes,
        prior_failure_reasons=prior_failure_reasons,
        human_guidance=human_guidance,
        visual_guidance=visual_guidance,
        scene=scene,
        scene_before=scene_before,
        scene_after=scene_after,
    )
    return RevisePrimitivePrompt(system=system_revise_primitive(tool), user=user)
