"""LLM system/user prompts for task resolution and motion planning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from unisis.synthesis.agent.primitive_registry import (
    compact_tool_schema,
    primitive_revision_prompt,
)
from unisis.synthesis.agent.serialize import to_json_safe

_COMPACT_TOOLS = compact_tool_schema()

_DEFAULT_SEQUENCE = (
    "open_gripper->grasp_object->close_gripper->"
    "move_relative_pose(lift,dz+,grasped)->put_into_region->"
    "move_relative_pose(retreat,dz+,no grasped)->settle"
)

_FIRST_TRY = (
    "pregrasp_offset=0.08,world_top_inset=0.1,"
    "grasp_force=(-20,-20),lift_dz=0.2,bottom_clearance=0.12,"
    "preplace_offset=0.1,settle=80"
)

_COORDINATE_FRAME = (
    "Coordinate frame: world +x and +y are horizontal tabletop axes, +z points upward"
)

DEFAULT_LLM_OUTPUT_LANGUAGE = "en"


def normalize_llm_output_language(language: str | None) -> str:
    """Map aliases to ``en`` or ``zh``."""
    if not language:
        return "en"
    lang = str(language).strip().lower().replace("_", "-")
    if lang in {"zh", "zh-cn", "chinese", "cn"}:
        return "zh"
    return "en"


def llm_output_language_instruction(language: str | None) -> str:
    """Return a system-prompt suffix for the requested output language."""
    if normalize_llm_output_language(language) != "zh":
        return ""
    return (
        "Output language: write scene_analysis, failure_analysis, and any other "
        "natural-language string values in Simplified Chinese (简体中文). "
        "Keep JSON keys, tool names, entity ids, and numeric param values unchanged."
    )


def append_llm_output_language(system: str, language: str | None = None) -> str:
    instruction = llm_output_language_instruction(language)
    if not instruction:
        return system
    return f"{system.rstrip()}\n\n{instruction}"


SYSTEM_RESOLVE = """Map task to scene entity ids. Output ONLY JSON:
{"source_object":"<id>","target_container":"<id>"}
source_object from manipulable; target_container from containers list."""

SYSTEM_RESOLVE_AND_PLAN = f"""Pick-place for Franka. Output ONLY JSON:
{{"source_object":"<id>","target_container":"<id>","steps":[{{"tool":"...","params":{{...}}}}]}}
1) Map task to ids: source_object from manipulable; target_container from containers.
2) Plan atomic steps.
Sequence: {_DEFAULT_SEQUENCE}
Omit numeric params defaults to 0. Set explicit numbers on grasp_object, lift move_relative_pose(dz), put_into_region, settle.
First-try: {_FIRST_TRY}
{_COORDINATE_FRAME}
Tools: {_COMPACT_TOOLS}
No closing_axis/bound_object/weld. put_into_region auto-opens gripper."""

SYSTEM_PLAN = f"""Plan Franka pick-place. Output ONLY JSON: {{"steps":[{{"tool":"...","params":{{...}}}}]}}
Sequence: {_DEFAULT_SEQUENCE}
Omit numeric params defaults to 0. Set explicit numbers on grasp_object, lift move_relative_pose(dz), put_into_region, settle.
First-try: {_FIRST_TRY}
{_COORDINATE_FRAME}
Tools: {_COMPACT_TOOLS}
No closing_axis/bound_object/weld. put_into_region auto-opens gripper."""


def system_revise_primitive(tool: str) -> str:
    """Build a tool-specific system prompt for primitive parameter revision."""
    primitive_prompt = primitive_revision_prompt(tool)
    return (
        "Context: pre-written operation primitives are invoked in the simulation "
        "engine to control a Franka robotic arm and complete manipulation tasks.\n"
        "Revise ONE failed primitive. Output ONLY JSON:\n"
        '{"scene_analysis":"...","failure_analysis":"...","tool":"'
        f'{str(tool or "")}","params":{{...}}}}\n'
        "First analyze the current scene/robot/object state from the user context "
        "into scene_analysis. Then explain why this primitive failed into "
        "failure_analysis. Finally propose revised params.\n"
        f"{_COORDINATE_FRAME}\n"
        f"{primitive_prompt}\n"
        "Only change this primitive's params. Do not add, remove, reorder, or "
        "switch primitives. Keep tool unchanged."
    )


_FAILURE_SUMMARY_KEYS = (
    "success",
    "reason",
    "message",
)

# Numeric pose/region metrics swept into geometry_judgment for revise prompts.
_GEOMETRY_JUDGMENT_KEYS = (
    "xy_distance_m",
    "z_relative_m",
    "ee_object_xy_distance_m",
    "ee_object_distance_m",
    "ee_target_distance_m",
    "ee_target_tolerance_m",
    "lift_delta_m",
    "object_z_m",
    "baseline_z_m",
    "xy_offset_m",
    "z_offset_m",
)

# Selected scalars from evaluator ``geometry`` blocks (e.g. grasp_object).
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


def _json_block(data: Any, *, compact: bool = True) -> str:
    safe = to_json_safe(data)
    if compact:
        return json.dumps(safe, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(safe, indent=2, ensure_ascii=False)


def _round_positions(positions: dict[str, Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for name, pos in positions.items():
        try:
            out[str(name)] = [round(float(x), 2) for x in pos[:3]]
        except (TypeError, ValueError, IndexError):
            continue
    return out


# Backward-compatible alias (internal migration).
slim_step_check = slim_primitive_check


def slim_tunable_params(primitives: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract grasp/lift/place numbers for revise context."""
    out: dict[str, Any] = {}
    for primitive in primitives:
        tool = str(primitive.get("tool", ""))
        params = (
            primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
        )
        if tool == "grasp_object" and params:
            out["grasp"] = {
                k: params[k]
                for k in (
                    "object_name",
                    "grasp_engine",
                    "pregrasp_offset",
                    "world_top_inset",
                )
                if k in params
            }
        elif tool == "move_relative_pose" and params.get("grasped_object_name"):
            out["lift"] = {k: params[k] for k in ("dx", "dy", "dz") if k in params}
        elif tool == "put_into_region" and params:
            out["place"] = {
                k: params[k]
                for k in (
                    "target_object_name",
                    "region",
                    "bottom_clearance",
                    "preplace_offset",
                )
                if k in params
            }
        elif tool == "settle" and params:
            out["settle"] = params.get("steps")
    return out


def user_resolve_task(scene: dict[str, Any]) -> str:
    containers = scene.get("containers") or scene.get("baskets") or []
    return (
        f"task:{scene['task_text']}\n"
        f"metadata:{scene.get('metadata_language') or ''}\n"
        f"manipulable:{_json_block(scene['manipulable_objects'])}\n"
        f"containers:{_json_block(containers)}\n"
        f"positions:{_json_block(_round_positions(scene.get('object_positions', {})))}"
    )


def user_resolve_and_plan(scene: dict[str, Any]) -> str:
    """Single-shot resolve + plan (same scene context as resolve)."""
    return user_resolve_task(scene)


def user_make_plan(
    scene: dict[str, Any],
    resolved: dict[str, Any],
    *,
    attempt: int,
    prior_failure: dict[str, Any] | None = None,
) -> str:
    parts = [
        f"attempt:{attempt}",
        f"resolved:{_json_block(resolved)}",
    ]
    if prior_failure:
        parts.append(f"prior_failure:{_json_block(prior_failure)}")
    return "\n".join(parts)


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
    rounded = _round_positions(positions)
    return {name: rounded[name] for name in names if name in rounded}


def _build_revise_user_prompt(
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
    scene: dict[str, Any] | None = None,
    scene_before: dict[str, Any] | None = None,
    scene_after: dict[str, Any] | None = None,
) -> str:
    header = f"revise_primitive:{primitive_index}"
    if fail_index is not None and fail_tool:
        header += f" fail_at:{fail_index} tool:{fail_tool}"
    parts = [
        header,
        f"resolved:{_json_block(resolved)}",
        f"failed_primitive:{_json_block(failed_primitive)}",
        f"failure:{_json_block(slim_primitive_check(primitive_check))}",
    ]
    if scene_before is not None:
        parts.append(f"scene_before:{_json_block(scene_before)}")
    if scene_after is not None:
        parts.append(f"scene_after:{_json_block(scene_after)}")
    if scene is not None:
        positions = _scene_positions_block(scene, resolved)
        if positions:
            parts.append(f"scene_positions:{_json_block(positions)}")
    if prior_failure_reasons:
        parts.append(f"prior_fail_reasons:{_json_block(prior_failure_reasons)}")
    if prior_learning_successes:
        slim = [
            {
                "run": s.get("run"),
                "params": slim_tunable_params(s.get("primitives") or []),
            }
            for s in prior_learning_successes
        ]
        parts.append(f"prior_ok_params:{_json_block(slim)}")
    guidance = str(human_guidance or "").strip()
    if guidance:
        parts.append(f"human_guidance:{_json_block(guidance)}")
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
    scene_before: dict[str, Any] | None = None,
    scene_after: dict[str, Any] | None = None,
) -> RevisePrimitivePrompt:
    """Build system/user prompts for primitive parameter revision."""
    del locked_primitives, remaining_primitives  # kept for caller API compatibility
    tool = str(failed_primitive.get("tool", ""))
    user = _build_revise_user_prompt(
        resolved,
        primitive_index=primitive_index,
        failed_primitive=failed_primitive,
        primitive_check=primitive_check,
        fail_index=fail_index,
        fail_tool=fail_tool,
        prior_learning_successes=prior_learning_successes,
        prior_failure_reasons=prior_failure_reasons,
        human_guidance=human_guidance,
        scene=scene,
        scene_before=scene_before,
        scene_after=scene_after,
    )
    return RevisePrimitivePrompt(system=system_revise_primitive(tool), user=user)
