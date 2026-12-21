"""Pure helpers for plan validation and English summaries."""

from __future__ import annotations

import json
from typing import Any

from unisis.synthesis.agent.prompt.common import slim_tunable_params

_REASON_LABELS = {
    "NOT_GRASPED": "Not grasped",
    "GRASP_CONTACT": "End-effector link contact",
    "NOT_LIFTED": "Not lifted",
    "XY_OFFSET": "Horizontal placement offset",
    "Z_OFFSET": "Vertical placement offset",
    "NOT_IN_BASKET": "Outside target container",
    "NOT_IN_REGION": "Outside target region",
    "PREPLACE_POSE_UNREACHABLE": "Preplacement pose is unreachable",
    "GOAL_POSE_UNREACHABLE": "Target placement pose is unreachable",
    "PLACEMENT_PREFLIGHT_FAILED": "Placement preflight failed",
    "GRASP_PREFLIGHT_FAILED": "Grasp preflight failed",
    "EXEC_ERROR": "Execution error",
}

_REVISION_ANALYSIS_KEYS = (
    "scene_analysis",
    "failure_analysis",
    "todo_analysis",
)


def validate_plan(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse LLM plan JSON."""
    primitives = raw.get("primitives")
    if not isinstance(primitives, list) or not primitives:
        raise ValueError("LLM plan must contain a non-empty primitives list")
    out: list[dict[str, Any]] = []
    for i, primitive in enumerate(primitives):
        if not isinstance(primitive, dict):
            raise ValueError(f"primitives[{i}] must be an object")
        tool = primitive.get("tool")
        if not tool:
            raise ValueError(f"primitives[{i}] missing tool")
        params = (
            primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
        )
        out.append({"tool": str(tool), "params": params})
    return out


def validate_primitive(primitive: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(primitive, dict):
        raise ValueError("Revised primitive must be an object")
    tool = primitive.get("tool")
    if not tool:
        raise ValueError("Revised primitive missing tool")
    params = (
        primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
    )
    return {"tool": str(tool), "params": params}


def validate_revise_primitive(primitive: dict[str, Any]) -> dict[str, Any]:
    revised = validate_primitive(primitive)
    raw_analysis = primitive.get("analysis")
    if not isinstance(raw_analysis, dict):
        raise ValueError("Revised primitive missing analysis object")
    analysis: dict[str, str] = {}
    for key in _REVISION_ANALYSIS_KEYS:
        value = raw_analysis.get(key)
        if value is None or not str(value).strip():
            raise ValueError(f"Revised primitive missing analysis.{key}")
        analysis[key] = str(value).strip()
    revised["analysis"] = analysis
    return revised


def collect_failure_reasons(history: list[dict[str, Any]]) -> list[str]:
    reasons: list[str] = []
    seen: set[str] = set()
    for record in history:
        event = record.get("event")
        if event in ("primitive_fail", "primitive_recheck_fail"):
            check = record.get("primitive_check") or {}
        elif event == "run_complete":
            check = record.get("evaluation") or {}
            if check.get("success"):
                continue
        else:
            continue
        reason = str(check.get("reason", "") or "")
        if not reason or reason == "OK" or reason in seen:
            continue
        seen.add(reason)
        reasons.append(reason)
    return reasons


def summarize_plan(primitives: list[dict[str, Any]]) -> str:
    params = slim_tunable_params(primitives)
    if not params:
        return "Initial planning"
    return json.dumps(params, ensure_ascii=False, separators=(",", ":"))


def format_params_revision(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    reason: str = "",
) -> str:
    old_params = before.get("params") if isinstance(before.get("params"), dict) else {}
    new_params = after.get("params") if isinstance(after.get("params"), dict) else {}
    changes: list[str] = []
    for key in sorted(set(old_params) | set(new_params)):
        if old_params.get(key) != new_params.get(key):
            changes.append(f"{key}={new_params.get(key)}")
    tool = str(after.get("tool", before.get("tool", "")))
    prefix = _REASON_LABELS.get(reason, reason) if reason else "Revision"
    if changes:
        return f"{prefix}: {tool} changed parameters: " + ", ".join(changes)
    return f"{prefix}: {tool} parameters unchanged"


def derive_success_factors(
    *,
    primitives: list[dict[str, Any]],
    evaluation: dict[str, Any],
    history: list[dict[str, Any]],
) -> str:
    parts: list[str] = []
    for primitive in primitives:
        tool = str(primitive.get("tool", ""))
        if tool not in {
            "grasp_object",
            "move_relative_pose",
            "put_into_region",
            "put_on_region",
        }:
            continue
        params = primitive.get("params") or {}
        if params:
            parts.append(f"{tool}={params}")
    prior_fails = collect_failure_reasons(history)
    if prior_fails:
        parts.append(f"Previous failure types={','.join(prior_fails)}")
    xy = evaluation.get("xy_distance_m")
    zr = evaluation.get("z_relative_m")
    if xy is not None:
        parts.append(f"Final XY offset={float(xy):.3f}m")
    if zr is not None:
        parts.append(f"Final height offset={float(zr):.3f}m")
    return "; ".join(parts)


def cancel_superseded_rechecks(
    pending: list[Any],
    *,
    furthest_initial_pass: int,
) -> list[Any]:
    """Drop deferred rechecks for primitives already passed by a later initial check."""
    if furthest_initial_pass < 0:
        return pending
    return [p for p in pending if p.primitive_index >= furthest_initial_pass]


def needs_primitive_recheck(primitive: dict[str, Any]) -> bool:
    tool = str(primitive.get("tool", ""))
    if tool in ("close_gripper", "put_into_region", "put_on_region"):
        return True
    if tool == "move_relative_pose":
        params = (
            primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
        )
        return bool(params.get("grasped_object_name"))
    return False
