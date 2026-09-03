"""Pure helpers for plan validation and Chinese summaries."""

from __future__ import annotations

import json
from typing import Any

from unisis.synthesis.agent.prompt.common import slim_tunable_params

_REASON_ZH = {
    "NOT_GRASPED": "未夹住",
    "GRASP_CONTACT": "EE link接触",
    "NOT_LIFTED": "未抬起",
    "XY_OFFSET": "放置水平偏差",
    "Z_OFFSET": "放置高度偏差",
    "NOT_IN_BASKET": "未入容器",
    "NOT_IN_REGION": "未入区域",
    "PREPLACE_POSE_UNREACHABLE": "预放置位姿不可达",
    "GOAL_POSE_UNREACHABLE": "目标放置位姿不可达",
    "PLACEMENT_PREFLIGHT_FAILED": "放置预检失败",
    "GRASP_PREFLIGHT_FAILED": "抓取预检失败",
    "EXEC_ERROR": "执行错误",
}

_REVISION_ANALYSIS_KEYS = (
    "scene_analysis",
    "failure_analysis",
    "todo_analysis",
)


def validate_plan(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse LLM plan JSON; accepts legacy ``steps`` key."""
    primitives = raw.get("primitives")
    if primitives is None:
        primitives = raw.get("steps")
    if not isinstance(primitives, list) or not primitives:
        raise ValueError("LLM plan must contain a non-empty primitives/steps list")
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


def summarize_plan_zh(primitives: list[dict[str, Any]]) -> str:
    params = slim_tunable_params(primitives)
    if not params:
        return "首次规划"
    return json.dumps(params, ensure_ascii=False, separators=(",", ":"))


def params_revision_zh(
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
    prefix = _REASON_ZH.get(reason, reason) if reason else "修订"
    if changes:
        return f"{prefix}：{tool} 变化参数：" + ", ".join(changes)
    return f"{prefix}：{tool} 保持参数"


def derive_success_factors_zh(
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
        parts.append(f"此前失败类型={','.join(prior_fails)}")
    xy = evaluation.get("xy_distance_m")
    zr = evaluation.get("z_relative_m")
    if xy is not None:
        parts.append(f"终局xy偏差={float(xy):.3f}m")
    if zr is not None:
        parts.append(f"终局高度差={float(zr):.3f}m")
    return "；".join(parts)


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
