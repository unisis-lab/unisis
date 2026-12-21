"""Write an English Markdown experiment report after an agent run."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from unisis.synthesis.agent.runner_types import TaskAgentResult

_DEFAULT_REPORT_DIR = Path(__file__).resolve().parents[3] / "outputs" / "agent_reports"

_REASON_LABELS = {
    "OK": "Success",
    "NOT_IN_BASKET": "Object is outside the basket",
    "XY_OFFSET": "Horizontal offset is too large",
    "Z_OFFSET": "Incorrect height",
    "POSE_UNAVAILABLE": "Pose is unavailable",
    "NOT_GRASPED": "Object was not grasped",
    "NOT_LIFTED": "Object was not lifted",
    "EE_TOO_FAR": "End effector is too far from the object",
    "OBJECT_DETACHED": "Object detached from the gripper",
    "EXEC_ERROR": "Execution error",
    "UNSUPPORTED_SUBTASK_ACTION": "Unsupported subtask type",
    "UNKNOWN_SUBTASK_ACTION": "Unknown subtask type",
}


def _fmt_bool(success: bool) -> str:
    return "Success" if success else "Failure"


def _primitive_lines(primitive_results: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for i, row in enumerate(primitive_results, start=1):
        tool = row.get("tool", "?")
        ok = row.get("ok", True)
        status = "Complete" if ok else f"Error: {row.get('error', '?')}"
        elapsed = row.get("elapsed_s")
        timing = f", elapsed: {elapsed}s" if elapsed is not None else ""
        params = row.get("params") or row.get("detail", {})
        if isinstance(params, dict) and "tool" in row and "params" not in row:
            params = row.get("params", {})
        chk = row.get("primitive_check") or {}
        chk_reason = chk.get("reason")
        chk_txt = ""
        if chk_reason and chk_reason != "OK":
            chk_txt = f", check failed: {_REASON_LABELS.get(str(chk_reason), chk_reason)}"
        elif chk:
            chk_txt = ", check passed"
        lines.append(f"  {i}. **{tool}** — {status}{timing}{chk_txt}")
    return lines


def _primitive_revision_lines(revisions: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    if not revisions:
        return lines
    lines.append("## Primitive Tuning Dialogue")
    lines.append("")
    for session in revisions:
        prim_i = int(session.get("primitive_index", 0)) + 1
        tool = session.get("tool", "?")
        run = session.get("run", "?")
        lines.append(f"### Primitive {prim_i}: `{tool}` (run {run})")
        lines.append("")
        turns = session.get("turns") or []
        if not turns:
            sims = session.get("simulation_attempts") or []
            lines.append(f"- {len(sims)} simulation attempts, no LLM revisions")
            lines.append("")
            continue
        for turn in turns:
            attempt = turn.get("attempt", "?")
            reason = str((turn.get("primitive_check") or {}).get("reason", "?"))
            reason_label = _REASON_LABELS.get(reason, reason)
            lines.append(f"- Attempt {attempt} failed ({reason_label})")
            revised = turn.get("revised_primitive") or {}
            scene_analysis = str(revised.get("scene_analysis", "") or "").strip()
            failure_analysis = str(revised.get("failure_analysis", "") or "").strip()
            if scene_analysis:
                lines.append(f"  - Scene analysis: {scene_analysis}")
            if failure_analysis:
                lines.append(f"  - Failure analysis: {failure_analysis}")
            adjustment = revised.get("adjustment_zh")
            if adjustment:
                lines.append(f"  - Revision: {adjustment}")
        lines.append("")
    return lines


def build_report_markdown(
    result: TaskAgentResult,
    *,
    task_text: str,
    scene_yaml_path: Path,
    llm_model: str,
) -> str:
    lines: list[str] = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines.append("# Agent Experiment Report")
    lines.append("")
    lines.append(f"- Generated: {now}")
    lines.append(f"- Overall result: **{_fmt_bool(result.success)}**")
    lines.append(f"- Attempts: {result.attempts}")
    lines.append(f"- LLM model: {llm_model}")
    lines.append("")

    lines.append("## Task and Scene")
    lines.append("")
    lines.append(f"- Task description: {task_text}")
    lines.append(f"- Scene file: `{scene_yaml_path}`")
    lines.append("")

    lines.append("## Task Resolution (LLM)")
    lines.append("")
    resolved = result.resolved or {}
    lines.append(f"- Source object: `{resolved.get('source_object', '?')}`")
    lines.append(f"- Target container: `{resolved.get('target_container', '?')}`")
    lines.append(f"- Target region: `{resolved.get('target_region', '?')}`")
    if resolved.get("rationale"):
        lines.append(f"- Notes: {resolved['rationale']}")
    lines.append("")

    plan_subgoals = (result.last_plan or {}).get("subgoals") or []
    if plan_subgoals:
        lines.append("## Task/Subtask Decomposition")
        lines.append("")
        if result.last_plan.get("task_summary"):
            lines.append(f"- Task summary: {result.last_plan['task_summary']}")
        for j, subgoal in enumerate(plan_subgoals, start=1):
            status = "Complete" if j <= len(result.verified_subtasks) else "Incomplete"
            lines.append(
                f"  - {j}. `{subgoal.get('action', '?')}` "
                f"{subgoal.get('instruction', '')} — {status}"
            )
        lines.append("")

    if result.verified_primitives:
        lines.append("## Locked Primitives (Preserved After Correction)")
        lines.append("")
        for j, primitive in enumerate(result.verified_primitives, start=1):
            lines.append(
                f"  - {j}. `{primitive.get('tool')}` "
                f"Parameters: {primitive.get('params') or {}}"
            )
        lines.append("")

    if result.learning_successes:
        lines.append("## Learning Records (Successful Tuning Runs)")
        lines.append("")
        lines.append(
            f"- Target success count: {len(result.learning_successes)} "
            f"(frozen-parameter validation starts after {len(result.learning_successes)} successes)"
        )
        all_fail_types: list[str] = []
        for record in result.learning_successes:
            all_fail_types.extend(record.get("prior_failure_reasons") or [])
        if all_fail_types:
            uniq = sorted(set(all_fail_types))
            lines.append(
                f"- Failure types observed during this tuning run: "
                f"{', '.join(_REASON_LABELS.get(r, r) for r in uniq)}"
            )
        lines.append("")
        for record in result.learning_successes:
            ri = record.get("run", "?")
            factors = record.get("success_factors_zh") or ""
            lines.append(f"### Successful Run {ri}")
            lines.append("")
            if record.get("adjustment_zh"):
                lines.append(f"- Strategy: {record['adjustment_zh']}")
            if factors:
                lines.append(f"- Success factors: {factors}")
            ev = record.get("evaluation") or {}
            if ev.get("xy_distance_m") is not None:
                lines.append(f"- Horizontal offset: {ev['xy_distance_m']:.4f} m")
            lines.append("")
            lines.append("#### Key Parameters")
            lines.append("")
            for j, primitive in enumerate(record.get("primitives") or [], start=1):
                tool = primitive.get("tool", "?")
                params = primitive.get("params") or {}
                if params:
                    lines.append(f"  - {j}. `{tool}` {params}")
            lines.append("")

    plan_primitives = (result.last_plan or {}).get("primitives") or []
    if plan_primitives and result.success:
        lines.append("## Frozen Parameters (Fixed After Successful Agent Tuning)")
        lines.append("")
        plan_summary = result.last_plan.get("plan_summary") or result.last_plan.get(
            "task_summary"
        )
        if plan_summary:
            lines.append(f"- Plan summary: {plan_summary}")
        lines.append("- Full primitive sequence:")
        for j, primitive in enumerate(plan_primitives, start=1):
            tool = primitive.get("tool", "?")
            params = primitive.get("params") or {}
            note = primitive.get("note") or ""
            suffix = f" ({note})" if note else ""
            lines.append(f"  - {j}. `{tool}` parameters: {params}{suffix}")
        lines.append("")

    if result.validation_runs:
        passed = sum(1 for r in result.validation_runs if r.get("success"))
        total = len(result.validation_runs)
        lines.append("## Frozen-Parameter Validation (Without Agent)")
        lines.append("")
        lines.append(f"- Validation runs: {total}, passed: **{passed}/{total}**")
        lines.append(
            "- Notes: Repeat execution with the final agent parameters, retaining primitive and final checks; "
            "failures do not invoke the LLM."
        )
        lines.append("")
        for record in result.validation_runs:
            vi = record.get("run", "?")
            ok = bool(record.get("success"))
            ev = record.get("evaluation") or {}
            reason = ev.get("reason", "?")
            reason_label = _REASON_LABELS.get(str(reason), str(reason))
            lines.append(f"### Validation Run {vi} — **{_fmt_bool(ok)}** ({reason_label})")
            lines.append("")
            if record.get("fail_primitive_index") is not None and not ok:
                lines.append(
                    f"- Failed primitive: {int(record['fail_primitive_index']) + 1}"
                )
            if ev.get("xy_distance_m") is not None:
                lines.append(f"- Horizontal offset: {ev['xy_distance_m']:.4f} m")
            if ev.get("z_relative_m") is not None:
                lines.append(f"- Relative height: {ev['z_relative_m']:.4f} m")
            lines.append("")
            lines.append("#### Executed Primitives")
            lines.append("")
            primitive_results = record.get("primitive_results") or []
            if primitive_results:
                lines.extend(_primitive_lines(primitive_results))
            else:
                lines.append("  (No primitive records)")
            lines.append("")

    for record in result.history:
        event = record.get("event")
        attempt = record.get("run", record.get("attempt", "?"))
        ev = record.get("evaluation") or record.get("primitive_check") or {}
        reason = ev.get("reason", "?")
        reason_label = _REASON_LABELS.get(str(reason), str(reason))
        if event == "primitive_fail":
            prim_i = int(record.get("primitive_index", 0)) + 1
            lines.append(
                f"## Retry {attempt} — Primitive {prim_i} Failed ({reason_label})"
            )
        else:
            lines.append(f"## Attempt {attempt}")
        lines.append("")
        lines.append(
            f"- Verified primitives: "
            f"{record.get('verified_count', len(result.verified_primitives))}"
        )
        lines.append(f"- Plan summary: {record.get('plan_summary') or '(none)'}")
        record_primitives = record.get("primitives") or []
        if record_primitives:
            lines.append("- Planned primitives:")
            for j, primitive in enumerate(record_primitives, start=1):
                tool = primitive.get("tool", "?")
                note = primitive.get("note") or ""
                params = primitive.get("params") or {}
                suffix = f" ({note})" if note else ""
                lines.append(f"  - {j}. `{tool}` parameters: {params}{suffix}")
        if event == "run_complete":
            lines.append(
                f"- Evaluation: **{_fmt_bool(bool(ev.get('success')))}** ({reason_label})"
            )
        elif event == "primitive_fail":
            lines.append(f"- Primitive check: **Failed** ({reason_label})")
        if ev and event == "run_complete":
            xy = ev.get("xy_distance_m")
            zr = ev.get("z_relative_m")
            if xy is not None:
                lines.append(f"- Horizontal offset: {xy:.4f} m")
            if zr is not None:
                lines.append(f"- Relative height: {zr:.4f} m (relative to the basket center)")
            if ev.get("object_pos"):
                lines.append(f"- Object position: {ev['object_pos']}")
            if ev.get("target_object_pos"):
                lines.append(f"- Target position: {ev['target_object_pos']}")
        lines.append("")
        lines.append("### Executed Primitives")
        lines.append("")
        primitive_results = record.get("primitive_results") or []
        if primitive_results:
            lines.extend(_primitive_lines(primitive_results))
        else:
            lines.append("  (No primitive records)")
        lines.append("")

    lines.extend(_primitive_revision_lines(result.primitive_revisions))

    lines.append("## Conclusion")
    lines.append("")
    if result.success:
        if resolved.get("source_object") and resolved.get("target_container"):
            lines.append(
                f"Over {result.attempts} tuning attempts, the agent succeeded "
                f"{len(result.learning_successes) or 1} time(s), placing "
                f"`{resolved.get('source_object')}` into "
                f"`{resolved.get('target_container')}`."
            )
        else:
            lines.append(f"The agent completed the task within {result.attempts} tuning attempts.")
        if result.validation_runs:
            passed = sum(1 for r in result.validation_runs if r.get("success"))
            total = len(result.validation_runs)
            if passed == total:
                lines.append(
                    f"All {passed}/{total} frozen-parameter validation runs passed; the parameters can be scripted for ongoing collection."
                )
            else:
                lines.append(
                    f"Only {passed}/{total} frozen-parameter validation runs passed. "
                    f"The parameters are not stable enough; continue tuning or reconsider the acceptance criteria."
                )
    else:
        ev = result.last_evaluation or {}
        reason = ev.get("reason", "?")
        reason_label = _REASON_LABELS.get(str(reason), str(reason))
        lines.append(f"No attempt met the criteria. Last failure reason: **{reason_label}**.")
        lines.append("")
        lines.append(
            "Review grasp height (world_top_inset), lift distance (dz), and "
            "placement height (bottom_clearance)."
        )
    lines.append("")

    return "\n".join(lines)


def write_experiment_report(
    result: TaskAgentResult,
    *,
    task_text: str,
    scene_yaml_path: Path,
    llm_model: str,
    output_dir: Path | None = None,
) -> Path:
    """Write markdown report; also updates ``latest.md`` in the report directory."""
    out_dir = (output_dir or _DEFAULT_REPORT_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    body = build_report_markdown(
        result,
        task_text=task_text,
        scene_yaml_path=scene_yaml_path,
        llm_model=llm_model,
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stamped = out_dir / f"agent_report_{stamp}.md"
    latest = out_dir / "latest.md"

    stamped.write_text(body, encoding="utf-8")
    latest.write_text(body, encoding="utf-8")
    return stamped
