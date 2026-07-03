"""Write a Chinese markdown experiment report after an agent run."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from unisis.synthesis.agent.runner import TaskAgentResult

_DEFAULT_REPORT_DIR = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "synthesis"
    / "demo"
    / "agent_reports"
)

_REASON_ZH = {
    "OK": "成功",
    "NOT_IN_BASKET": "物体不在篮子内",
    "XY_OFFSET": "水平偏差过大",
    "Z_OFFSET": "高度不对",
    "POSE_UNAVAILABLE": "无法读取位姿",
    "NOT_GRASPED": "未夹住物体",
    "NOT_LIFTED": "物体未抬起",
    "EE_TOO_FAR": "末端离物体太远",
    "OBJECT_DETACHED": "物体脱离夹爪",
    "EXEC_ERROR": "执行报错",
}


def _fmt_bool(success: bool) -> str:
    return "成功" if success else "失败"


def _step_lines(step_results: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for i, row in enumerate(step_results, start=1):
        tool = row.get("tool", "?")
        ok = row.get("ok", True)
        status = "完成" if ok else f"报错：{row.get('error', '?')}"
        elapsed = row.get("elapsed_s")
        timing = f"，耗时 {elapsed}s" if elapsed is not None else ""
        params = row.get("params") or row.get("detail", {})
        if isinstance(params, dict) and "tool" in row and "params" not in row:
            params = row.get("params", {})
        chk = row.get("step_check") or {}
        chk_reason = chk.get("reason")
        chk_txt = ""
        if chk_reason and chk_reason != "OK":
            chk_txt = f"，检查失败：{_REASON_ZH.get(str(chk_reason), chk_reason)}"
        elif chk:
            chk_txt = "，检查通过"
        lines.append(f"  {i}. **{tool}** — {status}{timing}{chk_txt}")
    return lines


def _primitive_revision_lines(revisions: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    if not revisions:
        return lines
    lines.append("## Primitive 调参对话")
    lines.append("")
    for session in revisions:
        step_i = int(session.get("step_index", 0)) + 1
        tool = session.get("tool", "?")
        run = session.get("run", "?")
        lines.append(f"### 第 {step_i} 步 `{tool}`（run {run}）")
        lines.append("")
        turns = session.get("turns") or []
        if not turns:
            sims = session.get("simulation_attempts") or []
            lines.append(f"- 仿真尝试 {len(sims)} 次，无 LLM 修订轮次")
            lines.append("")
            continue
        for turn in turns:
            attempt = turn.get("attempt", "?")
            reason = str((turn.get("step_check") or {}).get("reason", "?"))
            reason_zh = _REASON_ZH.get(reason, reason)
            lines.append(f"- 尝试 {attempt} 失败（{reason_zh}）")
            revised = turn.get("revised_step") or {}
            scene_analysis = str(revised.get("scene_analysis", "") or "").strip()
            failure_analysis = str(revised.get("failure_analysis", "") or "").strip()
            if scene_analysis:
                lines.append(f"  - 场景分析：{scene_analysis}")
            if failure_analysis:
                lines.append(f"  - 失败分析：{failure_analysis}")
            adjustment = revised.get("adjustment_zh")
            if adjustment:
                lines.append(f"  - 修订：{adjustment}")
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

    lines.append("# Agent 实验报告")
    lines.append("")
    lines.append(f"- 生成时间：{now}")
    lines.append(f"- 总体结果：**{_fmt_bool(result.success)}**")
    lines.append(f"- 尝试轮数：{result.attempts}")
    lines.append(f"- LLM 模型：{llm_model}")
    lines.append("")

    lines.append("## 任务与场景")
    lines.append("")
    lines.append(f"- 任务描述：{task_text}")
    lines.append(f"- 场景文件：`{scene_yaml_path}`")
    lines.append("")

    lines.append("## 任务解析（LLM）")
    lines.append("")
    resolved = result.resolved or {}
    lines.append(f"- 抓取物体：`{resolved.get('source_object', '?')}`")
    lines.append(f"- 目标容器：`{resolved.get('target_container', '?')}`")
    lines.append(f"- 目标区域：`{resolved.get('target_region', '?')}`")
    if resolved.get("rationale"):
        lines.append(f"- 说明：{resolved['rationale']}")
    lines.append("")

    if result.verified_steps:
        lines.append("## 已锁定步骤（纠偏后保留）")
        lines.append("")
        for j, step in enumerate(result.verified_steps, start=1):
            lines.append(
                f"  - {j}. `{step.get('tool')}` 参数 {step.get('params') or {}}"
            )
        lines.append("")

    if result.learning_successes:
        lines.append("## Agent 多学记录（调参阶段成功轮次）")
        lines.append("")
        lines.append(
            f"- 目标成功次数：{len(result.learning_successes)} "
            f"（满 {len(result.learning_successes)} 次后才进入冻结复检）"
        )
        all_fail_types: list[str] = []
        for record in result.learning_successes:
            all_fail_types.extend(record.get("prior_failure_reasons") or [])
        if all_fail_types:
            uniq = sorted(set(all_fail_types))
            lines.append(
                f"- 本轮调参曾出现的失败类型：{', '.join(_REASON_ZH.get(r, r) for r in uniq)}"
            )
        lines.append("")
        for record in result.learning_successes:
            ri = record.get("run", "?")
            factors = record.get("success_factors_zh") or ""
            lines.append(f"### 成功第 {ri} 轮")
            lines.append("")
            if record.get("adjustment_zh"):
                lines.append(f"- 策略：{record['adjustment_zh']}")
            if factors:
                lines.append(f"- 成功因素：{factors}")
            ev = record.get("evaluation") or {}
            if ev.get("xy_distance_m") is not None:
                lines.append(f"- 水平偏差：{ev['xy_distance_m']:.4f} m")
            lines.append("")
            lines.append("#### 关键参数")
            lines.append("")
            for j, step in enumerate(record.get("plan_steps") or [], start=1):
                tool = step.get("tool", "?")
                params = step.get("params") or {}
                if params:
                    lines.append(f"  - {j}. `{tool}` {params}")
            lines.append("")

    plan_steps = (result.last_plan or {}).get("steps") or []
    if plan_steps and result.success:
        lines.append("## 冻结参数（Agent 调参成功后固定）")
        lines.append("")
        if result.last_plan.get("plan_summary"):
            lines.append(f"- 计划摘要：{result.last_plan['plan_summary']}")
        lines.append("- 完整步骤：")
        for j, step in enumerate(plan_steps, start=1):
            tool = step.get("tool", "?")
            params = step.get("params") or {}
            note = step.get("note") or ""
            suffix = f"（{note}）" if note else ""
            lines.append(f"  - {j}. `{tool}` 参数 {params}{suffix}")
        lines.append("")

    if result.validation_runs:
        passed = sum(1 for r in result.validation_runs if r.get("success"))
        total = len(result.validation_runs)
        lines.append("## 冻结参数复检（无 Agent）")
        lines.append("")
        lines.append(f"- 复检轮数：{total}，通过：**{passed}/{total}**")
        lines.append(
            "- 说明：使用 Agent 最终参数重复执行，仍做步级/终局检查，失败不调用 LLM。"
        )
        lines.append("")
        for record in result.validation_runs:
            vi = record.get("run", "?")
            ok = bool(record.get("success"))
            ev = record.get("evaluation") or {}
            reason = ev.get("reason", "?")
            reason_zh = _REASON_ZH.get(str(reason), str(reason))
            lines.append(f"### 复检第 {vi} 轮 — **{_fmt_bool(ok)}**（{reason_zh}）")
            lines.append("")
            if record.get("fail_step_index") is not None and not ok:
                lines.append(f"- 失败步骤：第 {int(record['fail_step_index']) + 1} 步")
            if ev.get("xy_distance_m") is not None:
                lines.append(f"- 水平偏差：{ev['xy_distance_m']:.4f} m")
            if ev.get("z_relative_m") is not None:
                lines.append(f"- 相对高度：{ev['z_relative_m']:.4f} m")
            lines.append("")
            lines.append("#### 执行步骤")
            lines.append("")
            step_results = record.get("step_results") or []
            if step_results:
                lines.extend(_step_lines(step_results))
            else:
                lines.append("  （无步骤记录）")
            lines.append("")

    for record in result.history:
        event = record.get("event")
        attempt = record.get("run", record.get("attempt", "?"))
        ev = record.get("evaluation") or record.get("step_check") or {}
        reason = ev.get("reason", "?")
        reason_zh = _REASON_ZH.get(str(reason), str(reason))
        if event == "step_fail":
            step_i = int(record.get("step_index", 0)) + 1
            lines.append(f"## 重试 {attempt} — 第 {step_i} 步失败（{reason_zh}）")
        else:
            lines.append(f"## 第 {attempt} 轮")
        lines.append("")
        lines.append(
            f"- 已验证步数：{record.get('verified_count', len(result.verified_steps))}"
        )
        lines.append(f"- 计划摘要：{record.get('plan_summary') or '(无)'}")
        plan_steps = record.get("plan_steps") or []
        if plan_steps:
            lines.append("- 计划步骤：")
            for j, step in enumerate(plan_steps, start=1):
                tool = step.get("tool", "?")
                note = step.get("note") or ""
                params = step.get("params") or {}
                suffix = f"（{note}）" if note else ""
                lines.append(f"  - {j}. `{tool}` 参数 {params}{suffix}")
        if event == "run_complete":
            lines.append(
                f"- 判定：**{_fmt_bool(bool(ev.get('success')))}**（{reason_zh}）"
            )
        elif event == "step_fail":
            lines.append(f"- 步级检查：**失败**（{reason_zh}）")
        if ev and event == "run_complete":
            xy = ev.get("xy_distance_m")
            zr = ev.get("z_relative_m")
            if xy is not None:
                lines.append(f"- 水平偏差：{xy:.4f} m")
            if zr is not None:
                lines.append(f"- 相对高度：{zr:.4f} m（相对篮子中心）")
            if ev.get("object_pos"):
                lines.append(f"- 物体位置：{ev['object_pos']}")
            if ev.get("basket_pos"):
                lines.append(f"- 篮子位置：{ev['basket_pos']}")
        lines.append("")
        lines.append("### 执行步骤")
        lines.append("")
        step_results = record.get("step_results") or []
        if step_results:
            lines.extend(_step_lines(step_results))
        else:
            lines.append("  （无步骤记录）")
        lines.append("")

    lines.extend(_primitive_revision_lines(result.primitive_revisions))

    lines.append("## 最终结论")
    lines.append("")
    if result.success:
        lines.append(
            f"Agent 在第 {result.attempts} 轮调参周期内累计成功 "
            f"{len(result.learning_successes) or 1} 次，将 "
            f"`{resolved.get('source_object')}` 放入 "
            f"`{resolved.get('target_container')}`。"
        )
        if result.validation_runs:
            passed = sum(1 for r in result.validation_runs if r.get("success"))
            total = len(result.validation_runs)
            if passed == total:
                lines.append(
                    f"冻结参数复检 {passed}/{total} 全部通过，可固化为脚本长期采集。"
                )
            else:
                lines.append(
                    f"冻结参数复检仅 {passed}/{total} 通过，参数稳定性不足，建议继续调参或放宽判定。"
                )
    else:
        ev = result.last_evaluation or {}
        reason = ev.get("reason", "?")
        reason_zh = _REASON_ZH.get(str(reason), str(reason))
        lines.append(f"全部尝试未达标。最后一次失败原因：**{reason_zh}**。")
        lines.append("")
        lines.append(
            "建议关注：抓取高度（world_top_inset）、抬高距离（dz）、放置高度（bottom_clearance）。"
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
