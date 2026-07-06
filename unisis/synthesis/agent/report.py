"""Write a Chinese markdown experiment report after an agent run."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from unisis.synthesis.agent.runner_types import TaskAgentResult

_DEFAULT_REPORT_DIR = Path(__file__).resolve().parents[3] / "output" / "agent_reports"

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
    "UNSUPPORTED_SUBTASK_ACTION": "暂不支持的 subtask 类型",
    "UNKNOWN_SUBTASK_ACTION": "未知 subtask 类型",
}


def _fmt_bool(success: bool) -> str:
    return "成功" if success else "失败"


def _primitive_lines(primitive_results: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for i, row in enumerate(primitive_results, start=1):
        tool = row.get("tool", "?")
        ok = row.get("ok", True)
        status = "完成" if ok else f"报错：{row.get('error', '?')}"
        elapsed = row.get("elapsed_s")
        timing = f"，耗时 {elapsed}s" if elapsed is not None else ""
        params = row.get("params") or row.get("detail", {})
        if isinstance(params, dict) and "tool" in row and "params" not in row:
            params = row.get("params", {})
        chk = row.get("primitive_check") or {}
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
        prim_i = int(session.get("primitive_index", 0)) + 1
        tool = session.get("tool", "?")
        run = session.get("run", "?")
        lines.append(f"### 第 {prim_i} 个 primitive `{tool}`（run {run}）")
        lines.append("")
        turns = session.get("turns") or []
        if not turns:
            sims = session.get("simulation_attempts") or []
            lines.append(f"- 仿真尝试 {len(sims)} 次，无 LLM 修订轮次")
            lines.append("")
            continue
        for turn in turns:
            attempt = turn.get("attempt", "?")
            reason = str((turn.get("primitive_check") or {}).get("reason", "?"))
            reason_zh = _REASON_ZH.get(reason, reason)
            lines.append(f"- 尝试 {attempt} 失败（{reason_zh}）")
            revised = turn.get("revised_primitive") or {}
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

    plan_subgoals = (result.last_plan or {}).get("subgoals") or []
    if plan_subgoals:
        lines.append("## Task/Subtask 分解")
        lines.append("")
        if result.last_plan.get("task_summary"):
            lines.append(f"- Task 摘要：{result.last_plan['task_summary']}")
        for j, subgoal in enumerate(plan_subgoals, start=1):
            status = "完成" if j <= len(result.verified_subtasks) else "未完成"
            lines.append(
                f"  - {j}. `{subgoal.get('action', '?')}` "
                f"{subgoal.get('instruction', '')} — {status}"
            )
        lines.append("")

    if result.verified_primitives:
        lines.append("## 已锁定 primitive（纠偏后保留）")
        lines.append("")
        for j, primitive in enumerate(result.verified_primitives, start=1):
            lines.append(
                f"  - {j}. `{primitive.get('tool')}` "
                f"参数 {primitive.get('params') or {}}"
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
                f"- 本轮调参曾出现的失败类型："
                f"{', '.join(_REASON_ZH.get(r, r) for r in uniq)}"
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
            for j, primitive in enumerate(record.get("primitives") or [], start=1):
                tool = primitive.get("tool", "?")
                params = primitive.get("params") or {}
                if params:
                    lines.append(f"  - {j}. `{tool}` {params}")
            lines.append("")

    plan_primitives = (result.last_plan or {}).get("primitives") or []
    if plan_primitives and result.success:
        lines.append("## 冻结参数（Agent 调参成功后固定）")
        lines.append("")
        plan_summary = result.last_plan.get("plan_summary") or result.last_plan.get(
            "task_summary"
        )
        if plan_summary:
            lines.append(f"- 计划摘要：{plan_summary}")
        lines.append("- 完整 primitive 序列：")
        for j, primitive in enumerate(plan_primitives, start=1):
            tool = primitive.get("tool", "?")
            params = primitive.get("params") or {}
            note = primitive.get("note") or ""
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
            "- 说明：使用 Agent 最终参数重复执行，仍做 primitive/终局检查，"
            "失败不调用 LLM。"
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
            if record.get("fail_primitive_index") is not None and not ok:
                lines.append(
                    f"- 失败 primitive：第 {int(record['fail_primitive_index']) + 1} 个"
                )
            if ev.get("xy_distance_m") is not None:
                lines.append(f"- 水平偏差：{ev['xy_distance_m']:.4f} m")
            if ev.get("z_relative_m") is not None:
                lines.append(f"- 相对高度：{ev['z_relative_m']:.4f} m")
            lines.append("")
            lines.append("#### 执行 primitive")
            lines.append("")
            primitive_results = record.get("primitive_results") or []
            if primitive_results:
                lines.extend(_primitive_lines(primitive_results))
            else:
                lines.append("  （无 primitive 记录）")
            lines.append("")

    for record in result.history:
        event = record.get("event")
        attempt = record.get("run", record.get("attempt", "?"))
        ev = record.get("evaluation") or record.get("primitive_check") or {}
        reason = ev.get("reason", "?")
        reason_zh = _REASON_ZH.get(str(reason), str(reason))
        if event == "primitive_fail":
            prim_i = int(record.get("primitive_index", 0)) + 1
            lines.append(
                f"## 重试 {attempt} — 第 {prim_i} 个 primitive 失败（{reason_zh}）"
            )
        else:
            lines.append(f"## 第 {attempt} 轮")
        lines.append("")
        lines.append(
            f"- 已验证 primitive 数："
            f"{record.get('verified_count', len(result.verified_primitives))}"
        )
        lines.append(f"- 计划摘要：{record.get('plan_summary') or '(无)'}")
        record_primitives = record.get("primitives") or []
        if record_primitives:
            lines.append("- 计划 primitive：")
            for j, primitive in enumerate(record_primitives, start=1):
                tool = primitive.get("tool", "?")
                note = primitive.get("note") or ""
                params = primitive.get("params") or {}
                suffix = f"（{note}）" if note else ""
                lines.append(f"  - {j}. `{tool}` 参数 {params}{suffix}")
        if event == "run_complete":
            lines.append(
                f"- 判定：**{_fmt_bool(bool(ev.get('success')))}**（{reason_zh}）"
            )
        elif event == "primitive_fail":
            lines.append(f"- primitive 检查：**失败**（{reason_zh}）")
        if ev and event == "run_complete":
            xy = ev.get("xy_distance_m")
            zr = ev.get("z_relative_m")
            if xy is not None:
                lines.append(f"- 水平偏差：{xy:.4f} m")
            if zr is not None:
                lines.append(f"- 相对高度：{zr:.4f} m（相对篮子中心）")
            if ev.get("object_pos"):
                lines.append(f"- 物体位置：{ev['object_pos']}")
            if ev.get("target_object_pos"):
                lines.append(f"- 目标位置：{ev['target_object_pos']}")
        lines.append("")
        lines.append("### 执行 primitive")
        lines.append("")
        primitive_results = record.get("primitive_results") or []
        if primitive_results:
            lines.extend(_primitive_lines(primitive_results))
        else:
            lines.append("  （无 primitive 记录）")
        lines.append("")

    lines.extend(_primitive_revision_lines(result.primitive_revisions))

    lines.append("## 最终结论")
    lines.append("")
    if result.success:
        if resolved.get("source_object") and resolved.get("target_container"):
            lines.append(
                f"Agent 在第 {result.attempts} 轮调参周期内累计成功 "
                f"{len(result.learning_successes) or 1} 次，将 "
                f"`{resolved.get('source_object')}` 放入 "
                f"`{resolved.get('target_container')}`。"
            )
        else:
            lines.append(f"Agent 在第 {result.attempts} 轮调参周期内完成任务。")
        if result.validation_runs:
            passed = sum(1 for r in result.validation_runs if r.get("success"))
            total = len(result.validation_runs)
            if passed == total:
                lines.append(
                    f"冻结参数复检 {passed}/{total} 全部通过，可固化为脚本长期采集。"
                )
            else:
                lines.append(
                    f"冻结参数复检仅 {passed}/{total} 通过，"
                    f"参数稳定性不足，建议继续调参或放宽判定。"
                )
    else:
        ev = result.last_evaluation or {}
        reason = ev.get("reason", "?")
        reason_zh = _REASON_ZH.get(str(reason), str(reason))
        lines.append(f"全部尝试未达标。最后一次失败原因：**{reason_zh}**。")
        lines.append("")
        lines.append(
            "建议关注：抓取高度（world_top_inset）、抬高距离（dz）、"
            "放置高度（bottom_clearance）。"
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
