"""LLM task agent: resolve objects, plan atomic steps, step-level check, retry."""

from __future__ import annotations

import copy
import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from unisis.synthesis.agent import agent_log
from unisis.synthesis.agent.evaluator import evaluate_pick_into_basket
from unisis.synthesis.agent.primitive_revise_session import PrimitiveReviseSession
from unisis.synthesis.agent.prompts import (
    SYSTEM_PLAN,
    SYSTEM_RESOLVE,
    SYSTEM_RESOLVE_AND_PLAN,
    build_revise_primitive_prompt,
    slim_tunable_params,
    system_revise_primitive,
    user_make_plan,
    user_resolve_and_plan,
    user_resolve_task,
)
from unisis.synthesis.agent.scene_context import build_scene_context
from unisis.synthesis.agent.scene_randomize import (
    prepare_stable_run_start,
    randomize_object_yaw,
    restore_run_local_state,
    snapshot_run_state,
    stabilize_before_task_motion,
)
from unisis.synthesis.agent.step_evaluator import StepEvalContext, evaluate_step
from unisis.synthesis.agent.tools import execute_primitive
from unisis.synthesis.utils import UnisisBaseEnv, open_gripper
from unisis.utils.llm_client import chat_completion_raw, parse_json_object
from unisis.utils.llm_config import LLMConfig


@dataclass
class TaskAgentResult:
    success: bool
    attempts: int
    resolved: dict[str, Any] = field(default_factory=dict)
    last_plan: dict[str, Any] = field(default_factory=dict)
    last_evaluation: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    verified_steps: list[dict[str, Any]] = field(default_factory=list)
    validation_runs: list[dict[str, Any]] = field(default_factory=list)
    learning_successes: list[dict[str, Any]] = field(default_factory=list)
    primitive_revisions: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _PlanPassOutcome:
    failed: bool
    run_results: list[dict[str, Any]]
    verified_steps: list[dict[str, Any]]
    fail_event: str | None = None
    fail_step_index: int | None = None
    fail_step_check: dict[str, Any] | None = None
    primitive_revisions: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _PrimitiveExecutionOutcome:
    result: dict[str, Any]
    step_check: dict[str, Any]
    attempts: list[dict[str, Any]]
    succeeded: bool
    revision_session: PrimitiveReviseSession | None = None


def _validate_plan(plan: dict[str, Any]) -> list[dict[str, Any]]:
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("LLM plan must contain a non-empty steps list")
    out: list[dict[str, Any]] = []
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"steps[{i}] must be an object")
        tool = step.get("tool")
        if not tool:
            raise ValueError(f"steps[{i}] missing tool")
        params = step.get("params") if isinstance(step.get("params"), dict) else {}
        out.append({"tool": str(tool), "params": params})
    return out


@dataclass
class _PendingStepRecheck:
    step_index: int
    step: dict[str, Any]
    deadline: float


def _collect_failure_reasons(history: list[dict[str, Any]]) -> list[str]:
    reasons: list[str] = []
    seen: set[str] = set()
    for record in history:
        event = record.get("event")
        if event in ("step_fail", "step_recheck_fail"):
            sc = record.get("step_check") or {}
        elif event == "run_complete":
            sc = record.get("evaluation") or {}
            if sc.get("success"):
                continue
        else:
            continue
        reason = str(sc.get("reason", "") or "")
        if not reason or reason == "OK" or reason in seen:
            continue
        seen.add(reason)
        reasons.append(reason)
    return reasons


def _summarize_plan_zh(steps: list[dict[str, Any]]) -> str:
    params = slim_tunable_params(steps)
    if not params:
        return "首次规划"
    return json.dumps(params, ensure_ascii=False, separators=(",", ":"))


def _params_revision_zh(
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


_REASON_ZH = {
    "NOT_GRASPED": "未夹住",
    "GRASP_CONTACT": "抓取位接触",
    "NOT_LIFTED": "未抬起",
    "XY_OFFSET": "放置水平偏差",
    "Z_OFFSET": "放置高度偏差",
    "NOT_IN_BASKET": "未入容器",
    "EXEC_ERROR": "执行错误",
}


def _derive_success_factors_zh(
    *,
    plan_steps: list[dict[str, Any]],
    evaluation: dict[str, Any],
    history: list[dict[str, Any]],
) -> str:
    parts: list[str] = []
    for step in plan_steps:
        tool = str(step.get("tool", ""))
        if tool not in {"grasp_object", "move_relative_pose", "put_into_region"}:
            continue
        params = step.get("params") or {}
        if params:
            parts.append(f"{tool}={params}")
    prior_fails = _collect_failure_reasons(history)
    if prior_fails:
        parts.append(f"此前失败类型={','.join(prior_fails)}")
    xy = evaluation.get("xy_distance_m")
    zr = evaluation.get("z_relative_m")
    if xy is not None:
        parts.append(f"终局xy偏差={float(xy):.3f}m")
    if zr is not None:
        parts.append(f"终局高度差={float(zr):.3f}m")
    return "；".join(parts)


def _cancel_superseded_rechecks(
    pending: list[_PendingStepRecheck],
    *,
    furthest_initial_pass: int,
) -> list[_PendingStepRecheck]:
    """Drop deferred rechecks for steps already passed by a later initial check."""
    if furthest_initial_pass < 0:
        return pending
    return [p for p in pending if p.step_index >= furthest_initial_pass]


def _needs_step_recheck(step: dict[str, Any]) -> bool:
    tool = str(step.get("tool", ""))
    if tool in ("close_gripper", "put_into_region"):
        return True
    if tool == "move_relative_pose":
        params = step.get("params") if isinstance(step.get("params"), dict) else {}
        return bool(params.get("grasped_object_name"))
    return False


def _validate_step(step: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(step, dict):
        raise ValueError("Revised step must be an object")
    tool = step.get("tool")
    if not tool:
        raise ValueError("Revised step missing tool")
    params = step.get("params") if isinstance(step.get("params"), dict) else {}
    return {"tool": str(tool), "params": params}


def _validate_revise_step(step: dict[str, Any]) -> dict[str, Any]:
    revised = _validate_step(step)
    for key in ("scene_analysis", "failure_analysis"):
        value = step.get(key)
        if value is not None and str(value).strip():
            revised[key] = str(value).strip()
    return revised


class TaskAgentRunner:
    def __init__(
        self,
        *,
        llm_config: LLMConfig,
        max_attempts: int = 3,
        verbose: bool = True,
        step_recheck_delay_s: float = 2.0,
        step_recheck_settle_steps: int = 40,
        max_primitive_retries: int = 5,
        validation_run_count: int = 3,
        min_agent_successes: int = 3,
        interactive_revision_guidance: bool = False,
    ):
        self.llm_config = llm_config
        self.min_agent_successes = max(1, int(min_agent_successes))
        # TODO: 暂时保留 min_agent_successes 参数，兼容 CLI 和后续实验配置。
        # 当前成功一次就进入冻结复检，不再用它作为 learning 阶段的多轮成功门槛。
        # 后续如果恢复多初始状态/多 yaw 的学习阶段，再把该参数接回成功判定和重试预算。
        self.max_step_retries = max(1, int(max_attempts))
        self.max_primitive_retries = max(1, int(max_primitive_retries))
        self.verbose = verbose
        self.step_recheck_delay_s = max(0.0, float(step_recheck_delay_s))
        self.step_recheck_settle_steps = max(0, int(step_recheck_settle_steps))
        self.validation_run_count = max(0, int(validation_run_count))
        self.interactive_revision_guidance = bool(interactive_revision_guidance)
        self._pump_env: UnisisBaseEnv | None = None
        self._learning_successes_for_prompt: list[dict[str, Any]] = []
        self._failure_reasons_for_prompt: list[str] = []

    def _call_llm(
        self,
        phase: str,
        system: str,
        user: str,
        *,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        if self.verbose:
            agent_log.log_llm_request(
                phase,
                system=system,
                user=user,
                history=history,
            )
            agent_log.log_llm_stream_start(phase)
        ui_pump = None
        if self._pump_env is not None:
            ui_pump = self._pump_env.pump_interactive_ui
        raw_text = chat_completion_raw(
            config=self.llm_config,
            system=system,
            user=user,
            history=history,
            temperature=0.2,
            on_token=agent_log.log_llm_stream_token if self.verbose else None,
            ui_pump=ui_pump,
        )
        if self.verbose:
            agent_log.log_llm_stream_end()
            agent_log.log_llm_response(phase, raw_text)
        return raw_text

    def _llm_json(
        self,
        phase: str,
        system: str,
        user: str,
        *,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        raw_text = self._call_llm(phase, system, user, history=history)
        if history is not None:
            history.append({"role": "user", "content": user})
            history.append({"role": "assistant", "content": raw_text})
        return parse_json_object(raw_text)

    def _merge_revised_step(
        self,
        failed_step: dict[str, Any],
        revised: dict[str, Any],
        step_check: dict[str, Any],
    ) -> dict[str, Any]:
        prior_params = (
            failed_step.get("params")
            if isinstance(failed_step.get("params"), dict)
            else {}
        )
        revised_params = (
            revised.get("params") if isinstance(revised.get("params"), dict) else {}
        )
        revised["params"] = {**prior_params, **revised_params}
        revised["adjustment_zh"] = _params_revision_zh(
            failed_step,
            revised,
            reason=str(step_check.get("reason", "")),
        )
        return revised

    def _read_revision_human_guidance(
        self,
        *,
        step_index: int,
        failed_step: dict[str, Any],
        step_check: dict[str, Any],
    ) -> str | None:
        if not self.interactive_revision_guidance:
            return None
        tool = str(failed_step.get("tool", ""))
        reason = str(step_check.get("reason", "") or "")
        prompt = (
            f"\n[primitive {step_index + 1} revise] {tool}"
            f" failed ({reason or 'unknown'}). "
            "人工引导（直接回车跳过）: "
        )
        try:
            line = input(prompt).strip()
        except EOFError:
            return None
        return line or None

    def resolve_task(self, scene: dict[str, Any]) -> dict[str, Any]:
        user = user_resolve_task(scene)
        raw = self._llm_json("resolve", SYSTEM_RESOLVE, user)
        for key in ("source_object", "target_container"):
            if key not in raw:
                raise ValueError(f"LLM resolve missing {key!r}: {raw}")
        return {
            "source_object": str(raw["source_object"]),
            "target_container": str(raw["target_container"]),
            "target_region": str(raw.get("target_region") or "contain_region"),
        }

    def resolve_and_plan(
        self,
        scene: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """One LLM call: map task to scene ids and emit the first motion plan."""
        # TODO: 这里的 user prompt 设计需要重做。
        # 当前只给 LLM 暴露 task、manipulable、containers 和 positions，
        # 等价于默认任务一定是“从物体列表里选一个 source，再从容器列表里选一个 target”。
        # 对非容器目标、关节操作、状态切换和组合任务，这个信息结构会误导规划。
        user = user_resolve_and_plan(scene)
        # TODO: 这里不应一次性让 LLM 同时解析任务、选择 primitive、填写参数。
        # 后续应改成渐进式披露：第一轮只披露 primitive 摘要，让模型选择需要的能力。
        # 第二轮再根据已选择的 primitive 暴露具体 schema、engine 和可调参数。
        # 这样可以避免 primitive 数量变多后 prompt 过长，也减少模型乱填参数。
        raw = self._llm_json("resolve_and_plan", SYSTEM_RESOLVE_AND_PLAN, user)
        for key in ("source_object", "target_container"):
            if key not in raw:
                raise ValueError(f"LLM resolve_and_plan missing {key!r}: {raw}")
        resolved = {
            "source_object": str(raw["source_object"]),
            "target_container": str(raw["target_container"]),
            "target_region": str(raw.get("target_region") or "contain_region"),
        }
        steps = _validate_plan(raw)
        plan = {
            "plan_summary": _summarize_plan_zh(steps),
            "adjustment_zh": _summarize_plan_zh(steps),
            "steps": steps,
        }
        # TODO: 这里后续需要增加 LLM 输出格式修复重试。
        # 当前缺字段或 steps schema 不合法会直接抛异常终止整个 agent。
        # 更合理的做法是把解析错误、期望 JSON schema、原始输出一起回传给 LLM，
        # 让模型在有限次数内重新生成符合结构约束的 resolved/plan。
        if self.verbose:
            agent_log.log_info(
                f"Resolved: source={resolved['source_object']} "
                f"container={resolved['target_container']}"
            )
            agent_log.log_adjustment_zh(plan["adjustment_zh"])
            agent_log.log_plan_summary(plan["plan_summary"], steps)
        return resolved, plan

    def make_plan(
        self,
        scene: dict[str, Any],
        resolved: dict[str, Any],
    ) -> dict[str, Any]:
        user = user_make_plan(scene, resolved, attempt=1, prior_failure=None)
        raw = self._llm_json("plan", SYSTEM_PLAN, user)
        steps = _validate_plan(raw)
        plan = {
            "plan_summary": _summarize_plan_zh(steps),
            "adjustment_zh": _summarize_plan_zh(steps),
            "steps": steps,
        }
        if self.verbose:
            agent_log.log_adjustment_zh(plan["adjustment_zh"])
            agent_log.log_plan_summary(plan["plan_summary"], steps)
        return plan

    def revise_primitive_params(
        self,
        scene: dict[str, Any],
        resolved: dict[str, Any],
        *,
        step_index: int,
        failed_step: dict[str, Any],
        step_check: dict[str, Any],
        locked_steps: list[dict[str, Any]],
        plan_steps: list[dict[str, Any]],
        session: PrimitiveReviseSession,
        attempt: int,
        result: dict[str, Any],
        fail_index: int | None = None,
        fail_tool: str = "",
        log_scope: str = "",
        llm_phase: str = "revise_step",
    ) -> dict[str, Any]:
        remaining = plan_steps[step_index + 1 :]
        human_guidance = self._read_revision_human_guidance(
            step_index=step_index,
            failed_step=failed_step,
            step_check=step_check,
        )
        if self.verbose and human_guidance:
            agent_log.log_info(
                f"Human revise guidance: {human_guidance}",
                scope=log_scope,
            )
        revise_prompt = build_revise_primitive_prompt(
            scene,
            resolved,
            step_index=step_index,
            failed_step=failed_step,
            step_check=step_check,
            locked_steps=locked_steps,
            remaining_steps=remaining,
            fail_index=fail_index,
            fail_tool=fail_tool,
            prior_learning_successes=self._learning_successes_for_prompt,
            prior_failure_reasons=self._failure_reasons_for_prompt,
            human_guidance=human_guidance,
            session=session,
        )
        revised = session.revise(
            self,
            user=revise_prompt.user,
            attempt=attempt,
            primitive=failed_step,
            result=result,
            step_check=step_check,
            llm_phase=llm_phase,
            validate_step=_validate_revise_step,
            merge_revised_step=self._merge_revised_step,
        )
        if self.verbose:
            scene_analysis = str(revised.get("scene_analysis", "") or "").strip()
            failure_analysis = str(revised.get("failure_analysis", "") or "").strip()
            if scene_analysis:
                agent_log.log_revise_analysis(
                    "场景分析",
                    scene_analysis,
                    scope=log_scope,
                )
            if failure_analysis:
                agent_log.log_revise_analysis(
                    "失败分析",
                    failure_analysis,
                    scope=log_scope,
                )
            agent_log.log_adjustment_zh(revised["adjustment_zh"], scope=log_scope)
            loc = f"step {step_index + 1}"
            if fail_index is not None and fail_index != step_index:
                loc = f"step {step_index + 1} (failure at {fail_index + 1})"
            agent_log.log_info(
                f"Revised {loc}: {revised['tool']}",
                scope=log_scope,
            )
            agent_log.log_info(
                "params=" + json.dumps(revised["params"], indent=2, ensure_ascii=False),
                scope=log_scope,
            )
        return revised

    def revise_task(
        self,
        scene: dict[str, Any],
        resolved: dict[str, Any],
        *,
        plan_steps: list[dict[str, Any]],
        verified_steps: list[dict[str, Any]],
        final_check: dict[str, Any],
    ) -> list[dict[str, Any]]:
        del scene, resolved, plan_steps, verified_steps, final_check
        raise NotImplementedError(
            "Task-level revision is not implemented yet. "
            "Primitive-level parameter revision is handled by "
            "revise_primitive_params()."
        )

    def _run_step_recheck(
        self,
        env: UnisisBaseEnv,
        *,
        pending: _PendingStepRecheck,
        resolved: dict[str, Any],
        ctx: StepEvalContext,
    ) -> dict[str, Any]:
        if self.step_recheck_settle_steps > 0:
            env.step(self.step_recheck_settle_steps)
        check = evaluate_step(env, step=pending.step, resolved=resolved, ctx=ctx)
        check["recheck"] = True
        check["recheck_delay_s"] = self.step_recheck_delay_s
        if self.verbose and check.get("success"):
            agent_log.log_step_recheck(
                pending.step_index,
                str(pending.step["tool"]),
                check,
            )
        return check

    def _process_due_rechecks(
        self,
        env: UnisisBaseEnv,
        *,
        pending: list[_PendingStepRecheck],
        resolved: dict[str, Any],
        ctx: StepEvalContext,
        verified_steps: list[dict[str, Any]],
        plan_steps: list[dict[str, Any]],
        furthest_initial_pass: int = -1,
        force_all: bool = False,
    ) -> tuple[list[_PendingStepRecheck], int | None, dict[str, Any] | None]:
        now = time.monotonic()
        remaining: list[_PendingStepRecheck] = []
        for item in sorted(pending, key=lambda p: p.deadline):
            if not force_all and now < item.deadline:
                remaining.append(item)
                continue
            if item.step_index < furthest_initial_pass:
                if self.verbose:
                    skip_tool = str(item.step["tool"])
                    skip_check = {
                        "close_gripper": "grasp",
                        "put_into_region": "place",
                        "move_relative_pose": "lift",
                    }.get(skip_tool, skip_tool)
                    agent_log.log_step_pass(
                        item.step_index,
                        skip_tool,
                        {
                            "success": True,
                            "reason": "OK",
                            "check": skip_check,
                        },
                        event="recheck_skip",
                    )
                if item.step_index == len(verified_steps):
                    verified_steps.append(copy.deepcopy(plan_steps[item.step_index]))
                continue
            check = self._run_step_recheck(
                env, pending=item, resolved=resolved, ctx=ctx
            )
            if not check.get("success"):
                remaining.extend(
                    p
                    for p in pending
                    if p.step_index not in {r.step_index for r in remaining}
                    and p.deadline > now
                    and p is not item
                )
                return remaining, item.step_index, check
            if item.step_index == len(verified_steps):
                verified_steps.append(copy.deepcopy(plan_steps[item.step_index]))
        return remaining, None, None

    def _execute_one_primitive(
        self,
        env: UnisisBaseEnv,
        primitive: dict[str, Any],
        *,
        primitive_index: int,
        total_primitives: int,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        detail = execute_primitive(env, primitive)
        detail["step_index"] = primitive_index
        detail["elapsed_s"] = round(time.monotonic() - t0, 2)
        detail["params"] = primitive.get("params", {})
        return detail

    def _execute_and_check_primitive(
        self,
        env: UnisisBaseEnv,
        primitive: dict[str, Any],
        *,
        resolved: dict[str, Any],
        eval_ctx: StepEvalContext,
        primitive_index: int,
        total_primitives: int,
        enable_agent_revision: bool,
        scene: dict[str, Any] | None,
        plan_steps: list[dict[str, Any]],
        locked_steps: list[dict[str, Any]],
        step_retry: int,
    ) -> _PrimitiveExecutionOutcome:
        primitive_initial_state = snapshot_run_state(env)
        original_tool = str(primitive.get("tool", ""))
        max_attempts = (
            self.max_primitive_retries
            if enable_agent_revision and scene is not None
            else 1
        )
        session: PrimitiveReviseSession | None = None
        if enable_agent_revision and scene is not None:
            session = PrimitiveReviseSession(
                step_index=primitive_index,
                tool=original_tool,
                run=step_retry,
                system=system_revise_primitive(original_tool),
            )
        result: dict[str, Any] = {}
        step_check: dict[str, Any] = {}
        succeeded = False
        log_scope = "Primitive"
        if self.verbose:
            agent_log.log_info(
                f"start adjusting primitive step "
                f"{primitive_index + 1}/{total_primitives}: {original_tool}",
                scope=log_scope,
            )

        for attempt in range(1, max_attempts + 1):
            current_primitive = plan_steps[primitive_index]
            try:
                result = self._execute_one_primitive(
                    env,
                    current_primitive,
                    primitive_index=primitive_index,
                    total_primitives=total_primitives,
                )
                result["ok"] = True
            except Exception as exc:
                tb_text = traceback.format_exc()
                result = {
                    "tool": current_primitive["tool"],
                    "ok": False,
                    "step_index": primitive_index,
                    "error": str(exc),
                    "traceback": tb_text,
                    "params": current_primitive.get("params", {}),
                }
                if self.verbose:
                    agent_log.log_tool_fail(
                        str(exc),
                        scope=log_scope,
                        traceback_text=tb_text,
                    )
                step_check = {
                    "success": False,
                    "reason": "EXEC_ERROR",
                    "check": "exec",
                    "message": str(exc),
                    "traceback": tb_text,
                }
            else:
                step_check = evaluate_step(
                    env,
                    step=current_primitive,
                    resolved=resolved,
                    ctx=eval_ctx,
                    result=result,
                )
                if self.verbose:
                    agent_log.log_step_check(
                        primitive_index,
                        str(current_primitive["tool"]),
                        step_check,
                        scope=log_scope,
                    )

            result["step_check"] = step_check
            if session is not None:
                session.record_simulation(
                    attempt=attempt,
                    primitive=current_primitive,
                    result=result,
                    step_check=step_check,
                )

            if result.get("ok") and step_check.get("success"):
                succeeded = True
                break

            if attempt >= max_attempts:
                break

            if session is None or scene is None:
                break

            if self.verbose:
                agent_log.log_info(
                    "failure: restored backend state",
                    scope=log_scope,
                )

            if self.verbose:
                agent_log.log_revise_start(
                    primitive_index,
                    original_tool,
                    fail_index=primitive_index,
                    scope=log_scope,
                )
            revised = self.revise_primitive_params(
                scene,
                resolved,
                step_index=primitive_index,
                failed_step=current_primitive,
                step_check=step_check,
                locked_steps=locked_steps,
                plan_steps=plan_steps,
                session=session,
                attempt=attempt,
                result=result,
                fail_index=primitive_index,
                fail_tool=original_tool,
                log_scope=log_scope,
                llm_phase="primitive_revise_step",
            )
            revised["tool"] = original_tool
            plan_steps[primitive_index] = revised
            restore_run_local_state(env, primitive_initial_state)

        attempts = session.primitive_attempts() if session is not None else []
        if session is not None:
            result["primitive_revision"] = session.to_json_safe()
        result["primitive_attempts"] = attempts
        return _PrimitiveExecutionOutcome(
            result=result,
            step_check=step_check,
            attempts=attempts,
            succeeded=succeeded,
            revision_session=session,
        )

    def _execute_plan_pass(
        self,
        env: UnisisBaseEnv,
        *,
        resolved: dict[str, Any],
        plan_steps: list[dict[str, Any]],
        enable_agent_revision: bool,
        scene: dict[str, Any] | None,
        step_retry: int,
        history: list[dict[str, Any]],
    ) -> _PlanPassOutcome:
        eval_ctx = StepEvalContext(
            source_object=str(resolved["source_object"]),
            basket_object=str(resolved["target_container"]),
        )
        run_results: list[dict[str, Any]] = []
        verified_steps: list[dict[str, Any]] = []
        primitive_revisions: list[dict[str, Any]] = []
        failed = False
        fail_event: str | None = None
        fail_step_index: int | None = None
        fail_step_check: dict[str, Any] | None = None

        def _register_step_failure(
            step_index: int,
            step: dict[str, Any],
            step_check: dict[str, Any],
            *,
            event: str,
        ) -> None:
            nonlocal failed, fail_event, fail_step_index, fail_step_check
            if self.verbose:
                params = (
                    step.get("params") if isinstance(step.get("params"), dict) else {}
                )
                agent_log.log_step_failure(
                    event=event,
                    step_index=step_index,
                    tool=str(step.get("tool", "")),
                    step_check=step_check,
                    step_params=params,
                )
            fail_event = event
            fail_step_index = step_index
            fail_step_check = step_check
            failed = True
            history.append(
                {
                    "run": step_retry,
                    "event": event,
                    "step_index": step_index,
                    "revise_index": step_index,
                    "tool": step["tool"],
                    "step_check": step_check,
                    "verified_count": len(verified_steps),
                    "plan_steps": copy.deepcopy(plan_steps),
                    "step_results": run_results,
                }
            )

        for i in range(len(plan_steps)):
            # TODO: 暂时停用 delayed recheck。
            # 当前目标是先让单个 primitive 的执行-检查-修正流程在本层闭环；
            # delayed recheck 失败不再注册 step_recheck_fail，也不会 break 回 run。
            # 后续稳定性检查需要重新设计为 primitive 内部或子目标级验证。

            step = plan_steps[i]
            outcome = self._execute_and_check_primitive(
                env,
                step,
                resolved=resolved,
                eval_ctx=eval_ctx,
                primitive_index=i,
                total_primitives=len(plan_steps),
                enable_agent_revision=enable_agent_revision,
                scene=scene,
                plan_steps=plan_steps,
                locked_steps=verified_steps,
                step_retry=step_retry,
            )
            result = outcome.result
            step_check = outcome.step_check
            run_results.append(result)
            step = plan_steps[i]
            if outcome.revision_session is not None:
                primitive_revisions.append(outcome.revision_session.to_json_safe())

            if outcome.succeeded:
                eval_ctx.checks.append(step_check)
            else:
                _register_step_failure(i, step, step_check, event="step_fail")
                break

            # TODO: delayed recheck 调度也先停用。
            # 成功的 primitive 直接进入 verified_steps，不再设置 recheck_pending。
            if i == len(verified_steps):
                verified_steps.append(copy.deepcopy(step))

        # TODO: 暂时不在 pass 结束时强制执行 delayed recheck。
        # 否则 recheck 失败仍会把控制流带回 run 的外层 retry。

        return _PlanPassOutcome(
            failed=failed,
            run_results=run_results,
            verified_steps=verified_steps,
            fail_event=fail_event,
            fail_step_index=fail_step_index,
            fail_step_check=fail_step_check,
            primitive_revisions=primitive_revisions,
        )

    def _run_validation_replays(
        self,
        env: UnisisBaseEnv,
        *,
        resolved: dict[str, Any],
        plan: dict[str, Any],
        pre_steps: int,
        randomize_target_yaw: bool,
    ) -> list[dict[str, Any]]:
        if self.validation_run_count <= 0:
            return []
        frozen_steps = copy.deepcopy(plan["steps"])
        runs: list[dict[str, Any]] = []
        for vi in range(1, self.validation_run_count + 1):
            if self.verbose:
                agent_log.log_header(
                    f"validation {vi}/{self.validation_run_count} "
                    "(frozen plan, checks on, no Agent)"
                )
            env.hard_reset_for_run()
            if randomize_target_yaw:
                yaw_deg = randomize_object_yaw(env, str(resolved["source_object"]))
                if self.verbose:
                    agent_log.log_info(
                        f"Target {resolved['source_object']} random yaw={yaw_deg:.1f}°"
                    )
            prepare_stable_run_start(env, pre_steps=pre_steps)
            outcome = self._execute_plan_pass(
                env,
                resolved=resolved,
                plan_steps=copy.deepcopy(frozen_steps),
                enable_agent_revision=False,
                scene=None,
                step_retry=vi,
                history=[],
            )
            if outcome.failed:
                last_eval = dict(outcome.fail_step_check or {})
                last_eval.setdefault("success", False)
                last_eval.setdefault("reason", "STEP_FAIL")
                last_eval["check"] = last_eval.get("check", "validation")
            else:
                last_eval = evaluate_pick_into_basket(
                    env,
                    object_name=str(resolved["source_object"]),
                    basket_name=str(resolved["target_container"]),
                    region=str(resolved.get("target_region") or "contain_region"),
                )
            run_success = (not outcome.failed) and bool(last_eval.get("success"))
            if self.verbose:
                agent_log.log_evaluation(last_eval)
            runs.append(
                {
                    "run": vi,
                    "event": "validation",
                    "success": run_success,
                    "plan_summary": plan.get("plan_summary"),
                    "plan_steps": copy.deepcopy(frozen_steps),
                    "step_results": outcome.run_results,
                    "evaluation": last_eval,
                    "fail_event": outcome.fail_event,
                    "fail_step_index": outcome.fail_step_index,
                }
            )
        return runs

    def run(
        self,
        env: UnisisBaseEnv,
        *,
        scene_yaml_path: Path,
        task_text: str,
        pre_steps: int = 100,
        randomize_target_yaw: bool = False,
    ) -> TaskAgentResult:
        self._pump_env = env
        scene = build_scene_context(
            env,
            scene_yaml_path=scene_yaml_path,
            task_text=task_text,
        )
        if self.verbose:
            agent_log.log_header(f"task: {task_text}")
            agent_log.log_scene_context(scene)

        resolved, plan = self.resolve_and_plan(scene)
        # TODO: 在进入 plan_steps 之前需要增加显式任务拆解层。
        # 当前 resolve_and_plan 默认只有一个 source_object 和一个 target_container，
        # 本质上只覆盖单目标 pick-place，不覆盖 A and B 这类多子目标任务。
        # 后续应先生成有序 subgoals，再分别选择 primitive、实例化参数并验证每个子目标。
        plan_steps = copy.deepcopy(plan["steps"])
        verified_steps: list[dict[str, Any]] = []
        history: list[dict[str, Any]] = []
        learning_successes: list[dict[str, Any]] = []
        last_eval: dict[str, Any] = {}
        last_run_results: list[dict[str, Any]] = []
        primitive_revisions: list[dict[str, Any]] = []
        step_retry = 0
        self._learning_successes_for_prompt = learning_successes
        self._failure_reasons_for_prompt = []

        env.hard_reset_for_run()
        if randomize_target_yaw:
            yaw_deg = randomize_object_yaw(env, str(resolved["source_object"]))
            if self.verbose:
                agent_log.log_info(
                    f"Target {resolved['source_object']} random yaw={yaw_deg:.1f}°"
                )
        stabilize_before_task_motion(env, pre_steps=pre_steps)
        run_initial_state = snapshot_run_state(env)

        while step_retry < self.max_step_retries:
            step_retry += 1

            if step_retry > 1:
                restore_run_local_state(env, run_initial_state)

            if self.verbose:
                learn_n = len(learning_successes)
                agent_log.log_header(
                    f"run {step_retry}/{self.max_step_retries} "
                    f"(success_records {learn_n}, "
                    f"verified {len(verified_steps)}/{len(plan_steps)} steps)"
                )

            # _execute_plan_pass 会顺序执行 primitive plan。
            # 单个 primitive 的执行、检查、恢复 state、修正和 retry
            # 已经在 _execute_and_check_primitive 内部闭环。
            # 只有 primitive 内部 retry 耗尽时，才返回 failed 给外层 while 兜底。
            outcome = self._execute_plan_pass(
                env,
                resolved=resolved,
                plan_steps=plan_steps,
                enable_agent_revision=True,
                scene=scene,
                step_retry=step_retry,
                history=history,
            )
            self._failure_reasons_for_prompt = _collect_failure_reasons(history)
            verified_steps = outcome.verified_steps
            last_run_results = outcome.run_results
            primitive_revisions.extend(outcome.primitive_revisions)
            failed = outcome.failed

            if failed:
                # primitive 内部 retry 已经耗尽；外层保留一次完整 plan 级兜底重试。
                continue

            last_eval = evaluate_pick_into_basket(
                env,
                object_name=str(resolved["source_object"]),
                basket_name=str(resolved["target_container"]),
                region=str(resolved.get("target_region") or "contain_region"),
            )
            history.append(
                {
                    "run": step_retry,
                    "event": "run_complete",
                    "plan_summary": plan.get("plan_summary"),
                    "plan_steps": copy.deepcopy(plan_steps),
                    "verified_count": len(verified_steps),
                    "step_results": last_run_results,
                    "evaluation": last_eval,
                }
            )
            if self.verbose:
                agent_log.log_evaluation(last_eval)

            if last_eval.get("success"):
                # 终局任务成功后跳出 retry loop，统一在循环外记录成功、
                # 冻结当前 plan_steps，并运行 validation replay。
                break

            # 能走到这里说明所有 primitive 都执行通过了，但终局任务判定失败。
            # 这已经不是单个 primitive 参数修正，应进入 task-level revision。
            plan_steps = self.revise_task(
                scene,
                resolved,
                plan_steps=plan_steps,
                verified_steps=verified_steps,
                final_check={**last_eval, "check": "final"},
            )

        if last_eval.get("success"):
            factors_zh = _derive_success_factors_zh(
                plan_steps=plan_steps,
                evaluation=last_eval,
                history=history,
            )
            learning_record = {
                "run": len(learning_successes) + 1,
                "event": "learning_success",
                "step_retry": step_retry,
                "plan_summary": plan.get("plan_summary"),
                "adjustment_zh": plan.get("adjustment_zh"),
                "success_factors_zh": factors_zh,
                "plan_steps": copy.deepcopy(plan_steps),
                "step_results": last_run_results,
                "evaluation": last_eval,
                "prior_failure_reasons": _collect_failure_reasons(history),
            }
            learning_successes.append(learning_record)
            history.append(learning_record)
            if self.verbose:
                agent_log.log_info(f"Learning success recorded: {factors_zh}")
            # TODO: 这里暂时取消多轮 learning success 门槛，成功一次就进入冻结复检。
            # min_agent_successes 参数保留但当前不参与判定，避免调试阶段反复随机 yaw。
            # 后续需要稳定性实验时，再恢复 len(learning_successes) >= min_agent_successes。
            plan["steps"] = copy.deepcopy(plan_steps)
            validation_runs = self._run_validation_replays(
                env,
                resolved=resolved,
                plan=plan,
                pre_steps=pre_steps,
                randomize_target_yaw=randomize_target_yaw,
            )
            return TaskAgentResult(
                success=True,
                attempts=step_retry,
                resolved=resolved,
                last_plan=plan,
                last_evaluation=last_eval,
                history=history,
                verified_steps=verified_steps,
                validation_runs=validation_runs,
                learning_successes=learning_successes,
                primitive_revisions=primitive_revisions,
            )
        else:
            plan["steps"] = copy.deepcopy(plan_steps)
            return TaskAgentResult(
                success=False,
                attempts=step_retry,
                resolved=resolved,
                last_plan=plan,
                last_evaluation=last_eval,
                history=history,
                verified_steps=verified_steps,
                primitive_revisions=primitive_revisions,
            )
