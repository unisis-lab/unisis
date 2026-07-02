"""LLM task agent: resolve objects, plan atomic steps, step-level check, retry."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from unisis.synthesis.agent import agent_log
from unisis.synthesis.agent.evaluator import evaluate_pick_into_basket
from unisis.synthesis.agent.prompts import (
    SYSTEM_PLAN,
    SYSTEM_RESOLVE,
    SYSTEM_RESOLVE_AND_PLAN,
    SYSTEM_REVISE_STEP,
    slim_tunable_params,
    user_make_plan,
    user_resolve_and_plan,
    user_resolve_task,
    user_revise_step,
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
from unisis.synthesis.agent.tools import execute_tool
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


@dataclass
class _PlanPassOutcome:
    failed: bool
    run_results: list[dict[str, Any]]
    verified_steps: list[dict[str, Any]]
    fail_event: str | None = None
    fail_step_index: int | None = None
    fail_step_check: dict[str, Any] | None = None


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


def _find_grasp_step_index(plan_steps: list[dict[str, Any]], before: int) -> int:
    for j in range(min(before, len(plan_steps) - 1), -1, -1):
        if str(plan_steps[j].get("tool")) == "grasp_object":
            return j
    return before


def _resolve_revise_index(
    plan_steps: list[dict[str, Any]],
    fail_index: int,
    step_check: dict[str, Any],
) -> int:
    """Grasp failures on close/lift should revise grasp_object, not empty close_gripper."""
    fail_tool = str(plan_steps[fail_index].get("tool", ""))
    check = str(step_check.get("check", ""))
    reason = str(step_check.get("reason", ""))
    if (
        fail_tool == "close_gripper"
        or check in {"grasp", "lift"}
        or reason
        in {
            "NOT_GRASPED",
            "NOT_LIFTED",
            "OBJECT_DETACHED",
        }
    ):
        return _find_grasp_step_index(plan_steps, fail_index)
    return fail_index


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
        return f"{prefix}：{tool} " + ", ".join(changes)
    return f"{prefix}：{tool} 保持参数"


_REASON_ZH = {
    "NOT_GRASPED": "未夹住",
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


class TaskAgentRunner:
    def __init__(
        self,
        *,
        llm_config: LLMConfig,
        max_attempts: int = 3,
        verbose: bool = True,
        step_recheck_delay_s: float = 2.0,
        step_recheck_settle_steps: int = 40,
        validation_run_count: int = 3,
        min_agent_successes: int = 3,
    ):
        self.llm_config = llm_config
        self.min_agent_successes = max(1, int(min_agent_successes))
        # TODO: 暂时保留 min_agent_successes 参数，兼容 CLI 和后续实验配置。
        # 当前成功一次就进入冻结复检，不再用它作为 learning 阶段的多轮成功门槛。
        # 后续如果恢复多初始状态/多 yaw 的学习阶段，再把该参数接回成功判定和重试预算。
        self.max_step_retries = max(1, int(max_attempts))
        self.verbose = verbose
        self.step_recheck_delay_s = max(0.0, float(step_recheck_delay_s))
        self.step_recheck_settle_steps = max(0, int(step_recheck_settle_steps))
        self.validation_run_count = max(0, int(validation_run_count))
        self._pump_env: UnisisBaseEnv | None = None
        self._learning_successes_for_prompt: list[dict[str, Any]] = []
        self._failure_reasons_for_prompt: list[str] = []

    def _llm_json(self, phase: str, system: str, user: str) -> dict[str, Any]:
        if self.verbose:
            agent_log.log_llm_request(phase, system=system, user=user)
            agent_log.log_llm_stream_start(phase)
        ui_pump = None
        if self._pump_env is not None:
            ui_pump = self._pump_env.pump_interactive_ui
        raw_text = chat_completion_raw(
            config=self.llm_config,
            system=system,
            user=user,
            temperature=0.2,
            on_token=agent_log.log_llm_stream_token if self.verbose else None,
            ui_pump=ui_pump,
        )
        if self.verbose:
            agent_log.log_llm_stream_end()
        return parse_json_object(raw_text)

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

    def revise_step(
        self,
        scene: dict[str, Any],
        resolved: dict[str, Any],
        *,
        step_index: int,
        failed_step: dict[str, Any],
        step_check: dict[str, Any],
        locked_steps: list[dict[str, Any]],
        plan_steps: list[dict[str, Any]],
        fail_index: int | None = None,
        fail_tool: str = "",
    ) -> dict[str, Any]:
        remaining = plan_steps[step_index + 1 :]
        user = user_revise_step(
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
        )
        raw = self._llm_json("revise_step", SYSTEM_REVISE_STEP, user)
        revised = _validate_step(raw)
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
        if self.verbose:
            agent_log.log_adjustment_zh(revised["adjustment_zh"])
            loc = f"step {step_index + 1}"
            if fail_index is not None and fail_index != step_index:
                loc = f"step {step_index + 1} (failure at {fail_index + 1})"
            agent_log.log_info(
                f"Revised {loc}: {revised['tool']} params={revised['params']}"
            )
        return revised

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

    def _execute_one_step(
        self,
        env: UnisisBaseEnv,
        step: dict[str, Any],
        *,
        step_index: int,
        total_steps: int,
    ) -> dict[str, Any]:
        note = step.get("note", "")
        if self.verbose:
            agent_log.log_tool_start(
                step_index + 1, total_steps, str(step["tool"]), str(note)
            )
        t0 = time.monotonic()
        detail = execute_tool(env, step)
        detail["step_index"] = step_index
        detail["elapsed_s"] = round(time.monotonic() - t0, 2)
        detail["params"] = step.get("params", {})
        if self.verbose:
            agent_log.log_tool_ok(float(detail["elapsed_s"]))
        return detail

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
        run_initial_state: Any | None,
    ) -> _PlanPassOutcome:
        eval_ctx = StepEvalContext(
            source_object=str(resolved["source_object"]),
            basket_object=str(resolved["target_container"]),
        )
        run_results: list[dict[str, Any]] = []
        pending_rechecks: list[_PendingStepRecheck] = []
        verified_steps: list[dict[str, Any]] = []
        failed = False
        furthest_initial_pass = -1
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
            if not enable_agent_revision:
                return
            if scene is None:
                return
            revise_index = _resolve_revise_index(plan_steps, step_index, step_check)
            revise_step = plan_steps[revise_index]
            verified_steps[:] = verified_steps[:revise_index]
            if run_initial_state is not None:
                restore_run_local_state(env, run_initial_state)
                if self.verbose:
                    agent_log.log_info("Step failure: restored backend state")
            if self.verbose:
                agent_log.log_revise_start(
                    revise_index,
                    str(revise_step.get("tool", "")),
                    fail_index=step_index,
                )
            revised = self.revise_step(
                scene,
                resolved,
                step_index=revise_index,
                failed_step=revise_step,
                step_check=step_check,
                locked_steps=verified_steps,
                plan_steps=plan_steps,
                fail_index=step_index,
                fail_tool=str(step.get("tool", "")),
            )
            if str(revise_step.get("tool")) == "grasp_object":
                revised["tool"] = "grasp_object"
            plan_steps[revise_index] = revised
            history.append(
                {
                    "run": step_retry,
                    "event": event,
                    "step_index": step_index,
                    "revise_index": revise_index,
                    "tool": step["tool"],
                    "step_check": step_check,
                    "verified_count": len(verified_steps),
                    "plan_steps": copy.deepcopy(plan_steps),
                    "step_results": run_results,
                }
            )

        for i in range(len(plan_steps)):
            remaining, fail_i, fail_check = self._process_due_rechecks(
                env,
                pending=pending_rechecks,
                resolved=resolved,
                ctx=eval_ctx,
                verified_steps=verified_steps,
                plan_steps=plan_steps,
                furthest_initial_pass=furthest_initial_pass,
            )
            pending_rechecks = remaining
            if fail_i is not None and fail_check is not None:
                _register_step_failure(
                    fail_i,
                    plan_steps[fail_i],
                    fail_check,
                    event="step_recheck_fail",
                )
                break

            step = plan_steps[i]
            try:
                result = self._execute_one_step(
                    env,
                    step,
                    step_index=i,
                    total_steps=len(plan_steps),
                )
                result["ok"] = True
            except Exception as exc:
                result = {
                    "tool": step["tool"],
                    "ok": False,
                    "step_index": i,
                    "error": str(exc),
                    "params": step.get("params", {}),
                }
                if self.verbose:
                    agent_log.log_tool_fail(str(exc))
                step_check = {
                    "success": False,
                    "reason": "EXEC_ERROR",
                    "check": "exec",
                    "message": str(exc),
                }
                run_results.append({**result, "step_check": step_check})
                _register_step_failure(i, step, step_check, event="step_fail")
                break

            step_check = evaluate_step(env, step=step, resolved=resolved, ctx=eval_ctx)
            result["step_check"] = step_check
            run_results.append(result)
            eval_ctx.checks.append(step_check)

            if self.verbose and step_check.get("success"):
                agent_log.log_step_check(i, str(step["tool"]), step_check)

            if not step_check.get("success"):
                _register_step_failure(i, step, step_check, event="step_fail")
                break

            furthest_initial_pass = max(furthest_initial_pass, i)
            pending_rechecks = _cancel_superseded_rechecks(
                pending_rechecks,
                furthest_initial_pass=furthest_initial_pass,
            )

            if _needs_step_recheck(step) and self.step_recheck_delay_s > 0:
                if self.verbose:
                    agent_log.log_recheck_scheduled(
                        i, str(step["tool"]), self.step_recheck_delay_s
                    )
                pending_rechecks.append(
                    _PendingStepRecheck(
                        step_index=i,
                        step=copy.deepcopy(step),
                        deadline=time.monotonic() + self.step_recheck_delay_s,
                    )
                )
                step_check["recheck_pending"] = True
            elif i == len(verified_steps):
                verified_steps.append(copy.deepcopy(step))

        if not failed and pending_rechecks:
            pending_rechecks, fail_i, fail_check = self._process_due_rechecks(
                env,
                pending=pending_rechecks,
                resolved=resolved,
                ctx=eval_ctx,
                verified_steps=verified_steps,
                plan_steps=plan_steps,
                furthest_initial_pass=furthest_initial_pass,
                force_all=True,
            )
            if fail_i is not None and fail_check is not None:
                _register_step_failure(
                    fail_i,
                    plan_steps[fail_i],
                    fail_check,
                    event="step_recheck_fail",
                )

        return _PlanPassOutcome(
            failed=failed,
            run_results=run_results,
            verified_steps=verified_steps,
            fail_event=fail_event,
            fail_step_index=fail_step_index,
            fail_step_check=fail_step_check,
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
                run_initial_state=None,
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

            # _execute_plan_pass 只执行当前 plan 的一次 pass，并返回是否有 step 失败。
            # 如果某个 step 失败，它会在内部调用 revise_step 修改 plan_steps。
            # 但修完以后不会在同一个 pass 里继续执行修订后的 plan。
            # 外层 while 会恢复 run_initial_state，并在下一轮从头重跑新的 plan_steps。
            outcome = self._execute_plan_pass(
                env,
                resolved=resolved,
                plan_steps=plan_steps,
                enable_agent_revision=True,
                scene=scene,
                step_retry=step_retry,
                history=history,
                run_initial_state=run_initial_state,
            )
            self._failure_reasons_for_prompt = _collect_failure_reasons(history)
            verified_steps = outcome.verified_steps
            last_run_results = outcome.run_results
            failed = outcome.failed

            if failed:
                # step 级失败时，_execute_plan_pass 已经修订了 plan_steps；
                # 下一轮会恢复初始 backend state，并从头执行修订后的 plan。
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

            # 能走到这里说明所有 step 都执行完了，但终局任务判定失败。
            # 当前先把 final evaluation 当成最后一步失败，让 LLM 修订最后一个 step。
            # TODO: 这里不应固定修最后一步；应根据 last_eval.reason 和 plan 结构
            # 定位真实需要修的 primitive，例如最近的 put_into_region/place step。
            failed_index = len(plan_steps) - 1
            verified_steps = verified_steps[:failed_index]
            step_check = {**last_eval, "check": "final"}
            plan_steps[failed_index] = self.revise_step(
                scene,
                resolved,
                step_index=failed_index,
                failed_step=plan_steps[failed_index],
                step_check=step_check,
                locked_steps=verified_steps,
                plan_steps=plan_steps,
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
            )
