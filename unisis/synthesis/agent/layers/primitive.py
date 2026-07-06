"""Primitive layer: execute, check, and revise one atomic tool call."""

from __future__ import annotations

import copy
import json
import time
import traceback
from typing import TYPE_CHECKING, Any

from unisis.synthesis.agent import agent_log
from unisis.synthesis.agent.primitive_evaluator import (
    PrimitiveEvalContext,
    evaluate_primitive,
)
from unisis.synthesis.agent.primitive_revise_session import PrimitiveReviseSession
from unisis.synthesis.agent.prompts import (
    build_revise_primitive_prompt,
    system_revise_primitive,
)
from unisis.synthesis.agent.runner_helpers import validate_revise_primitive
from unisis.synthesis.agent.runner_types import (
    PendingPrimitiveRecheck,
    PrimitiveExecutionOutcome,
)
from unisis.synthesis.agent.scene_context import build_primitive_scene_snapshot
from unisis.synthesis.agent.scene_randomize import (
    restore_run_local_state,
    snapshot_run_state,
)
from unisis.synthesis.agent.tools import execute_primitive
from unisis.synthesis.utils import UnisisBaseEnv

if TYPE_CHECKING:
    from unisis.synthesis.agent.runner import TaskAgentRunner


class PrimitiveLayer:
    def __init__(self, runner: TaskAgentRunner) -> None:
        self._runner = runner

    def revise_params(
        self,
        scene: dict[str, Any],
        resolved: dict[str, Any],
        *,
        primitive_index: int,
        failed_primitive: dict[str, Any],
        primitive_check: dict[str, Any],
        locked_primitives: list[dict[str, Any]],
        plan_primitives: list[dict[str, Any]],
        session: PrimitiveReviseSession,
        attempt: int,
        result: dict[str, Any],
        fail_index: int | None = None,
        fail_tool: str = "",
        log_scope: str = "",
        llm_phase: str = "revise_primitive",
        scene_before: dict[str, Any] | None = None,
        scene_after: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        remaining = plan_primitives[primitive_index + 1 :]
        human_guidance = self._read_revision_human_guidance(
            primitive_index=primitive_index,
            failed_primitive=failed_primitive,
            primitive_check=primitive_check,
        )
        if self._runner.verbose and human_guidance:
            agent_log.log_info(
                f"Human revise guidance: {human_guidance}",
                scope=log_scope,
            )
        revise_prompt = build_revise_primitive_prompt(
            scene,
            resolved,
            primitive_index=primitive_index,
            failed_primitive=failed_primitive,
            primitive_check=primitive_check,
            locked_primitives=locked_primitives,
            remaining_primitives=remaining,
            fail_index=fail_index,
            fail_tool=fail_tool,
            prior_learning_successes=self._runner._learning_successes_for_prompt,
            prior_failure_reasons=self._runner._failure_reasons_for_prompt,
            human_guidance=human_guidance,
            scene_before=scene_before,
            scene_after=scene_after,
        )
        revised = session.revise(
            self._runner,
            user=revise_prompt.user,
            attempt=attempt,
            primitive=failed_primitive,
            result=result,
            primitive_check=primitive_check,
            llm_phase=llm_phase,
            validate_primitive=validate_revise_primitive,
            merge_revised_primitive=self._merge_revised_primitive,
        )
        if self._runner.verbose:
            scene_analysis = str(revised.get("scene_analysis", "") or "").strip()
            failure_analysis = str(revised.get("failure_analysis", "") or "").strip()
            # if scene_analysis:
            #     agent_log.log_revise_analysis(
            #         "场景分析",
            #         scene_analysis,
            #         scope=log_scope,
            #     )
            # if failure_analysis:
            #     agent_log.log_revise_analysis(
            #         "失败分析",
            #         failure_analysis,
            #         scope=log_scope,
            #     )
            agent_log.log_adjustment_zh(revised["adjustment_zh"], scope=log_scope)
            loc = f"primitive {primitive_index + 1}"
            if fail_index is not None and fail_index != primitive_index:
                loc = f"primitive {primitive_index + 1} (failure at {fail_index + 1})"
            agent_log.log_info(
                f"Revised {loc}: {revised['tool']}",
                scope=log_scope,
            )
            agent_log.log_info(
                "params=" + json.dumps(revised["params"], indent=2, ensure_ascii=False),
                scope=log_scope,
            )
        return revised

    def revise_due_to_downstream_failure(
        self,
        env: UnisisBaseEnv,
        *,
        scene: dict[str, Any],
        resolved: dict[str, Any],
        primitive_index: int,
        downstream_failed_index: int,
        downstream_check: dict[str, Any],
        subtask_reason: str,
        locked_primitives: list[dict[str, Any]],
        plan_primitives: list[dict[str, Any]],
        subtask_retry: int,
    ) -> PrimitiveReviseSession:
        """Revise one earlier primitive because a later primitive exposed its issue."""
        failed_primitive = plan_primitives[primitive_index]
        original_tool = str(failed_primitive.get("tool", ""))
        downstream_primitive = plan_primitives[downstream_failed_index]
        downstream_tool = str(downstream_primitive.get("tool", ""))
        log_scope = "Primitive"
        if self._runner.verbose:
            agent_log.log_info(
                "Subtask root-cause revise: "
                f"primitive {primitive_index + 1} {original_tool} "
                f"because primitive {downstream_failed_index + 1} "
                f"{downstream_tool} failed",
                scope=log_scope,
            )
            agent_log.log_revise_start(
                primitive_index,
                original_tool,
                fail_index=downstream_failed_index,
                scope=log_scope,
            )

        session = PrimitiveReviseSession(
            primitive_index=primitive_index,
            tool=original_tool,
            run=subtask_retry,
            system=system_revise_primitive(original_tool),
        )
        primitive_check = {
            "success": False,
            "reason": "DOWNSTREAM_ROOT_CAUSE",
            "message": subtask_reason,
            "subtask_root_cause_reason": subtask_reason,
            "downstream_failed_index": downstream_failed_index,
            "downstream_failed_tool": downstream_tool,
            "downstream_check": copy.deepcopy(downstream_check),
        }
        result = {
            "tool": original_tool,
            "ok": False,
            "primitive_index": primitive_index,
            "params": failed_primitive.get("params", {}),
            "downstream_failed_index": downstream_failed_index,
            "downstream_failed_tool": downstream_tool,
            "downstream_check": copy.deepcopy(downstream_check),
        }
        operated_object = str(resolved.get("source_object", "") or "")
        scene_after = build_primitive_scene_snapshot(
            env, object_name=operated_object, include_object_obb=True
        )
        revised = self.revise_params(
            scene,
            resolved,
            primitive_index=primitive_index,
            failed_primitive=failed_primitive,
            primitive_check=primitive_check,
            locked_primitives=locked_primitives,
            plan_primitives=plan_primitives,
            session=session,
            attempt=1,
            result=result,
            fail_index=downstream_failed_index,
            fail_tool=downstream_tool,
            log_scope=log_scope,
            llm_phase="primitive_revise",
            scene_after=scene_after,
        )
        revised["tool"] = original_tool
        plan_primitives[primitive_index] = revised
        return session

    def execute(
        self,
        env: UnisisBaseEnv,
        primitive: dict[str, Any],
        *,
        resolved: dict[str, Any],
        eval_ctx: PrimitiveEvalContext,
        primitive_index: int,
        total_primitives: int,
        enable_agent_revision: bool,
        scene: dict[str, Any] | None,
        plan_primitives: list[dict[str, Any]],
        locked_primitives: list[dict[str, Any]],
        subtask_retry: int,
    ) -> PrimitiveExecutionOutcome:
        primitive_initial_state = snapshot_run_state(env)
        original_tool = str(primitive.get("tool", ""))
        max_attempts = (
            self._runner.max_primitive_retries
            if enable_agent_revision and scene is not None
            else 1
        )
        session: PrimitiveReviseSession | None = None
        if enable_agent_revision and scene is not None:
            session = PrimitiveReviseSession(
                primitive_index=primitive_index,
                tool=original_tool,
                run=subtask_retry,
                system=system_revise_primitive(original_tool),
            )
        result: dict[str, Any] = {}
        primitive_check: dict[str, Any] = {}
        succeeded = False
        log_scope = "Primitive"
        if self._runner.verbose:
            agent_log.log_info(
                f"start adjusting primitive "
                f"{primitive_index + 1}/{total_primitives}: {original_tool}",
                scope=log_scope,
            )

        for attempt in range(1, max_attempts + 1):
            current_primitive = plan_primitives[primitive_index]
            operated_object = str(resolved.get("source_object", "") or "")
            scene_before = build_primitive_scene_snapshot(
                env, object_name=operated_object, include_object_obb=True
            )
            try:
                result = self._execute_one(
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
                    "primitive_index": primitive_index,
                    "error": str(exc),
                    "params": current_primitive.get("params", {}),
                }
                if self._runner.verbose:
                    agent_log.log_tool_fail(
                        str(exc),
                        scope=log_scope,
                        traceback_text=tb_text,
                    )
                primitive_check = {
                    "success": False,
                    "reason": "EXEC_ERROR",
                    "message": tb_text,
                }
            else:
                primitive_check = evaluate_primitive(
                    env,
                    primitive=current_primitive,
                    resolved=resolved,
                    ctx=eval_ctx,
                    result=result,
                )
                if self._runner.verbose:
                    agent_log.log_primitive_check(
                        primitive_index,
                        str(current_primitive["tool"]),
                        primitive_check,
                        scope=log_scope,
                    )

            result["primitive_check"] = primitive_check
            if session is not None:
                session.record_simulation(
                    attempt=attempt,
                    primitive=current_primitive,
                    result=result,
                    primitive_check=primitive_check,
                )

            if result.get("ok") and primitive_check.get("success"):
                succeeded = True
                break

            if attempt >= max_attempts:
                break

            if session is None or scene is None:
                break

            scene_after = build_primitive_scene_snapshot(
                env, object_name=operated_object
            )

            if self._runner.verbose:
                agent_log.log_info(
                    "failure: restored backend state",
                    scope=log_scope,
                )
                agent_log.log_revise_start(
                    primitive_index,
                    original_tool,
                    fail_index=primitive_index,
                    scope=log_scope,
                )
            revised = self.revise_params(
                scene,
                resolved,
                primitive_index=primitive_index,
                failed_primitive=current_primitive,
                primitive_check=primitive_check,
                locked_primitives=locked_primitives,
                plan_primitives=plan_primitives,
                session=session,
                attempt=attempt,
                result=result,
                fail_index=primitive_index,
                fail_tool=original_tool,
                log_scope=log_scope,
                llm_phase="primitive_revise",
                scene_before=scene_before,
                scene_after=scene_after,
            )
            revised["tool"] = original_tool
            plan_primitives[primitive_index] = revised
            restore_run_local_state(env, primitive_initial_state)

        attempts = session.primitive_attempts() if session is not None else []
        if session is not None:
            result["primitive_revision"] = session.to_json_safe()
        result["primitive_attempts"] = attempts
        return PrimitiveExecutionOutcome(
            result=result,
            primitive_check=primitive_check,
            attempts=attempts,
            succeeded=succeeded,
            revision_session=session,
        )

    def _execute_one(
        self,
        env: UnisisBaseEnv,
        primitive: dict[str, Any],
        *,
        primitive_index: int,
        total_primitives: int,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        detail = execute_primitive(env, primitive)
        detail["primitive_index"] = primitive_index
        detail["elapsed_s"] = round(time.monotonic() - t0, 2)
        detail["params"] = primitive.get("params", {})
        return detail

    def _merge_revised_primitive(
        self,
        failed_primitive: dict[str, Any],
        revised: dict[str, Any],
        primitive_check: dict[str, Any],
    ) -> dict[str, Any]:
        from unisis.synthesis.agent.runner_helpers import params_revision_zh

        prior_params = (
            failed_primitive.get("params")
            if isinstance(failed_primitive.get("params"), dict)
            else {}
        )
        revised_params = (
            revised.get("params") if isinstance(revised.get("params"), dict) else {}
        )
        revised["params"] = {**prior_params, **revised_params}
        revised["adjustment_zh"] = params_revision_zh(
            failed_primitive,
            revised,
            reason=str(primitive_check.get("reason", "")),
        )
        return revised

    def _read_revision_human_guidance(
        self,
        *,
        primitive_index: int,
        failed_primitive: dict[str, Any],
        primitive_check: dict[str, Any],
    ) -> str | None:
        if not self._runner.interactive_revision_guidance:
            return None
        tool = str(failed_primitive.get("tool", ""))
        reason = str(primitive_check.get("reason", "") or "")
        prompt = (
            f"\n[primitive {primitive_index + 1} revise] {tool}"
            f" failed ({reason or 'unknown'}). "
            "人工引导（直接回车跳过）: "
        )
        line = self._runner._read_line(prompt)
        if line is None:
            return None
        line = line.strip()
        return line or None

    def _run_primitive_recheck(
        self,
        env: UnisisBaseEnv,
        *,
        pending: PendingPrimitiveRecheck,
        resolved: dict[str, Any],
        ctx: PrimitiveEvalContext,
    ) -> dict[str, Any]:
        if self._runner.primitive_recheck_settle_steps > 0:
            env.step(self._runner.primitive_recheck_settle_steps)
        check = evaluate_primitive(
            env, primitive=pending.primitive, resolved=resolved, ctx=ctx
        )
        check["recheck"] = True
        check["recheck_delay_s"] = self._runner.primitive_recheck_delay_s
        if self._runner.verbose and check.get("success"):
            agent_log.log_primitive_recheck(
                pending.primitive_index,
                str(pending.primitive["tool"]),
                check,
            )
        return check
