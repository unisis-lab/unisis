"""Subtask layer: plan primitives per subgoal, run pass, validation replays."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

from unisis.synthesis import UnisisBaseEnv
from unisis.synthesis.agent import agent_log
from unisis.synthesis.agent.primitive_evaluator import PrimitiveEvalContext
from unisis.synthesis.agent.prompts import (
    build_subtask_plan_prompt,
    build_subtask_primitive_revise_prompt,
)
from unisis.synthesis.agent.runner_helpers import (
    collect_failure_reasons,
    summarize_plan,
    validate_plan,
)
from unisis.synthesis.agent.runner_types import (
    Subgoal,
    SubtaskPlan,
    SubtaskPrimitiveRevisionDecision,
    SubtaskRetryOutcome,
    SubtaskRunOutcome,
)
from unisis.synthesis.agent.scene_randomize import (
    randomize_object_yaw,
    restore_run_local_state,
    snapshot_run_state,
)
from unisis.synthesis.agent.subtask_evaluator import evaluate_subtask

if TYPE_CHECKING:
    from unisis.synthesis.agent.runner import TaskAgentRunner


class SubtaskLayer:
    def __init__(self, runner: TaskAgentRunner) -> None:
        self._runner = runner

    def resolve_and_plan_combined(
        self,
        scene: dict[str, Any],
        *,
        subgoal: Subgoal | None = None,
    ) -> tuple[dict[str, Any], SubtaskPlan]:
        """Map one supported subtask to scene ids and emit its primitive plan."""
        plan_prompt = build_subtask_plan_prompt(scene, subgoal=subgoal)
        raw = self._runner._llm_json(
            "resolve_and_plan",
            plan_prompt.system,
            plan_prompt.user,
        )
        action = str(getattr(subgoal, "action", "") or "pick_place")
        if action == "set_turn_state":
            resolved = self._resolve_set_turn_state(raw, subgoal=subgoal)
        else:
            resolved = self._resolve_pick_place(raw)
        primitives = validate_plan(raw)
        plan = SubtaskPlan(
            plan_summary=summarize_plan(primitives),
            adjustment_zh=summarize_plan(primitives),
            primitives=primitives,
        )
        if self._runner.verbose:
            agent_log.log_info(f"Resolved {action}: {resolved}", scope="Subtask")
            agent_log.log_plan_summary(
                plan.plan_summary,
                plan.primitives,
                scope="Subtask",
            )
        return resolved, plan

    def _resolve_pick_place(self, raw: dict[str, Any]) -> dict[str, Any]:
        for key in ("source_object", "target_container"):
            if key not in raw:
                raise ValueError(f"LLM resolve_and_plan missing {key!r}: {raw}")
        return {
            "source_object": str(raw["source_object"]),
            "target_container": str(raw["target_container"]),
            "target_region": str(raw.get("target_region") or "").strip(),
        }

    def _resolve_set_turn_state(
        self,
        raw: dict[str, Any],
        *,
        subgoal: Subgoal | None,
    ) -> dict[str, Any]:
        hint = subgoal.resolved if subgoal is not None else {}
        target_object = raw.get("target_object") or hint.get("target_object")
        if not target_object:
            raise ValueError(f"LLM resolve_and_plan missing 'target_object': {raw}")
        desired_state = (
            str(raw.get("desired_state") or hint.get("desired_state") or "")
            .strip()
            .lower()
        )
        if desired_state not in {"on", "off"}:
            raise ValueError(
                f"LLM resolve_and_plan desired_state must be 'on' or 'off': {raw}"
            )
        target_link = raw.get("target_link") or hint.get("target_link") or "button"
        return {
            "subtask_action": "set_turn_state",
            "target_object": str(target_object),
            "target_link": str(target_link),
            "desired_state": desired_state,
            "source_object": str(target_object),
            "target_container": str(target_object),
            "target_region": str(target_link),
        }

    def plan_primitives(
        self,
        scene: dict[str, Any],
        subgoal: Subgoal,
    ) -> SubtaskPlan:
        """Build a primitive plan for one supported subgoal."""
        if subgoal.action not in {"pick_place", "set_turn_state"}:
            return SubtaskPlan(
                plan_summary=f"unsupported subtask action: {subgoal.action}",
                adjustment_zh=f"Unsupported subtask action: {subgoal.action}",
                primitives=[],
            )
        if subgoal.primitives is None:
            resolved, plan = self.resolve_and_plan_combined(scene, subgoal=subgoal)
            merged_resolved = dict(subgoal.resolved)
            merged_resolved.update(resolved)
            subgoal.resolved = merged_resolved
            subgoal.primitives = copy.deepcopy(plan.primitives)
            return plan
        primitives = copy.deepcopy(subgoal.primitives)
        return SubtaskPlan(
            plan_summary=summarize_plan(primitives),
            adjustment_zh=summarize_plan(primitives),
            primitives=primitives,
        )

    def select_primitive_to_revise(
        self,
        *,
        scene: dict[str, Any],
        subgoal: Subgoal,
        resolved: dict[str, Any],
        failed_index: int,
        failed_check: dict[str, Any],
        plan_primitives: list[dict[str, Any]],
        primitive_results: list[dict[str, Any]],
        verified_primitives: list[dict[str, Any]],
        history: list[dict[str, Any]],
    ) -> SubtaskPrimitiveRevisionDecision:
        """Select the single root-cause primitive that should be revised."""
        fallback_reason = (
            "Invalid subtask revision output; falling back to revising the failed primitive."
            if self._runner.llm_output_language == "zh"
            else (
                "Subtask revise output was invalid; falling back to revising "
                "the failed primitive."
            )
        )
        fallback = SubtaskPrimitiveRevisionDecision(
            revise_index=failed_index,
            reason=fallback_reason,
            confidence="low",
        )
        try:
            prompt = build_subtask_primitive_revise_prompt(
                scene,
                subgoal=subgoal,
                resolved=resolved,
                failed_index=failed_index,
                failed_check=failed_check,
                plan_primitives=plan_primitives,
                primitive_results=primitive_results,
                verified_primitives=verified_primitives,
                history=history,
            )
            raw = self._runner._llm_json(
                "subtask_primitive_revise",
                prompt.system,
                prompt.user,
            )
            revise_index = int(raw.get("revise_index"))
            if revise_index < 0 or revise_index > failed_index:
                raise ValueError(
                    f"revise_index out of range: {revise_index}, "
                    f"failed_index={failed_index}"
                )
            reason = str(raw.get("reason") or raw.get("reason_zh") or "").strip()
            if not reason:
                reason = (
                    "The subtask layer chose to revise this primitive."
                    if self._runner.llm_output_language == "zh"
                    else "The subtask layer selected this primitive for revision."
                )
            confidence_raw = str(raw.get("confidence") or "").strip().lower()
            confidence = (
                confidence_raw if confidence_raw in {"low", "medium", "high"} else None
            )
            decision = SubtaskPrimitiveRevisionDecision(
                revise_index=revise_index,
                reason=reason,
                confidence=confidence,
            )
        except Exception as exc:
            decision = fallback
            if self._runner.verbose:
                agent_log.log_info(
                    f"Subtask revise selection fallback: {exc}",
                    scope="Subtask",
                )

        if self._runner.verbose:
            agent_log.log_info(
                "Subtask revise selected primitive "
                f"{decision.revise_index + 1}/{failed_index + 1}: "
                f"{decision.reason}",
                scope="Subtask",
            )
        return decision

    def run_pass(
        self,
        env: UnisisBaseEnv,
        *,
        subgoal: Subgoal,
        resolved: dict[str, Any],
        plan_primitives: list[dict[str, Any]],
        enable_agent_revision: bool,
        scene: dict[str, Any] | None,
        subtask_retry: int,
        history: list[dict[str, Any]],
    ) -> SubtaskRunOutcome:
        source_object = str(
            resolved.get("source_object") or resolved.get("target_object") or ""
        )
        target_object = str(
            resolved.get("target_container") or resolved.get("target_object") or ""
        )
        eval_ctx = PrimitiveEvalContext(
            source_object=source_object,
            basket_object=target_object,
            placement_plan_primitives=copy.deepcopy(plan_primitives),
        )
        primitive_results: list[dict[str, Any]] = []
        verified_primitives: list[dict[str, Any]] = []
        primitive_revisions: list[dict[str, Any]] = []
        failed = False
        fail_event: str | None = None
        fail_primitive_index: int | None = None
        fail_primitive_check: dict[str, Any] | None = None

        def _register_primitive_failure(
            primitive_index: int,
            primitive: dict[str, Any],
            primitive_check: dict[str, Any],
            *,
            event: str,
        ) -> None:
            nonlocal failed, fail_event, fail_primitive_index, fail_primitive_check
            if self._runner.verbose:
                params = (
                    primitive.get("params")
                    if isinstance(primitive.get("params"), dict)
                    else {}
                )
                agent_log.log_primitive_failure(
                    event=event,
                    primitive_index=primitive_index,
                    tool=str(primitive.get("tool", "")),
                    primitive_check=primitive_check,
                    primitive_params=params,
                )
            fail_event = event
            fail_primitive_index = primitive_index
            fail_primitive_check = primitive_check
            failed = True
            history.append(
                {
                    "run": subtask_retry,
                    "event": event,
                    "primitive_index": primitive_index,
                    "revise_index": primitive_index,
                    "tool": primitive["tool"],
                    "primitive_check": primitive_check,
                    "verified_count": len(verified_primitives),
                    "primitives": copy.deepcopy(plan_primitives),
                    "primitive_results": primitive_results,
                }
            )

        i = 0
        revised_once = False
        primitive_start_states: dict[int, Any] = {}
        primitive_revision_sessions_by_index: dict[int, Any] = {}
        while i < len(plan_primitives):
            primitive_start_states[i] = snapshot_run_state(env)
            primitive = plan_primitives[i]
            outcome = self._runner.primitive_layer.execute(
                env,
                primitive,
                resolved=resolved,
                eval_ctx=eval_ctx,
                primitive_index=i,
                total_primitives=len(plan_primitives),
                enable_agent_revision=enable_agent_revision,
                scene=scene,
                plan_primitives=plan_primitives,
                locked_primitives=verified_primitives,
                subtask_retry=subtask_retry,
                prior_session=primitive_revision_sessions_by_index.get(i),
            )
            result = outcome.result
            primitive_check = outcome.primitive_check
            primitive_results.append(result)
            primitive = plan_primitives[i]
            if outcome.revision_session is not None:
                primitive_revision_sessions_by_index[i] = outcome.revision_session
                primitive_revisions.append(outcome.revision_session.to_json_safe())

            if outcome.succeeded:
                eval_ctx.checks.append(primitive_check)
            else:
                can_select_root_cause = (
                    enable_agent_revision and scene is not None and not revised_once
                )
                if can_select_root_cause:
                    decision = self.select_primitive_to_revise(
                        scene=scene,
                        subgoal=subgoal,
                        resolved=resolved,
                        failed_index=i,
                        failed_check=primitive_check,
                        plan_primitives=plan_primitives,
                        primitive_results=primitive_results,
                        verified_primitives=verified_primitives,
                        history=history,
                    )
                    revise_state = primitive_start_states.get(decision.revise_index)
                    if revise_state is not None:
                        prior_session = primitive_revision_sessions_by_index.get(
                            decision.revise_index
                        )
                        revision_session = self._runner.primitive_layer.revise_due_to_downstream_failure(
                            env,
                            scene=scene,
                            resolved=resolved,
                            primitive_index=decision.revise_index,
                            downstream_failed_index=i,
                            downstream_check=primitive_check,
                            subtask_reason=decision.reason,
                            locked_primitives=verified_primitives[
                                : decision.revise_index
                            ],
                            plan_primitives=plan_primitives,
                            subtask_retry=subtask_retry,
                            prior_session=prior_session,
                        )
                        primitive_revision_sessions_by_index = {
                            idx: session
                            for idx, session in primitive_revision_sessions_by_index.items()
                            if idx < decision.revise_index
                        }
                        primitive_revision_sessions_by_index[decision.revise_index] = (
                            revision_session
                        )
                        primitive_revisions.append(revision_session.to_json_safe())
                        history.append(
                            {
                                "run": subtask_retry,
                                "event": "subtask_primitive_revise",
                                "failed_index": i,
                                "revise_index": decision.revise_index,
                                "reason": decision.reason,
                                "confidence": decision.confidence,
                                "revised_primitive": copy.deepcopy(
                                    plan_primitives[decision.revise_index]
                                ),
                                "primitive_check": primitive_check,
                                "primitives": copy.deepcopy(plan_primitives),
                                "primitive_results": copy.deepcopy(primitive_results),
                            }
                        )
                        restore_run_local_state(env, revise_state)
                        primitive_results = primitive_results[: decision.revise_index]
                        verified_primitives = verified_primitives[
                            : decision.revise_index
                        ]
                        eval_ctx.checks = eval_ctx.checks[: decision.revise_index]
                        i = decision.revise_index
                        revised_once = True
                        continue

                _register_primitive_failure(
                    i, primitive, primitive_check, event="primitive_fail"
                )
                break

            if i == len(verified_primitives):
                verified_primitives.append(copy.deepcopy(primitive))
            i += 1

        return SubtaskRunOutcome(
            failed=failed,
            primitive_results=primitive_results,
            verified_primitives=verified_primitives,
            fail_event=fail_event,
            fail_primitive_index=fail_primitive_index,
            fail_primitive_check=fail_primitive_check,
            primitive_revisions=primitive_revisions,
        )

    def run_with_retries(
        self,
        env: UnisisBaseEnv,
        *,
        scene: dict[str, Any],
        subgoal: Subgoal,
        resolved: dict[str, Any],
        plan: SubtaskPlan,
        plan_primitives: list[dict[str, Any]],
        run_initial_state: Any,
        history: list[dict[str, Any]],
        learning_successes: list[dict[str, Any]],
    ) -> SubtaskRetryOutcome:
        """Run one subtask with outer retry, primitive execution, and final check."""
        if subgoal.action not in {"pick_place", "set_turn_state"}:
            last_eval = {
                "success": False,
                "reason": "UNSUPPORTED_SUBTASK_ACTION",
                "action": subgoal.action,
                "message": (
                    "Task decomposition recognized this subtask type, but v1 does "
                    "not execute non-pick-place subtasks yet."
                ),
            }
            history.append(
                {
                    "run": 1,
                    "event": "subtask_unsupported",
                    "subgoal_id": subgoal.id,
                    "action": subgoal.action,
                    "instruction": subgoal.instruction,
                    "resolved": copy.deepcopy(resolved),
                    "evaluation": last_eval,
                }
            )
            if self._runner.verbose:
                agent_log.log_evaluation(last_eval)
            return SubtaskRetryOutcome(
                success=False,
                attempts=1,
                verified_primitives=[],
                last_primitive_results=[],
                primitive_revisions=[],
                last_eval=last_eval,
                plan_primitives=plan_primitives,
            )

        verified_primitives: list[dict[str, Any]] = []
        primitive_revisions: list[dict[str, Any]] = []
        last_eval: dict[str, Any] = {}
        last_primitive_results: list[dict[str, Any]] = []
        subtask_retry = 0

        while subtask_retry < self._runner.max_subtask_retries:
            subtask_retry += 1

            if subtask_retry > 1:
                restore_run_local_state(env, run_initial_state)

            if self._runner.verbose:
                learn_n = len(learning_successes)
                agent_log.log_header(
                    f"run {subtask_retry}/{self._runner.max_subtask_retries} "
                    f"(success_records {learn_n}, "
                    f"verified {len(verified_primitives)}/{len(plan_primitives)} "
                    f"primitives)",
                    scope="Subtask",
                )

            outcome = self.run_pass(
                env,
                subgoal=subgoal,
                resolved=resolved,
                plan_primitives=plan_primitives,
                enable_agent_revision=True,
                scene=scene,
                subtask_retry=subtask_retry,
                history=history,
            )
            self._runner._failure_reasons_for_prompt = self.collect_failure_reasons(
                history
            )
            verified_primitives = outcome.verified_primitives
            last_primitive_results = outcome.primitive_results
            primitive_revisions.extend(outcome.primitive_revisions)

            if outcome.failed:
                continue

            last_eval = evaluate_subtask(
                env,
                subgoal=subgoal,
                resolved=resolved,
                plan_primitives=plan_primitives,
                primitive_results=last_primitive_results,
            )
            history.append(
                {
                    "run": subtask_retry,
                    "event": "run_complete",
                    "plan_summary": plan.plan_summary,
                    "primitives": copy.deepcopy(plan_primitives),
                    "verified_count": len(verified_primitives),
                    "primitive_results": last_primitive_results,
                    "evaluation": last_eval,
                }
            )
            if self._runner.verbose:
                agent_log.log_evaluation(last_eval)

            if last_eval.get("success"):
                break

            # TODO: Implement subtask plan-level revision here.
            # If all primitives succeed but the final subtask check fails, record the failure and retry in the outer loop.
            # Allow last_eval to drive primitive insertion, removal, or replacement, or changes to the resolved subtask relation.
            history.append(
                {
                    "run": subtask_retry,
                    "event": "subtask_final_check_failed",
                    "subgoal_id": subgoal.id,
                    "action": subgoal.action,
                    "evaluation": last_eval,
                    "primitives": copy.deepcopy(plan_primitives),
                }
            )

        return SubtaskRetryOutcome(
            success=bool(last_eval.get("success")),
            attempts=subtask_retry,
            verified_primitives=verified_primitives,
            last_primitive_results=last_primitive_results,
            primitive_revisions=primitive_revisions,
            last_eval=last_eval,
            plan_primitives=plan_primitives,
        )

    def run_validation_replays(
        self,
        env: UnisisBaseEnv,
        *,
        subgoal: Subgoal,
        resolved: dict[str, Any],
        plan: SubtaskPlan,
        run_initial_state: Any,
        randomize_target_yaw: bool,
    ) -> list[dict[str, Any]]:
        if self._runner.validation_run_count <= 0:
            return []
        frozen_primitives = copy.deepcopy(plan.primitives)
        runs: list[dict[str, Any]] = []
        for vi in range(1, self._runner.validation_run_count + 1):
            if self._runner.verbose:
                agent_log.log_header(
                    f"validation {vi}/{self._runner.validation_run_count} "
                    "(frozen plan, checks on, no Agent)",
                    scope="Subtask",
                )
            restore_run_local_state(env, run_initial_state)
            if randomize_target_yaw:
                yaw_deg = randomize_object_yaw(env, str(resolved["source_object"]))
                if self._runner.verbose:
                    agent_log.log_info(
                        f"Target {resolved['source_object']} random yaw={yaw_deg:.1f}°",
                        scope="Subtask",
                    )
            outcome = self.run_pass(
                env,
                subgoal=subgoal,
                resolved=resolved,
                plan_primitives=copy.deepcopy(frozen_primitives),
                enable_agent_revision=False,
                scene=None,
                subtask_retry=vi,
                history=[],
            )
            if outcome.failed:
                last_eval = dict(outcome.fail_primitive_check or {})
                last_eval.setdefault("success", False)
                last_eval.setdefault("reason", "PRIMITIVE_FAIL")
            else:
                last_eval = evaluate_subtask(
                    env,
                    subgoal=subgoal,
                    resolved=resolved,
                    plan_primitives=frozen_primitives,
                    primitive_results=outcome.primitive_results,
                )
            run_success = (not outcome.failed) and bool(last_eval.get("success"))
            if self._runner.verbose:
                agent_log.log_evaluation(last_eval)
            runs.append(
                {
                    "run": vi,
                    "event": "validation",
                    "success": run_success,
                    "plan_summary": plan.plan_summary,
                    "primitives": copy.deepcopy(frozen_primitives),
                    "primitive_results": outcome.primitive_results,
                    "evaluation": last_eval,
                    "fail_event": outcome.fail_event,
                    "fail_primitive_index": outcome.fail_primitive_index,
                }
            )
        return runs

    def collect_failure_reasons(self, history: list[dict[str, Any]]) -> list[str]:
        return collect_failure_reasons(history)
