"""Subtask layer: plan primitives per subgoal, run pass, validation replays."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

from unisis.synthesis.agent import agent_log
from unisis.synthesis.agent.primitive_evaluator import PrimitiveEvalContext
from unisis.synthesis.agent.prompts import build_subtask_plan_prompt
from unisis.synthesis.agent.runner_helpers import (
    collect_failure_reasons,
    summarize_plan_zh,
    validate_plan,
)
from unisis.synthesis.agent.runner_types import (
    Subgoal,
    SubtaskPlan,
    SubtaskRetryOutcome,
    SubtaskRunOutcome,
)
from unisis.synthesis.agent.scene_randomize import (
    prepare_stable_run_start,
    randomize_object_yaw,
    restore_run_local_state,
)
from unisis.synthesis.agent.subtask_evaluator import evaluate_subtask
from unisis.synthesis.utils import UnisisBaseEnv

if TYPE_CHECKING:
    from unisis.synthesis.agent.runner import TaskAgentRunner


class SubtaskLayer:
    def __init__(self, runner: TaskAgentRunner) -> None:
        self._runner = runner

    def resolve_and_plan_combined(
        self,
        scene: dict[str, Any],
    ) -> tuple[dict[str, Any], SubtaskPlan]:
        """One LLM call: map task to scene ids and emit the first primitive plan."""
        plan_prompt = build_subtask_plan_prompt(scene)
        raw = self._runner._llm_json(
            "resolve_and_plan",
            plan_prompt.system,
            plan_prompt.user,
        )
        for key in ("source_object", "target_container"):
            if key not in raw:
                raise ValueError(f"LLM resolve_and_plan missing {key!r}: {raw}")
        resolved = {
            "source_object": str(raw["source_object"]),
            "target_container": str(raw["target_container"]),
            "target_region": str(raw.get("target_region") or "contain_region"),
        }
        primitives = validate_plan(raw)
        plan = SubtaskPlan(
            plan_summary=summarize_plan_zh(primitives),
            adjustment_zh=summarize_plan_zh(primitives),
            primitives=primitives,
        )
        if self._runner.verbose:
            agent_log.log_info(
                f"Resolved: source={resolved['source_object']} "
                f"container={resolved['target_container']}"
            )
            agent_log.log_adjustment_zh(plan.adjustment_zh)
            agent_log.log_plan_summary(plan.plan_summary, plan.primitives)
        return resolved, plan

    def plan_primitives(self, subgoal: Subgoal) -> SubtaskPlan:
        """Build a subtask plan from a subgoal (uses pre-filled primitives when present)."""
        if subgoal.primitives is None:
            raise ValueError("Subgoal has no primitives; call decompose() first")
        primitives = copy.deepcopy(subgoal.primitives)
        return SubtaskPlan(
            plan_summary=summarize_plan_zh(primitives),
            adjustment_zh=summarize_plan_zh(primitives),
            primitives=primitives,
        )

    def run_pass(
        self,
        env: UnisisBaseEnv,
        *,
        resolved: dict[str, Any],
        plan_primitives: list[dict[str, Any]],
        enable_agent_revision: bool,
        scene: dict[str, Any] | None,
        subtask_retry: int,
        history: list[dict[str, Any]],
    ) -> SubtaskRunOutcome:
        eval_ctx = PrimitiveEvalContext(
            source_object=str(resolved["source_object"]),
            basket_object=str(resolved["target_container"]),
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

        for i in range(len(plan_primitives)):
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
            )
            result = outcome.result
            primitive_check = outcome.primitive_check
            primitive_results.append(result)
            primitive = plan_primitives[i]
            if outcome.revision_session is not None:
                primitive_revisions.append(outcome.revision_session.to_json_safe())

            if outcome.succeeded:
                eval_ctx.checks.append(primitive_check)
            else:
                _register_primitive_failure(
                    i, primitive, primitive_check, event="primitive_fail"
                )
                break

            if i == len(verified_primitives):
                verified_primitives.append(copy.deepcopy(primitive))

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
                    f"primitives)"
                )

            outcome = self.run_pass(
                env,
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

            plan_primitives = self._runner.task_layer.revise_task(
                scene,
                resolved,
                primitives=plan_primitives,
                verified_primitives=verified_primitives,
                final_check=last_eval,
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
        pre_steps: int,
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
                    "(frozen plan, checks on, no Agent)"
                )
            env.hard_reset_for_run()
            if randomize_target_yaw:
                yaw_deg = randomize_object_yaw(env, str(resolved["source_object"]))
                if self._runner.verbose:
                    agent_log.log_info(
                        f"Target {resolved['source_object']} random yaw={yaw_deg:.1f}°"
                    )
            prepare_stable_run_start(env, pre_steps=pre_steps)
            outcome = self.run_pass(
                env,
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
