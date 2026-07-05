"""LLM task agent: three-layer orchestration (task / subtask / primitive)."""

from __future__ import annotations

import copy
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from unisis.synthesis.agent import agent_log
from unisis.synthesis.agent.layers import PrimitiveLayer, SubtaskLayer, TaskLayer
from unisis.synthesis.agent.prompts import (
    DEFAULT_LLM_OUTPUT_LANGUAGE,
    append_llm_output_language,
    normalize_llm_output_language,
)
from unisis.synthesis.agent.runner_helpers import derive_success_factors_zh
from unisis.synthesis.agent.runner_types import SubtaskPlan, TaskAgentResult
from unisis.synthesis.agent.scene_context import build_scene_context
from unisis.synthesis.agent.scene_randomize import (
    randomize_object_yaw,
    snapshot_run_state,
    stabilize_before_task_motion,
)
from unisis.synthesis.utils import UnisisBaseEnv
from unisis.utils.llm_client import chat_completion_raw, parse_json_object
from unisis.utils.llm_config import LLMConfig


class TaskAgentRunner:
    def __init__(
        self,
        *,
        llm_config: LLMConfig,
        max_attempts: int = 3,
        verbose: bool = True,
        primitive_recheck_delay_s: float = 2.0,
        primitive_recheck_settle_steps: int = 40,
        max_primitive_retries: int = 5,
        validation_run_count: int = 1,
        min_agent_successes: int = 3,
        interactive_revision_guidance: bool = False,
        llm_output_language: str | None = None,
        # Legacy alias for max_subtask_retries.
        max_subtask_retries: int | None = None,
    ):
        self.llm_config = llm_config
        if llm_output_language is None:
            llm_output_language = os.environ.get(
                "UNISIS_LLM_OUTPUT_LANGUAGE",
                DEFAULT_LLM_OUTPUT_LANGUAGE,
            )
        self.llm_output_language = normalize_llm_output_language(llm_output_language)
        self.min_agent_successes = max(1, int(min_agent_successes))
        if max_subtask_retries is not None:
            self.max_subtask_retries = max(1, int(max_subtask_retries))
        else:
            self.max_subtask_retries = max(1, int(max_attempts))
        self.max_primitive_retries = max(1, int(max_primitive_retries))
        self.verbose = verbose
        self.primitive_recheck_delay_s = max(0.0, float(primitive_recheck_delay_s))
        self.primitive_recheck_settle_steps = max(
            0, int(primitive_recheck_settle_steps)
        )
        self.validation_run_count = max(0, int(validation_run_count))
        self.interactive_revision_guidance = bool(interactive_revision_guidance)
        self._pump_env: UnisisBaseEnv | None = None
        self._learning_successes_for_prompt: list[dict[str, Any]] = []
        self._failure_reasons_for_prompt: list[str] = []

        self.task_layer = TaskLayer(self)
        self.subtask_layer = SubtaskLayer(self)
        self.primitive_layer = PrimitiveLayer(self)

    def _call_llm(
        self,
        phase: str,
        system: str,
        user: str,
        *,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        system_with_language = append_llm_output_language(
            system,
            self.llm_output_language,
            phase=phase,
        )
        if self.verbose:
            agent_log.log_llm_request(
                phase,
                system=system_with_language,
                user=user,
                history=history,
            )
            agent_log.log_llm_stream_start(phase)
        ui_pump = None
        if self._pump_env is not None:
            ui_pump = self._pump_env.pump_interactive_ui
        raw_text = chat_completion_raw(
            config=self.llm_config,
            system=system_with_language,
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

    def _read_line(self, prompt: str) -> str | None:
        """Read one stdin line; pump the viewer on the main thread while waiting."""
        print(prompt, end="", flush=True)
        ui_pump = None
        if self._pump_env is not None:
            ui_pump = self._pump_env.pump_interactive_ui
        if ui_pump is None:
            try:
                line = sys.stdin.readline()
            except EOFError:
                return None
            if not line:
                return None
            return line.rstrip("\n")

        result: list[str | None] = []
        error: list[BaseException] = []
        done = threading.Event()

        def _worker() -> None:
            try:
                line = sys.stdin.readline()
                result.append(None if line == "" else line.rstrip("\n"))
            except EOFError:
                result.append(None)
            except BaseException as exc:
                error.append(exc)
            finally:
                done.set()

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        interval = 0.016
        while not done.is_set():
            try:
                ui_pump()
            except Exception:
                pass
            time.sleep(interval)
        worker.join()
        if error:
            raise error[0]
        return result[0] if result else None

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

        subgoals, initial_plan = self.task_layer.decompose(scene)
        subgoal = subgoals[0]
        resolved = subgoal.resolved
        plan = SubtaskPlan(
            plan_summary=initial_plan.plan_summary,
            adjustment_zh=initial_plan.adjustment_zh,
            primitives=copy.deepcopy(initial_plan.primitives),
        )
        history: list[dict[str, Any]] = []
        learning_successes: list[dict[str, Any]] = []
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

        subtask_outcome = self.subtask_layer.run_with_retries(
            env,
            scene=scene,
            subgoal=subgoal,
            resolved=resolved,
            plan=plan,
            plan_primitives=copy.deepcopy(plan.primitives),
            run_initial_state=run_initial_state,
            history=history,
            learning_successes=learning_successes,
        )
        plan_primitives = subtask_outcome.plan_primitives
        verified_primitives = subtask_outcome.verified_primitives
        last_primitive_results = subtask_outcome.last_primitive_results
        primitive_revisions = subtask_outcome.primitive_revisions
        last_eval = subtask_outcome.last_eval
        subtask_retry = subtask_outcome.attempts

        last_plan = {
            "plan_summary": plan.plan_summary,
            "adjustment_zh": plan.adjustment_zh,
            "primitives": copy.deepcopy(plan_primitives),
        }

        if last_eval.get("success"):
            factors_zh = derive_success_factors_zh(
                primitives=plan_primitives,
                evaluation=last_eval,
                history=history,
            )
            learning_record = {
                "run": len(learning_successes) + 1,
                "event": "learning_success",
                "subtask_retry": subtask_retry,
                "plan_summary": plan.plan_summary,
                "adjustment_zh": plan.adjustment_zh,
                "success_factors_zh": factors_zh,
                "primitives": copy.deepcopy(plan_primitives),
                "primitive_results": last_primitive_results,
                "evaluation": last_eval,
                "prior_failure_reasons": (
                    self.subtask_layer.collect_failure_reasons(history)
                ),
            }
            learning_successes.append(learning_record)
            history.append(learning_record)
            if self.verbose:
                agent_log.log_info(f"Learning success recorded: {factors_zh}")
            validation_plan = SubtaskPlan(
                plan_summary=plan.plan_summary,
                adjustment_zh=plan.adjustment_zh,
                primitives=copy.deepcopy(plan_primitives),
            )
            validation_runs = self.subtask_layer.run_validation_replays(
                env,
                subgoal=subgoal,
                resolved=resolved,
                plan=validation_plan,
                pre_steps=pre_steps,
                randomize_target_yaw=randomize_target_yaw,
            )
            return TaskAgentResult(
                success=True,
                attempts=subtask_retry,
                resolved=resolved,
                last_plan=last_plan,
                last_evaluation=last_eval,
                history=history,
                verified_primitives=verified_primitives,
                validation_runs=validation_runs,
                learning_successes=learning_successes,
                primitive_revisions=primitive_revisions,
            )

        return TaskAgentResult(
            success=False,
            attempts=subtask_retry,
            resolved=resolved,
            last_plan=last_plan,
            last_evaluation=last_eval,
            history=history,
            verified_primitives=verified_primitives,
            primitive_revisions=primitive_revisions,
        )
