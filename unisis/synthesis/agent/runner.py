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
from unisis.synthesis.agent.llm_transcript import (
    LLMTranscriptRecorder,
    default_llm_transcript_dir,
)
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
from unisis.synthesis.agent.serialize import to_json_safe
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
        vision_output_dir: Path | str | None = None,
        enable_vision_capture_on_revise: bool = True,
        enable_visual_guidance_on_revise: bool = False,
        llm_transcript_dir: Path | str | None = None,
        llm_transcript_run_dir: Path | str | None = None,
        enable_llm_transcript: bool = True,
        llm_output_language: str | None = None,
        log_level: str | None = None,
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
        self.log_level = agent_log.normalize_log_level(log_level)
        self.primitive_recheck_delay_s = max(0.0, float(primitive_recheck_delay_s))
        self.primitive_recheck_settle_steps = max(
            0, int(primitive_recheck_settle_steps)
        )
        self.validation_run_count = max(0, int(validation_run_count))
        self.interactive_revision_guidance = bool(interactive_revision_guidance)
        self.vision_output_dir = Path(vision_output_dir or "output/agent_vision")
        self.enable_vision_capture_on_revise = bool(enable_vision_capture_on_revise)
        self.enable_visual_guidance_on_revise = bool(enable_visual_guidance_on_revise)
        self.llm_transcript_dir = Path(
            llm_transcript_dir or default_llm_transcript_dir()
        )
        self.llm_transcript_run_dir = (
            Path(llm_transcript_run_dir) if llm_transcript_run_dir is not None else None
        )
        self.enable_llm_transcript = bool(enable_llm_transcript)
        self.run_id = ""
        self._llm_transcript_recorder: LLMTranscriptRecorder | None = None
        self._pump_env: UnisisBaseEnv | None = None
        self._learning_successes_for_prompt: list[dict[str, Any]] = []
        self._failure_reasons_for_prompt: list[str] = []
        self._revise_events: list[dict[str, Any]] = []
        self._current_subtask_context: dict[str, Any] = {}

        self.task_layer = TaskLayer(self)
        self.subtask_layer = SubtaskLayer(self)
        self.primitive_layer = PrimitiveLayer(self)

    def _record_revise_event(
        self,
        *,
        subtask_retry: int,
        primitive_index: int,
        tool: str,
        attempt: int,
        primitive_check: dict[str, Any],
        revised_primitive: dict[str, Any],
    ) -> None:
        """Record one actual primitive-revise LLM turn for experiment metrics."""
        context = self._current_subtask_context
        self._revise_events.append(
            to_json_safe(
                {
                    "sequence": len(self._revise_events) + 1,
                    "subtask_index": context.get("subtask_index"),
                    "subtask_id": context.get("subtask_id", ""),
                    "subtask_instruction": context.get("subtask_instruction", ""),
                    "subtask_retry": subtask_retry,
                    "primitive_index": primitive_index,
                    "tool": tool,
                    "attempt": attempt,
                    "reason": str(primitive_check.get("reason") or ""),
                    "message": str(primitive_check.get("message") or ""),
                    "revised_primitive": copy.deepcopy(revised_primitive),
                }
            )
        )

    def _log_enabled(self, level: str = "info") -> bool:
        return self.verbose and agent_log.is_level_enabled(self.log_level, level)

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
        log_llm_debug = self._log_enabled("debug")
        if log_llm_debug:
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
        usage: dict[str, Any] = {}
        raw_text = chat_completion_raw(
            config=self.llm_config,
            system=system_with_language,
            user=user,
            history=history,
            temperature=0.2,
            on_token=agent_log.log_llm_stream_token if log_llm_debug else None,
            on_usage=usage.update,
            ui_pump=ui_pump,
        )
        if log_llm_debug:
            agent_log.log_llm_stream_end()
        recorder = self._llm_transcript_recorder
        if recorder is not None:
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": system_with_language},
            ]
            if history:
                messages.extend(copy.deepcopy(history))
            messages.append({"role": "user", "content": user})
            recorder.record_turn(
                phase,
                messages,
                raw_text,
                temperature=0.2,
                usage=usage or None,
            )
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
        run_id: str | None = None,
    ) -> TaskAgentResult:
        self._pump_env = env
        self.run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
        if self.enable_llm_transcript:
            self._llm_transcript_recorder = LLMTranscriptRecorder(
                run_id=self.run_id,
                output_dir=self.llm_transcript_dir,
                model_name=self.llm_config.model,
                run_dir_override=self.llm_transcript_run_dir,
            )
        else:
            self._llm_transcript_recorder = None
        scene = build_scene_context(
            env,
            scene_yaml_path=scene_yaml_path,
            task_text=task_text,
        )
        if self.verbose:
            agent_log.log_header(f"task: {task_text}", scope="Task")
            agent_log.log_scene_context(scene)

        task_plan = self.task_layer.decompose(scene)
        subgoals = task_plan.subgoals
        history: list[dict[str, Any]] = []
        learning_successes: list[dict[str, Any]] = []
        self._learning_successes_for_prompt = learning_successes
        self._failure_reasons_for_prompt = []
        self._revise_events = []
        self._current_subtask_context = {}

        if randomize_target_yaw:
            yaw_object = next(
                (
                    str(subgoal.resolved["source_object"])
                    for subgoal in subgoals
                    if subgoal.action == "pick_place"
                    and subgoal.resolved.get("source_object")
                ),
                "",
            )
            if yaw_object:
                yaw_deg = randomize_object_yaw(env, yaw_object)
                if self.verbose:
                    agent_log.log_info(
                        f"Target {yaw_object} random yaw={yaw_deg:.1f}°",
                        scope="Task",
                    )
        stabilize_before_task_motion(env, pre_steps=pre_steps)

        task_attempts = 0
        verified_primitives: list[dict[str, Any]] = []
        verified_subtasks: list[dict[str, Any]] = []
        all_plan_primitives: list[dict[str, Any]] = []
        last_primitive_results: list[dict[str, Any]] = []
        primitive_revisions: list[dict[str, Any]] = []
        last_eval: dict[str, Any] = {}
        last_resolved: dict[str, Any] = {}
        success = True

        for subtask_index, subgoal in enumerate(subgoals, start=1):
            self._current_subtask_context = {
                "subtask_index": subtask_index,
                "subtask_id": subgoal.id,
                "subtask_instruction": subgoal.instruction,
            }
            if self.verbose:
                agent_log.log_header(
                    f"subtask {subtask_index}/{len(subgoals)}: "
                    f"{subgoal.action} {subgoal.instruction}",
                    scope="Subtask",
                )
            plan = self.subtask_layer.plan_primitives(scene, subgoal)
            resolved = subgoal.resolved
            subtask_initial_state = snapshot_run_state(env)

            subtask_outcome = self.subtask_layer.run_with_retries(
                env,
                scene=scene,
                subgoal=subgoal,
                resolved=resolved,
                plan=plan,
                plan_primitives=copy.deepcopy(plan.primitives),
                run_initial_state=subtask_initial_state,
                history=history,
                learning_successes=learning_successes,
            )
            task_attempts += subtask_outcome.attempts
            plan_primitives = subtask_outcome.plan_primitives
            subgoal.primitives = copy.deepcopy(plan_primitives)
            all_plan_primitives.extend(copy.deepcopy(plan_primitives))
            verified_primitives.extend(
                copy.deepcopy(subtask_outcome.verified_primitives)
            )
            last_primitive_results = subtask_outcome.last_primitive_results
            primitive_revisions.extend(subtask_outcome.primitive_revisions)
            last_eval = subtask_outcome.last_eval
            last_resolved = resolved

            subtask_record = {
                "id": subgoal.id,
                "instruction": subgoal.instruction,
                "action": subgoal.action,
                "resolved": copy.deepcopy(resolved),
                "depends_on": copy.deepcopy(subgoal.depends_on),
                "success": subtask_outcome.success,
                "attempts": subtask_outcome.attempts,
                "plan_summary": plan.plan_summary,
                "adjustment_zh": plan.adjustment_zh,
                "primitives": copy.deepcopy(plan_primitives),
                "evaluation": copy.deepcopy(last_eval),
            }
            history.append(
                {
                    "run": subtask_outcome.attempts,
                    "event": "subtask_complete",
                    **subtask_record,
                }
            )
            if subtask_outcome.success:
                verified_subtasks.append(subtask_record)
                continue

            success = False
            break

        last_plan = {
            "task_summary": task_plan.task_summary,
            "subgoals": [
                {
                    "id": subgoal.id,
                    "instruction": subgoal.instruction,
                    "action": subgoal.action,
                    "resolved": copy.deepcopy(subgoal.resolved),
                    "depends_on": copy.deepcopy(subgoal.depends_on),
                    "primitives": copy.deepcopy(subgoal.primitives or []),
                }
                for subgoal in subgoals
            ],
            "primitives": copy.deepcopy(all_plan_primitives),
        }

        if success and last_eval.get("success"):
            factors_zh = derive_success_factors_zh(
                primitives=all_plan_primitives,
                evaluation=last_eval,
                history=history,
            )
            learning_record = {
                "run": len(learning_successes) + 1,
                "event": "learning_success",
                "task_attempts": task_attempts,
                "task_summary": task_plan.task_summary,
                "success_factors_zh": factors_zh,
                "subgoals": copy.deepcopy(last_plan["subgoals"]),
                "primitives": copy.deepcopy(all_plan_primitives),
                "primitive_results": last_primitive_results,
                "evaluation": last_eval,
                "prior_failure_reasons": (
                    self.subtask_layer.collect_failure_reasons(history)
                ),
            }
            learning_successes.append(learning_record)
            history.append(learning_record)
            if self.verbose:
                agent_log.log_info(
                    f"Learning success recorded: {factors_zh}",
                    scope="Task",
                )
            validation_runs: list[dict[str, Any]] = []
            if len(subgoals) == 1:
                subgoal = subgoals[0]
                validation_plan = SubtaskPlan(
                    plan_summary=task_plan.task_summary,
                    adjustment_zh=task_plan.task_summary,
                    primitives=copy.deepcopy(subgoal.primitives or []),
                )
                validation_runs = self.subtask_layer.run_validation_replays(
                    env,
                    subgoal=subgoal,
                    resolved=subgoal.resolved,
                    plan=validation_plan,
                    run_initial_state=subtask_initial_state,
                    randomize_target_yaw=randomize_target_yaw,
                )
            else:
                history.append(
                    {
                        "event": "validation_skipped",
                        "reason": "FULL_TASK_REPLAY_NOT_IMPLEMENTED",
                    }
                )
            return self._finalize_run_result(
                TaskAgentResult(
                    success=True,
                    attempts=task_attempts,
                    resolved=last_resolved,
                    last_plan=last_plan,
                    last_evaluation=last_eval,
                    history=history,
                    verified_primitives=verified_primitives,
                    verified_subtasks=verified_subtasks,
                    validation_runs=validation_runs,
                    learning_successes=learning_successes,
                    primitive_revisions=primitive_revisions,
                    revise_events=copy.deepcopy(self._revise_events),
                )
            )

        return self._finalize_run_result(
            TaskAgentResult(
                success=False,
                attempts=task_attempts,
                resolved=last_resolved,
                last_plan=last_plan,
                last_evaluation=last_eval,
                history=history,
                verified_primitives=verified_primitives,
                verified_subtasks=verified_subtasks,
                primitive_revisions=primitive_revisions,
                revise_events=copy.deepcopy(self._revise_events),
            )
        )

    def _finalize_run_result(self, result: TaskAgentResult) -> TaskAgentResult:
        recorder = self._llm_transcript_recorder
        if recorder is not None:
            result.llm_transcript_dir = str(recorder.finalize())
        return result
