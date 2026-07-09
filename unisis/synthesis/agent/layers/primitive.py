"""Primitive layer: execute, check, and revise one atomic tool call."""

from __future__ import annotations

import copy
import json
import time
import traceback
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from unisis.synthesis.agent import agent_log
from unisis.synthesis.agent.primitive_evaluator import (
    PrimitiveEvalContext,
    evaluate_primitive,
)
from unisis.synthesis.agent.primitive_evaluator.placement_preflight import (
    evaluate_placement_preflight,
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
from unisis.synthesis.agent.tools import (
    execute_primitive,
    grasp_kwargs_from_params,
    placement_kwargs_from_params,
)
from unisis.synthesis.agent.vision import (
    VisionCaptureRequest,
    build_hybrid_view_specs,
    capture_views,
    observe_revise_vision,
    write_manifest_json,
)
from unisis.synthesis.utils import UnisisBaseEnv
from unisis.synthesis.utils.debug import (
    preview_grasp_object_pose_sequence,
    preview_placement_pose_sequence,
)

if TYPE_CHECKING:
    from unisis.synthesis.agent.runner import TaskAgentRunner


_SUBTASK_ROOT_CAUSE_REASONS_BY_TOOL = {
    "close_gripper": frozenset(
        {
            "NOT_GRASPED",
        }
    ),
    "move_relative_pose": frozenset(
        {
            "NOT_LIFTED",
        }
    ),
}


def _should_defer_failure_to_subtask(
    primitive: dict[str, Any],
    primitive_check: dict[str, Any],
) -> bool:
    tool = str(primitive.get("tool", "") or "")
    reason = str(primitive_check.get("reason", "") or "")
    return reason in _SUBTASK_ROOT_CAUSE_REASONS_BY_TOOL.get(tool, frozenset())


class PrimitiveLayer:
    def __init__(self, runner: TaskAgentRunner) -> None:
        self._runner = runner

    def _capture_revise_vision(
        self,
        env: UnisisBaseEnv,
        *,
        scene: dict[str, Any],
        resolved: dict[str, Any],
        primitive_index: int,
        tool: str,
        subtask_retry: int,
        attempt: int,
        primitive_check: dict[str, Any],
        log_scope: str,
        fail_index: int | None = None,
        fail_tool: str = "",
    ) -> dict[str, Any] | None:
        if not self._runner.enable_vision_capture_on_revise:
            return None
        try:
            source_object = str(
                resolved.get("source_object") or resolved.get("target_object") or ""
            )
            target_object = str(
                resolved.get("target_container") or resolved.get("target_object") or ""
            )
            target_region = str(resolved.get("target_region") or "").strip()
            include_relative = bool(source_object or target_object)
            views = build_hybrid_view_specs(
                env,
                fixed_view_ids=["front", "top", "left", "right"],
                include_relative=include_relative,
                source_object=source_object,
                target_object=target_object,
                res=(640, 480),
            )
            run_id = self._runner.run_id or "agent_run"
            output_dir = (
                self._runner.vision_output_dir
                / run_id
                / "vision"
                / (
                    f"subtask_{subtask_retry:02d}_"
                    f"primitive_{primitive_index + 1:02d}_"
                    f"attempt_{attempt:02d}"
                )
            )
            req = VisionCaptureRequest(
                run_id=run_id,
                phase="primitive_revise",
                output_dir=output_dir,
                task_text=str(scene.get("task_text") or ""),
                scene_yaml=str(scene.get("scene_yaml") or ""),
                primitive_index=primitive_index,
                tool=tool,
                source_object=source_object,
                target_object=target_object,
                target_region=target_region,
                views=views,
                metadata={
                    "subtask_retry": subtask_retry,
                    "attempt": attempt,
                    "primitive_index": primitive_index,
                    "tool": tool,
                    "failure_reason": str(primitive_check.get("reason") or ""),
                    "fail_index": fail_index,
                    "fail_tool": fail_tool,
                },
            )
            manifest = capture_views(env, req)
            manifest_path = write_manifest_json(manifest, output_dir / "manifest.json")
            if self._runner.verbose:
                ok_count = sum(1 for item in manifest.captures if item.ok)
                agent_log.log_info(
                    "Revise vision captured: "
                    f"{ok_count}/{len(manifest.captures)} ok, "
                    f"manifest={manifest_path}",
                    scope=log_scope,
                )
            if (
                self._runner.enable_visual_guidance_on_revise
                and str(primitive_check.get("reason") or "") != "EXEC_ERROR"
            ):
                try:
                    if self._runner._log_enabled("debug"):
                        ok_count = sum(1 for item in manifest.captures if item.ok)
                        agent_log.log_debug(
                            "Revise visual guidance request: "
                            f"captures={ok_count}/{len(manifest.captures)} ok, "
                            f"manifest={manifest_path}",
                            scope=log_scope,
                        )
                    guidance = observe_revise_vision(
                        manifest,
                        output_language=self._runner.llm_output_language,
                        ui_pump=(
                            self._runner._pump_env.pump_interactive_ui
                            if self._runner._pump_env is not None
                            else None
                        ),
                        transcript_recorder=self._runner._llm_transcript_recorder,
                    )
                except Exception as exc:
                    if self._runner.verbose:
                        agent_log.log_info(
                            f"Revise visual guidance skipped: {exc}",
                            scope=log_scope,
                        )
                    return None
                if guidance and self._runner.verbose:
                    agent_log.log_info(
                        "Revise visual guidance generated.",
                        scope=log_scope,
                    )
                return guidance
            return None
        except Exception as exc:
            if self._runner.verbose:
                agent_log.log_info(
                    f"Revise vision capture skipped: {exc}",
                    scope=log_scope,
                )
        return None

    def _continue_revision_session(
        self,
        *,
        primitive_index: int,
        tool: str,
        run: int,
        prior_session: PrimitiveReviseSession | None,
    ) -> PrimitiveReviseSession:
        system = system_revise_primitive(tool)
        if prior_session is not None and prior_session.tool == tool:
            session = copy.deepcopy(prior_session)
            session.primitive_index = primitive_index
            session.tool = tool
            session.run = run
            session.system = system
            return session
        return PrimitiveReviseSession(
            primitive_index=primitive_index,
            tool=tool,
            run=run,
            system=system,
        )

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
        visual_guidance: dict[str, Any] | None = None,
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
            visual_guidance=visual_guidance,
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
            from unisis.synthesis.agent.runner_helpers import params_revision_zh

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
            adjustment_zh = params_revision_zh(
                failed_primitive,
                revised,
                reason=str(primitive_check.get("reason", "")),
            )
            agent_log.log_adjustment_zh(adjustment_zh, scope=log_scope)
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
        prior_session: PrimitiveReviseSession | None = None,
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

        session = self._continue_revision_session(
            primitive_index=primitive_index,
            tool=original_tool,
            run=subtask_retry,
            prior_session=prior_session,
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
        attempt = len(session.simulation_attempts) + 1
        session.record_simulation(
            attempt=attempt,
            primitive=failed_primitive,
            result=result,
            primitive_check=primitive_check,
        )
        visual_guidance = self._capture_revise_vision(
            env,
            scene=scene,
            resolved=resolved,
            primitive_index=primitive_index,
            tool=original_tool,
            subtask_retry=subtask_retry,
            attempt=attempt,
            primitive_check=primitive_check,
            log_scope=log_scope,
            fail_index=downstream_failed_index,
            fail_tool=downstream_tool,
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
            attempt=attempt,
            result=result,
            fail_index=downstream_failed_index,
            fail_tool=downstream_tool,
            log_scope=log_scope,
            llm_phase="primitive_revise",
            scene_after=scene_after,
            visual_guidance=visual_guidance,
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
        prior_session: PrimitiveReviseSession | None = None,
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
            session = self._continue_revision_session(
                primitive_index=primitive_index,
                tool=original_tool,
                run=subtask_retry,
                prior_session=prior_session,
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
            revise_vision_captured = False
            visual_guidance: dict[str, Any] | None = None

            def _capture_preview_failure_vision(
                _result: dict[str, Any],
                check: dict[str, Any],
            ) -> None:
                nonlocal revise_vision_captured, visual_guidance
                if scene is None:
                    return
                session_attempt_for_capture = (
                    len(session.simulation_attempts) + 1
                    if session is not None
                    else attempt
                )
                visual_guidance = self._capture_revise_vision(
                    env,
                    scene=scene,
                    resolved=resolved,
                    primitive_index=primitive_index,
                    tool=original_tool,
                    subtask_retry=subtask_retry,
                    attempt=session_attempt_for_capture,
                    primitive_check=check,
                    log_scope=log_scope,
                    fail_index=primitive_index,
                    fail_tool=original_tool,
                )
                revise_vision_captured = True

            try:
                preview_result: dict[str, Any] | None = None
                preview_check: dict[str, Any] | None = None
                if self._should_preview(
                    current_primitive,
                    enable_agent_revision=enable_agent_revision,
                    scene=scene,
                ):
                    preview_result, preview_check = self._preview_one(
                        env,
                        current_primitive,
                        resolved=resolved,
                        eval_ctx=eval_ctx,
                        primitive_index=primitive_index,
                        on_preview_failure=_capture_preview_failure_vision,
                    )
                    if self._runner.verbose:
                        agent_log.log_primitive_check(
                            primitive_index,
                            str(current_primitive["tool"]) + " preview",
                            preview_check,
                            scope=log_scope,
                        )

                if preview_check is not None and not preview_check.get("success"):
                    result = preview_result or {}
                    primitive_check = preview_check
                else:
                    result = self._execute_one(
                        env,
                        current_primitive,
                        primitive_index=primitive_index,
                        total_primitives=total_primitives,
                    )
                    result["ok"] = True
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

            result["primitive_check"] = primitive_check
            if session is not None:
                session_attempt = len(session.simulation_attempts) + 1
                session.record_simulation(
                    attempt=session_attempt,
                    primitive=current_primitive,
                    result=result,
                    primitive_check=primitive_check,
                )
            else:
                session_attempt = attempt

            if result.get("ok") and primitive_check.get("success"):
                succeeded = True
                break

            if _should_defer_failure_to_subtask(current_primitive, primitive_check):
                primitive_check["defer_to_subtask"] = True
                if self._runner.verbose:
                    agent_log.log_info(
                        "Primitive failure appears to be caused by earlier state; "
                        "returning to Subtask layer for root-cause revision",
                        scope=log_scope,
                    )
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
            if not revise_vision_captured:
                visual_guidance = self._capture_revise_vision(
                    env,
                    scene=scene,
                    resolved=resolved,
                    primitive_index=primitive_index,
                    tool=original_tool,
                    subtask_retry=subtask_retry,
                    attempt=session_attempt,
                    primitive_check=primitive_check,
                    log_scope=log_scope,
                    fail_index=primitive_index,
                    fail_tool=original_tool,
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
                attempt=session_attempt,
                result=result,
                fail_index=primitive_index,
                fail_tool=original_tool,
                log_scope=log_scope,
                llm_phase="primitive_revise",
                scene_before=scene_before,
                scene_after=scene_after,
                visual_guidance=visual_guidance,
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

    def _should_preview(
        self,
        primitive: dict[str, Any],
        *,
        enable_agent_revision: bool,
        scene: dict[str, Any] | None,
    ) -> bool:
        tool = str(primitive.get("tool", "") or "")
        return (
            enable_agent_revision
            and scene is not None
            and tool in {"grasp_object", "put_into_region", "put_on_region"}
        )

    def _preview_one(
        self,
        env: UnisisBaseEnv,
        primitive: dict[str, Any],
        *,
        resolved: dict[str, Any],
        eval_ctx: PrimitiveEvalContext,
        primitive_index: int,
        on_preview_failure: Callable[[dict[str, Any], dict[str, Any]], None]
        | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        tool = str(primitive.get("tool", "") or "")
        if tool == "grasp_object":
            return self._preview_grasp(
                env,
                primitive,
                resolved=resolved,
                eval_ctx=eval_ctx,
                primitive_index=primitive_index,
                on_preview_failure=on_preview_failure,
            )
        if tool in {"put_into_region", "put_on_region"}:
            return self._preview_placement(
                env,
                primitive,
                resolved=resolved,
                primitive_index=primitive_index,
                relation="on" if tool == "put_on_region" else "in",
                on_preview_failure=on_preview_failure,
            )
        raise ValueError(f"preview is not supported for tool {tool!r}")

    def _preview_grasp(
        self,
        env: UnisisBaseEnv,
        primitive: dict[str, Any],
        *,
        resolved: dict[str, Any],
        eval_ctx: PrimitiveEvalContext,
        primitive_index: int,
        on_preview_failure: Callable[[dict[str, Any], dict[str, Any]], None]
        | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        params = (
            primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
        )
        object_name = params.get("object_name")
        if not object_name:
            raise ValueError("grasp_object preview requires params.object_name")

        preview_state = snapshot_run_state(env)
        t0 = time.monotonic()
        try:
            preview = preview_grasp_object_pose_sequence(
                env,
                str(object_name),
                grasp_kwargs=grasp_kwargs_from_params(params),
                hold_steps=1,
                restore=False,
            )
            result = {
                "tool": primitive.get("tool"),
                "ok": False,
                "preview": True,
                "preflight": True,
                "primitive_index": primitive_index,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "params": params,
                "detail": {
                    "object_name": object_name,
                    "grasp_engine": preview.get("grasp_engine"),
                    "pregrasp_pos": preview.get("pregrasp_pos"),
                    "grasp_pos": preview.get("grasp_pos"),
                    "gripper_state": preview.get("gripper_state"),
                },
                "candidate_points": self._candidate_points(preview),
                "pose_sequence_debug": preview.get("pose_sequence_debug"),
                "preview_pose_sequence": preview.get("preview_pose_sequence"),
                "pregrasp_pos": preview.get("pregrasp_pos"),
                "pregrasp_quat": preview.get("pregrasp_quat"),
                "grasp_pos": preview.get("grasp_pos"),
                "grasp_quat": preview.get("grasp_quat"),
                "pregrasp_qpos": preview.get("pregrasp_qpos"),
                "grasp_qpos": preview.get("grasp_qpos"),
            }
            check = evaluate_primitive(
                env,
                primitive=primitive,
                resolved=resolved,
                ctx=eval_ctx,
                result=result,
            )
            if not check.get("success"):
                original_reason = str(check.get("reason", "") or "")
                original_message = str(check.get("message", "") or "")
                check = {
                    **check,
                    "success": False,
                    "reason": "GRASP_PREFLIGHT_FAILED",
                    "preview_reason": original_reason,
                    "message": (
                        "grasp_object preview pose failed before executing the "
                        f"full primitive. {original_message}"
                    ).strip(),
                    "candidate_points": self._candidate_points(preview),
                    "pose_sequence_debug": preview.get("pose_sequence_debug"),
                }
                if on_preview_failure is not None:
                    on_preview_failure(result, check)
            return result, check
        finally:
            restore_run_local_state(env, preview_state)

    def _preview_placement(
        self,
        env: UnisisBaseEnv,
        primitive: dict[str, Any],
        *,
        resolved: dict[str, Any],
        primitive_index: int,
        relation: str,
        on_preview_failure: Callable[[dict[str, Any], dict[str, Any]], None]
        | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del resolved
        params = (
            primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
        )
        grasped = params.get("grasped_object_name")
        target = params.get("target_object_name")
        if not grasped or not target:
            raise ValueError(
                "placement preview requires grasped_object_name and target_object_name"
            )
        raw_region = params.get("region")
        region = (
            str(raw_region).strip()
            if raw_region is not None and str(raw_region).strip()
            else None
        )

        preview_state = snapshot_run_state(env)
        t0 = time.monotonic()
        try:
            preview = preview_placement_pose_sequence(
                env,
                str(grasped),
                str(target),
                relation=relation,
                region=region,
                placement_kwargs=placement_kwargs_from_params(params),
                hold_steps=1,
                restore=False,
            )
            result = {
                "tool": primitive.get("tool"),
                "ok": False,
                "preview": True,
                "preflight": True,
                "primitive_index": primitive_index,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "params": params,
                "detail": {
                    "grasped_object_name": grasped,
                    "target_object_name": target,
                    "relation": relation,
                    "region": region,
                    "placement_point": preview.get("placement_point"),
                    "preplace_hand_pos": preview.get("preplace_hand_pos"),
                    "goal_hand_pos": preview.get("goal_hand_pos"),
                },
                "candidate_points": self._placement_candidate_points(preview),
                "pose_sequence_debug": preview.get("pose_sequence_debug"),
                "preview_pose_sequence": preview.get("preview_pose_sequence"),
                "preplace_hand_pos": preview.get("preplace_hand_pos"),
                "preplace_hand_quat": preview.get("preplace_hand_quat"),
                "goal_hand_pos": preview.get("goal_hand_pos"),
                "goal_hand_quat": preview.get("goal_hand_quat"),
                "preplace_qpos": preview.get("preplace_qpos"),
                "goal_qpos": preview.get("goal_qpos"),
                "placement_point": preview.get("placement_point"),
                "candidate": preview.get("candidate"),
            }
            check = evaluate_placement_preflight(
                env,
                result=result,
                relation=relation,
            )
            if not check.get("success"):
                original_reason = str(check.get("reason", "") or "")
                original_message = str(check.get("message", "") or "")
                check = {
                    **check,
                    "success": False,
                    "reason": "PLACEMENT_PREFLIGHT_FAILED",
                    "preview_reason": original_reason,
                    "message": (
                        f"{primitive.get('tool')} preview pose failed before executing "
                        f"the full primitive. {original_message}"
                    ).strip(),
                    "candidate_points": self._placement_candidate_points(preview),
                    "pose_sequence_debug": preview.get("pose_sequence_debug"),
                }
                if on_preview_failure is not None:
                    on_preview_failure(result, check)
            return result, check
        finally:
            restore_run_local_state(env, preview_state)

    def _candidate_points(self, preview: dict[str, Any]) -> dict[str, Any] | None:
        candidate_debug = preview.get("candidate_debug")
        if not isinstance(candidate_debug, dict):
            return None
        return {
            "grasp_center_pos": candidate_debug.get("pos"),
            "pregrasp_center_pos": candidate_debug.get("pregrasp_pos"),
        }

    def _placement_candidate_points(
        self, preview: dict[str, Any]
    ) -> dict[str, Any] | None:
        placement_point = preview.get("placement_point")
        goal_pos = preview.get("object_goal_pos")
        if placement_point is None and goal_pos is None:
            return None
        out: dict[str, Any] = {}
        if placement_point is not None:
            out["placement_anchor_pos"] = placement_point
        if goal_pos is not None:
            out["object_goal_pos"] = goal_pos
        preplace_pos = preview.get("object_preplace_pos")
        if preplace_pos is not None:
            out["object_preplace_pos"] = preplace_pos
        return out or None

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
        del primitive_check
        revised_params = (
            revised.get("params") if isinstance(revised.get("params"), dict) else {}
        )
        tool = str(failed_primitive.get("tool") or revised.get("tool") or "")
        cleaned_params = {
            key: value
            for key, value in revised_params.items()
            if not (isinstance(value, str) and not value.strip())
        }
        return {
            "tool": tool,
            "params": cleaned_params,
        }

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
            agent_log.log_info(
                "未收到人工引导输入，继续使用 Agent 自动修订。",
                scope="Primitive",
            )
            return None
        line = line.strip()
        if not line:
            agent_log.log_info(
                "人工引导已跳过，继续使用 Agent 自动修订。",
                scope="Primitive",
            )
            return None
        agent_log.log_info(
            f"已收到人工引导：{line}",
            scope="Primitive",
        )
        return line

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
                scope="Primitive",
            )
        return check
