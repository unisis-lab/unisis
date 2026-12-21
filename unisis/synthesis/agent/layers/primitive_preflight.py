"""Vision capture and pose preflight helpers for PrimitiveLayer."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

from unisis.synthesis import UnisisBaseEnv
from unisis.synthesis.agent import agent_log
from unisis.synthesis.agent.primitive_evaluator import (
    PrimitiveEvalContext,
    evaluate_primitive,
)
from unisis.synthesis.agent.primitive_evaluator.placement_preflight import (
    evaluate_placement_preflight,
)
from unisis.synthesis.agent.scene_randomize import (
    restore_run_local_state,
    snapshot_run_state,
)
from unisis.synthesis.agent.tools import (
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
from unisis.synthesis.debug import (
    preview_grasp_object_pose_sequence,
    preview_placement_pose_sequence,
)

if TYPE_CHECKING:
    from unisis.synthesis.agent.runner import TaskAgentRunner

_PREVIEWABLE_TOOLS = frozenset({"grasp_object", "put_into_region", "put_on_region"})


def capture_revise_vision(
    runner: TaskAgentRunner,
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
    """Capture multi-view images on failure and optionally request VLM guidance."""
    if not runner.enable_vision_capture_on_revise:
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
        cam_res = (640, 480)
        cam_fov = 60.0
        cam_gui = False
        cam_handle = getattr(env, "_recording_camera_handle", None)
        if isinstance(cam_handle, str) and cam_handle and hasattr(env, "sim"):
            try:
                sensor = env.sim.get_sensor(cam_handle)
                cam_cfg = getattr(sensor, "config", None) or {}
                raw_res = cam_cfg.get("res")
                if raw_res is not None and len(raw_res) == 2:
                    cam_res = (int(raw_res[0]), int(raw_res[1]))
                if cam_cfg.get("fov") is not None:
                    cam_fov = float(cam_cfg["fov"])
                cam_gui = bool(cam_cfg.get("GUI", False))
            except Exception as cam_exc:
                logger.debug("Recording camera config lookup fallback: %s", cam_exc)
        views = build_hybrid_view_specs(
            env,
            fixed_view_ids=["front", "top", "left", "right"],
            include_relative=include_relative,
            source_object=source_object,
            target_object=target_object,
            res=cam_res,
            fixed_fov=cam_fov,
            relative_fov=cam_fov,
            gui=cam_gui,
        )
        run_id = runner.run_id or "agent_run"
        output_dir = (
            runner.vision_output_dir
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
        if runner.verbose:
            ok_count = sum(1 for item in manifest.captures if item.ok)
            agent_log.log_info(
                "Revise vision captured: "
                f"{ok_count}/{len(manifest.captures)} ok, "
                f"manifest={manifest_path}",
                scope=log_scope,
            )
        if (
            runner.enable_visual_guidance_on_revise
            and str(primitive_check.get("reason") or "") != "EXEC_ERROR"
        ):
            try:
                if runner._log_enabled("debug"):
                    ok_count = sum(1 for item in manifest.captures if item.ok)
                    agent_log.log_debug(
                        "Revise visual guidance request: "
                        f"captures={ok_count}/{len(manifest.captures)} ok, "
                        f"manifest={manifest_path}",
                        scope=log_scope,
                    )
                guidance = observe_revise_vision(
                    manifest,
                    output_language=runner.llm_output_language,
                    ui_pump=(
                        runner._pump_env.pump_interactive_ui
                        if runner._pump_env is not None
                        else None
                    ),
                    transcript_recorder=runner._llm_transcript_recorder,
                )
            except Exception as exc:
                logger.warning("Revise visual guidance failed: %s", exc)
                raise
            if guidance and runner.verbose:
                agent_log.log_info(
                    "Revise visual guidance generated.",
                    scope=log_scope,
                )
            return guidance
        return None
    except Exception as exc:
        if runner.verbose:
            agent_log.log_info(
                f"Revise vision capture skipped: {exc}",
                scope=log_scope,
            )
    return None


def should_preview(
    primitive: dict[str, Any],
    *,
    enable_agent_revision: bool,
    scene: dict[str, Any] | None,
) -> bool:
    """Return True when pose preflight preview is supported and enabled."""
    tool = str(primitive.get("tool", "") or "")
    return enable_agent_revision and scene is not None and tool in _PREVIEWABLE_TOOLS


def candidate_points(preview: dict[str, Any]) -> dict[str, Any] | None:
    """Extract grasp center and pregrasp center coordinates from a preview result."""
    candidate_debug = preview.get("candidate_debug")
    if not isinstance(candidate_debug, dict):
        return None
    return {
        "grasp_center_pos": candidate_debug.get("pos"),
        "pregrasp_center_pos": candidate_debug.get("pregrasp_pos"),
    }


def placement_candidate_points(preview: dict[str, Any]) -> dict[str, Any] | None:
    """Extract placement anchor, object goal, and preplace coordinates from a preview."""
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


def preview_grasp(
    env: UnisisBaseEnv,
    primitive: dict[str, Any],
    *,
    resolved: dict[str, Any],
    eval_ctx: PrimitiveEvalContext,
    primitive_index: int,
    on_preview_failure: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run grasp pose sequence preview and evaluate reachability/collision preflight."""
    params = primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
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
        points = candidate_points(preview)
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
            "candidate_points": points,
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
                "candidate_points": points,
                "pose_sequence_debug": preview.get("pose_sequence_debug"),
            }
            if on_preview_failure is not None:
                on_preview_failure(result, check)
        return result, check
    finally:
        restore_run_local_state(env, preview_state)


def preview_placement(
    env: UnisisBaseEnv,
    primitive: dict[str, Any],
    *,
    resolved: dict[str, Any],
    primitive_index: int,
    relation: str,
    on_preview_failure: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run placement pose sequence preview and evaluate placement preflight."""
    del resolved
    params = primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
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
        points = placement_candidate_points(preview)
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
            "candidate_points": points,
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
                "candidate_points": points,
                "pose_sequence_debug": preview.get("pose_sequence_debug"),
            }
            if on_preview_failure is not None:
                on_preview_failure(result, check)
        return result, check
    finally:
        restore_run_local_state(env, preview_state)


def preview_one(
    env: UnisisBaseEnv,
    primitive: dict[str, Any],
    *,
    resolved: dict[str, Any],
    eval_ctx: PrimitiveEvalContext,
    primitive_index: int,
    on_preview_failure: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Dispatch pose preflight preview for a supported manipulation primitive."""
    tool = str(primitive.get("tool", "") or "")
    if tool == "grasp_object":
        return preview_grasp(
            env,
            primitive,
            resolved=resolved,
            eval_ctx=eval_ctx,
            primitive_index=primitive_index,
            on_preview_failure=on_preview_failure,
        )
    if tool in {"put_into_region", "put_on_region"}:
        return preview_placement(
            env,
            primitive,
            resolved=resolved,
            primitive_index=primitive_index,
            relation="on" if tool == "put_on_region" else "in",
            on_preview_failure=on_preview_failure,
        )
    raise ValueError(f"preview is not supported for tool {tool!r}")
