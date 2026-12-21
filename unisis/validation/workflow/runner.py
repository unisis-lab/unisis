"""Staged build-check-repair-finalize state machine supporting api and agent backends."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from unisis.utils.llm_config import LLMConfig, LLMConfigError
from unisis.utils.paths import resolve_project_root
from unisis.validation.scene_catalog import build_scene_catalog
from unisis.validation.scene_check import check_scene, write_json_atomic
from unisis.validation.scene_check_static import sha256_file
from unisis.validation.scene_contract_general import validate_general_scene
from unisis.validation.spec import load_bundle
from unisis.validation.workflow.contracts import (
    REQUEST_SCHEMA,
    RESPONSE_JSON_SCHEMA,
    SYSTEM_PROMPT_GENERATE,
    SYSTEM_PROMPT_REPAIR,
    AgentResponsePayload,
    SceneWorkflowError,
    TaskInputSpec,
    validate_repair_invariants,
    validate_required_entities,
    validate_scene_paths_safe,
)
from unisis.validation.workflow.state import (
    check_dir,
    final_dir,
    freeze_or_verify_task_input,
    input_file,
    load_state,
    project_status,
    read_json_object,
    request_file,
    response_file,
    round_dir,
    save_state,
    scene_file,
    state_file,
    verify_round_evidence,
    write_text_atomic,
)


def _resolve_backend(requested: str, *, llm_profile: str | None) -> str:
    norm = str(requested).strip().lower()
    if norm not in ("auto", "api", "agent"):
        raise SceneWorkflowError(
            "invalid_input",
            f"Unsupported workflow backend {requested!r}; expected auto, api, or agent.",
            stage="workflow.backend",
        )
    if norm == "agent":
        return "agent"
    try:
        LLMConfig.from_env(profile=llm_profile)
        return "api"
    except (LLMConfigError, RuntimeError) as exc:
        if norm == "api":
            raise SceneWorkflowError(
                "llm_unavailable",
                f"Requested backend='api' but LLM config is unavailable: {exc}",
                stage="workflow.backend",
                suggested_action="Configure ai.yaml / UNISIS_LLM_* or use --backend agent.",
            ) from exc
        return "agent"


def _call_llm_raw(**kwargs: Any) -> str:
    from unisis.utils.llm_client import chat_completion_raw

    return chat_completion_raw(**kwargs)


_API_RETRYABLE_CODES = frozenset(
    {
        "llm_response_invalid",
        "invalid_response",
        "invalid_scene_response",
        "invariant_violation",
        "unsafe_path",
        "request_id_mismatch",
    }
)


def _submit_api_round_with_retries(
    output_dir: Path,
    envelope: dict[str, Any],
    *,
    llm_profile: str | None,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Call API LLM backend and submit response, retrying on schema/invariant rejections."""
    attempt_envelope = dict(envelope)
    for attempt in range(1, max(1, int(max_attempts)) + 1):
        try:
            resp_payload = _call_api_backend(attempt_envelope, llm_profile=llm_profile)
            return submit_scene_response(output_dir, response_payload=resp_payload)
        except SceneWorkflowError as exc:
            if exc.code not in _API_RETRYABLE_CODES or attempt >= max_attempts:
                raise
            attempt_envelope = {
                **envelope,
                "previous_attempt_rejection": {
                    "attempt": attempt,
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                },
            }
    raise AssertionError("unreachable")


def _call_api_backend(
    request_envelope: dict[str, Any], *, llm_profile: str | None
) -> dict[str, Any]:
    from unisis.utils.llm_client import parse_json_object

    try:
        cfg = LLMConfig.from_env(profile=llm_profile)
    except (LLMConfigError, RuntimeError) as exc:
        raise SceneWorkflowError(
            "llm_unavailable",
            f"Failed to load LLM config for api backend: {exc}",
            stage="workflow.api",
        ) from exc

    user_payload = {k: v for k, v in request_envelope.items() if k != "system_prompt"}
    try:
        raw_text = _call_llm_raw(
            config=cfg,
            system=str(request_envelope["system_prompt"]),
            user=json.dumps(user_payload, ensure_ascii=False, indent=2),
            temperature=0.2,
        )
        parsed = parse_json_object(raw_text)
    except Exception as exc:
        raise SceneWorkflowError(
            "llm_response_invalid",
            f"API backend returned unparseable JSON response: {exc}",
            stage="workflow.api",
        ) from exc

    if not parsed.get("request_id"):
        parsed["request_id"] = request_envelope["request_id"]
    return parsed


def _load_frozen_task(output_dir: Path) -> TaskInputSpec:
    raw = read_json_object(input_file(output_dir), stage="workflow.input")
    return TaskInputSpec.model_validate(raw)


def _prepare_round_request(
    output_dir: Path,
    state: dict[str, Any],
    task: TaskInputSpec,
    *,
    stage: str,
    round_num: int,
) -> dict[str, Any]:
    request_id = f"req_r{round_num:02d}_{uuid.uuid4().hex[:12]}"
    catalog_robots = build_scene_catalog(
        kind="robots",
        query=task.robot,
        limit=20,
    )
    catalog_objects = build_scene_catalog(
        kind="objects",
        assets_dir=task.extra_assets_dir,
        limit=30,
    )

    envelope: dict[str, Any] = {
        "schema": REQUEST_SCHEMA,
        "request_id": request_id,
        "stage": stage,
        "round": round_num,
        "max_rounds": int(state["max_rounds"]),
        "task": task.model_dump(mode="json"),
        "system_prompt": SYSTEM_PROMPT_GENERATE if stage == "generate" else SYSTEM_PROMPT_REPAIR,
        "response_schema": RESPONSE_JSON_SCHEMA,
        "catalog": {
            "robots": catalog_robots["robots"],
            "objects": catalog_objects["objects"],
        },
        "constraints": {
            "required_entities": list(task.required_entities),
            "sim_backend": task.sim_backend,
            "tolerance_m": task.tolerance_m,
            "require_cameras": task.require_cameras,
        },
    }

    if stage == "repair" and round_num > 1:
        prev_num = round_num - 1
        prev_scene_path = scene_file(output_dir, prev_num)
        prev_check_dir = check_dir(output_dir, prev_num)
        prev_check_file = prev_check_dir / "scene_check.json"
        if prev_scene_path.is_file():
            envelope["previous_scene_yaml"] = prev_scene_path.read_text(encoding="utf-8")
        if prev_check_file.is_file():
            prev_check = read_json_object(prev_check_file, stage="workflow.repair")
            envelope["previous_check"] = {
                "passed": prev_check.get("passed"),
                "scene_errors": prev_check.get("scene_errors", []),
                "entities": prev_check.get("entities", []),
                "warnings": prev_check.get("warnings", []),
            }
        prev_images_file = prev_check_dir / "images.json"
        if prev_images_file.is_file():
            images_doc = read_json_object(prev_images_file, stage="workflow.repair")
            envelope["evidence_images"] = [
                {
                    "alias": v.get("alias"),
                    "phase": v.get("phase"),
                    "path": str((prev_check_dir / str(v["path"])).resolve()),
                }
                for v in (images_doc.get("views") or ())
                if isinstance(v, dict) and v.get("path")
            ]

    req_path = request_file(output_dir, round_num)
    write_json_atomic(req_path, envelope)
    round_dir(output_dir, round_num).mkdir(parents=True, exist_ok=True)

    state["round"] = round_num
    state["status"] = "awaiting_response"
    state["next_action"] = "submit_response"
    state["passed"] = False
    state["error"] = None
    state["active_request_id"] = request_id
    save_state(output_dir, state)
    return envelope


def submit_scene_response(
    output_dir: Path | str,
    response_path: Path | str | None = None,
    *,
    response_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and record a round's JSON response (`response.json` -> `scene.yaml`)."""
    out = Path(output_dir).expanduser().resolve()
    state = load_state(out)
    if state.get("status") != "awaiting_response":
        raise SceneWorkflowError(
            "invalid_state",
            f"Cannot submit response when workspace status is {state.get('status')!r}.",
            stage="workflow.respond",
        )

    rnum = int(state["round"])
    req_doc = read_json_object(request_file(out, rnum), stage="workflow.respond")
    if response_payload is not None:
        raw_resp = dict(response_payload)
    elif response_path is not None:
        raw_resp = read_json_object(
            Path(response_path).expanduser().resolve(), stage="workflow.respond"
        )
    else:
        raise SceneWorkflowError(
            "invalid_input",
            "Either response_path or response_payload is required.",
            stage="workflow.respond",
        )

    try:
        parsed_resp = AgentResponsePayload.model_validate(raw_resp)
        _full_doc, scene_raw, yaml_text = parsed_resp.extract_scene_doc()
    except Exception as exc:
        raise SceneWorkflowError(
            "invalid_response",
            f"Response does not satisfy schema: {exc}",
            stage="workflow.respond",
        ) from exc

    if parsed_resp.request_id != req_doc.get("request_id"):
        raise SceneWorkflowError(
            "request_id_mismatch",
            f"Response request_id {parsed_resp.request_id!r} does not match active request {req_doc.get('request_id')!r}.",
            stage="workflow.respond",
            details={
                "expected": req_doc.get("request_id"),
                "received": parsed_resp.request_id,
            },
        )

    task = _load_frozen_task(out)
    schema_errors, _warns = validate_general_scene(
        scene_raw, require_cameras=task.require_cameras
    )
    if schema_errors:
        raise SceneWorkflowError(
            "invalid_scene_response",
            schema_errors[0]["description"],
            stage="workflow.respond",
            details={"errors": schema_errors},
        )

    req_violations = validate_required_entities(scene_raw, task.required_entities)
    if req_violations:
        raise SceneWorkflowError(
            "invariant_violation",
            req_violations[0],
            stage="workflow.respond",
            details={"violations": req_violations},
        )

    target_scene = scene_file(out, rnum)
    allowed_roots = [out, Path(resolve_project_root()).resolve()]
    if task.extra_assets_dir:
        allowed_roots.append(Path(task.extra_assets_dir).expanduser().resolve())
    path_violations = validate_scene_paths_safe(
        scene_raw, scene_dir=target_scene.parent, allowed_roots=allowed_roots
    )
    if path_violations:
        raise SceneWorkflowError(
            "unsafe_path",
            path_violations[0],
            stage="workflow.respond",
            details={"violations": path_violations},
        )

    if rnum > 1:
        prev_scene = scene_file(out, rnum - 1)
        prev_spec, _ = load_bundle(prev_scene)
        if prev_spec is not None:
            inv_violations = validate_repair_invariants(
                prev_spec.raw,
                scene_raw,
                required_entities=task.required_entities,
            )
            if inv_violations:
                raise SceneWorkflowError(
                    "invariant_violation",
                    inv_violations[0],
                    stage="workflow.respond",
                    details={"violations": inv_violations},
                )

    write_json_atomic(response_file(out, rnum), parsed_resp.model_dump(mode="json"))
    write_text_atomic(target_scene, yaml_text)

    state["status"] = "ready_to_check"
    state["next_action"] = "check"
    state["active_request_id"] = None
    state["error"] = None
    save_state(out, state)
    return project_status(out, state, verify_if_passed=False)


def run_workspace_check(
    output_dir: Path | str, *, static_only: bool = False
) -> dict[str, Any]:
    """Run static and physics verification on the current round's scene.yaml."""
    out = Path(output_dir).expanduser().resolve()
    state = load_state(out)
    if state.get("status") not in ("ready_to_check", "static_passed"):
        raise SceneWorkflowError(
            "invalid_state",
            f"Cannot run check when workspace status is {state.get('status')!r}.",
            stage="workflow.check",
        )

    rnum = int(state["round"])
    task = _load_frozen_task(out)
    target_scene = scene_file(out, rnum)
    c_dir = check_dir(out, rnum)
    result = check_scene(
        target_scene,
        backend=task.sim_backend,
        steps=task.steps,
        tolerance=task.tolerance_m,
        angle_tolerance_deg=task.angle_tolerance_deg,
        static_only=static_only,
        output_dir=c_dir,
        require_cameras=task.require_cameras,
    )

    history = list(state.get("rounds_history") or ())
    history.append(
        {
            "round": rnum,
            "passed": bool(result["passed"]),
            "static_passed": bool(result["static_passed"]),
            "physics_passed": result["physics_passed"],
            "physics_skipped": bool(result.get("physics_skipped")),
            "scene_sha256": sha256_file(target_scene),
            "check_sha256": sha256_file(c_dir / "scene_check.json"),
            "check_path": str(c_dir / "scene_check.json"),
            "error_count": len(result.get("scene_errors") or ()),
        }
    )
    state["rounds_history"] = history
    state["warnings"] = list(result.get("warnings") or ())

    if result["passed"] and not result.get("physics_skipped"):
        state["status"] = "passed"
        state["passed"] = True
        state["next_action"] = "finalize"
        state["error"] = None
    elif result["passed"] and result.get("physics_skipped"):
        state["status"] = "static_passed"
        state["passed"] = False
        state["next_action"] = "check"
        state["error"] = None
    elif rnum < int(state["max_rounds"]):
        state["status"] = "needs_repair"
        state["passed"] = False
        state["next_action"] = "repair"
        state["error"] = {
            "code": "scene_check_failed",
            "scene_errors": result.get("scene_errors", []),
        }
    else:
        state["status"] = "failed"
        state["passed"] = False
        state["next_action"] = "none"
        state["error"] = {
            "code": "max_rounds_exceeded",
            "message": f"Reached max_rounds={state['max_rounds']} without passing scene check.",
            "scene_errors": result.get("scene_errors", []),
        }
    save_state(out, state)
    return project_status(out, state, verify_if_passed=True)


def prepare_scene_repair(
    output_dir: Path | str, *, llm_profile: str | None = None
) -> dict[str, Any]:
    """Advance from `needs_repair` to the next round (writes repair request; executes if api)."""
    out = Path(output_dir).expanduser().resolve()
    state = load_state(out)
    if state.get("status") != "needs_repair":
        raise SceneWorkflowError(
            "invalid_state",
            f"Cannot prepare repair when workspace status is {state.get('status')!r}.",
            stage="workflow.repair",
        )
    rnum = int(state["round"])
    if rnum >= int(state["max_rounds"]):
        raise SceneWorkflowError(
            "max_rounds_exceeded",
            f"Cannot start repair beyond max_rounds={state['max_rounds']}.",
            stage="workflow.repair",
        )
    task = _load_frozen_task(out)
    next_round = rnum + 1
    envelope = _prepare_round_request(
        out, state, task, stage="repair", round_num=next_round
    )
    if state.get("backend") == "api":
        return _submit_api_round_with_retries(out, envelope, llm_profile=llm_profile)
    return project_status(out, state, verify_if_passed=False)


def finalize_scene_workspace(output_dir: Path | str) -> dict[str, Any]:
    """Verify SHA-256 check evidence and copy verified scene.yaml into `final/`."""
    out = Path(output_dir).expanduser().resolve()
    state = load_state(out)
    if state.get("status") not in ("passed", "finalized"):
        raise SceneWorkflowError(
            "invalid_state",
            f"Cannot finalize workspace with status {state.get('status')!r}; pass check first.",
            stage="workflow.finalize",
        )
    rnum = int(state["round"])
    ok, reasons, check_doc = verify_round_evidence(out, state, round_num=rnum)
    if not ok or check_doc is None:
        raise SceneWorkflowError(
            "evidence_mismatch",
            f"Finalization evidence verification failed: {'; '.join(reasons)}",
            stage="workflow.finalize",
            details={"reasons": reasons},
        )

    src_scene = scene_file(out, rnum)
    f_dir = final_dir(out)
    f_scene = f_dir / "scene.yaml"
    write_text_atomic(f_scene, src_scene.read_text(encoding="utf-8"))
    write_json_atomic(f_dir / "scene_check.json", check_doc)

    state["status"] = "finalized"
    state["passed"] = True
    state["next_action"] = "none"
    state["final_round"] = rnum
    state["final_path"] = str(f_scene)
    state["error"] = None
    save_state(out, state)
    return project_status(out, state, verify_if_passed=True)


def get_workspace_status(output_dir: Path | str) -> dict[str, Any]:
    """Inspect workspace status with SHA-256 evidence tamper checking."""
    out = Path(output_dir).expanduser().resolve()
    state = load_state(out)
    return project_status(out, state, verify_if_passed=True)


def build_or_resume_scene(
    output_dir: Path | str,
    task_input: TaskInputSpec | None = None,
    *,
    backend: str = "auto",
    max_rounds: int = 4,
    static_only: bool = False,
    auto_finalize: bool | None = None,
    llm_profile: str | None = None,
) -> dict[str, Any]:
    """Initialize or resume a staged scene workflow loop."""
    if max_rounds < 1:
        raise SceneWorkflowError(
            "invalid_input",
            "max_rounds must be >= 1.",
            stage="workflow.init",
        )
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    task, input_hash = freeze_or_verify_task_input(out, task_input)

    if state_file(out).is_file():
        state = load_state(out)
        if str(backend).lower() != "auto" and str(backend).lower() != state.get("backend"):
            raise SceneWorkflowError(
                "backend_conflict",
                f"Workspace backend is locked to {state.get('backend')!r}; cannot switch to {backend!r}.",
                stage="workflow.resume",
            )
    else:
        resolved_backend = _resolve_backend(backend, llm_profile=llm_profile)
        state = {
            "schema": "unisis.scene_state/v1",
            "backend": resolved_backend,
            "sim_backend": task.sim_backend,
            "input_sha256": input_hash,
            "round": 0,
            "max_rounds": max_rounds,
            "status": "initialized",
            "passed": False,
            "next_action": "generate",
            "active_request_id": None,
            "rounds_history": [],
            "warnings": [],
            "error": None,
        }
        save_state(out, state)

    resolved_backend = str(state["backend"])
    should_finalize = (
        auto_finalize if auto_finalize is not None else (resolved_backend == "api")
    )

    for _ in range(int(state["max_rounds"]) * 3 + 4):
        state = load_state(out)
        status = state.get("status")
        if status == "initialized":
            envelope = _prepare_round_request(
                out, state, task, stage="generate", round_num=1
            )
            if resolved_backend == "api":
                _submit_api_round_with_retries(out, envelope, llm_profile=llm_profile)
                continue
            return project_status(out, state, verify_if_passed=False)

        if status == "awaiting_response":
            if resolved_backend == "agent":
                return project_status(out, state, verify_if_passed=False)
            rnum = int(state["round"])
            envelope = read_json_object(request_file(out, rnum), stage="workflow.api")
            _submit_api_round_with_retries(out, envelope, llm_profile=llm_profile)
            continue

        if status == "ready_to_check":
            run_workspace_check(out, static_only=static_only)
            continue

        if status == "static_passed":
            if static_only:
                return project_status(out, state, verify_if_passed=False)
            run_workspace_check(out, static_only=False)
            continue

        if status == "needs_repair":
            prepare_scene_repair(out, llm_profile=llm_profile)
            if resolved_backend == "agent":
                return project_status(out, load_state(out), verify_if_passed=False)
            continue

        if status == "passed":
            if should_finalize:
                return finalize_scene_workspace(out)
            return project_status(out, state, verify_if_passed=True)

        return project_status(out, state, verify_if_passed=True)

    return project_status(out, load_state(out), verify_if_passed=True)
