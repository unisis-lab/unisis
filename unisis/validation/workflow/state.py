"""Atomic workspace state management and SHA-256 evidence verification."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

from unisis.validation.scene_check import write_json_atomic
from unisis.validation.scene_check_static import (
    resolve_scene_asset_file,
    sha256_file,
)
from unisis.validation.workflow.contracts import (
    WORKFLOW_SCHEMA,
    SceneWorkflowError,
    TaskInputSpec,
)


def input_file(output_dir: Path) -> Path:
    return output_dir / "input" / "task.json"


def state_file(output_dir: Path) -> Path:
    return output_dir / "state.json"


def round_dir(output_dir: Path, round_num: int) -> Path:
    return output_dir / "builds" / f"round_{round_num:02d}"


def request_file(output_dir: Path, round_num: int) -> Path:
    return round_dir(output_dir, round_num) / "agent" / "request.json"


def response_file(output_dir: Path, round_num: int) -> Path:
    return round_dir(output_dir, round_num) / "agent" / "response.json"


def scene_file(output_dir: Path, round_num: int) -> Path:
    return round_dir(output_dir, round_num) / "scene.yaml"


def check_dir(output_dir: Path, round_num: int) -> Path:
    return round_dir(output_dir, round_num) / "check"


def final_dir(output_dir: Path) -> Path:
    return output_dir / "final"


def write_text_atomic(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def read_json_object(path: Path, *, stage: str) -> dict[str, Any]:
    if not path.is_file():
        raise SceneWorkflowError(
            "missing_file",
            f"Expected JSON file not found: {path}",
            stage=stage,
            details={"path": str(path)},
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SceneWorkflowError(
            "invalid_json",
            f"Failed to read JSON file {path}: {exc}",
            stage=stage,
            details={"path": str(path)},
        ) from exc
    if not isinstance(payload, dict):
        raise SceneWorkflowError(
            "invalid_json",
            f"JSON root must be an object in {path}",
            stage=stage,
            details={"path": str(path)},
        )
    return payload


def canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def freeze_or_verify_task_input(output_dir: Path, incoming: TaskInputSpec | None) -> tuple[TaskInputSpec, str]:
    """Freeze task input on initial creation, or verify strict equality on resume."""
    task_path = input_file(output_dir)
    if task_path.is_file():
        stored_raw = read_json_object(task_path, stage="workflow.input")
        stored_task = TaskInputSpec.model_validate(stored_raw)
        stored_hash = canonical_json_sha256(stored_task.model_dump(mode="json"))
        if incoming is not None:
            incoming_hash = canonical_json_sha256(incoming.model_dump(mode="json"))
            if incoming_hash != stored_hash:
                raise SceneWorkflowError(
                    "input_conflict",
                    "Resumed workspace task input conflicts with frozen input/task.json.",
                    stage="workflow.resume",
                    details={
                        "output_dir": str(output_dir),
                        "expected_sha256": stored_hash,
                        "received_sha256": incoming_hash,
                    },
                    suggested_action="Use a fresh --output directory or omit conflicting task inputs when resuming.",
                )
        return stored_task, stored_hash

    if incoming is None:
        raise SceneWorkflowError(
            "invalid_input",
            f"Workspace {output_dir} has no input/task.json; provide --prompt or --input.",
            stage="workflow.init",
            details={"output_dir": str(output_dir)},
        )
    serialized = incoming.model_dump(mode="json")
    write_json_atomic(task_path, serialized)
    return incoming, canonical_json_sha256(serialized)


def load_state(output_dir: Path) -> dict[str, Any]:
    return read_json_object(state_file(output_dir), stage="workflow.state")


def save_state(output_dir: Path, state: Mapping[str, Any]) -> None:
    write_json_atomic(state_file(output_dir), dict(state))


def verify_round_evidence(
    output_dir: Path,
    state: Mapping[str, Any],
    *,
    round_num: int | None = None,
) -> tuple[bool, list[str], dict[str, Any] | None]:
    """Verify SHA-256 digests of scene.yaml, assets, scene_check.json, and view PNGs."""
    rnum = int(round_num if round_num is not None else state.get("round", 0))
    if rnum < 1:
        return False, ["No completed build round exists."], None

    c_dir = check_dir(output_dir, rnum)
    check_path = c_dir / "scene_check.json"
    s_path = scene_file(output_dir, rnum)
    if not check_path.is_file() or not s_path.is_file():
        return False, ["Missing round scene.yaml or check/scene_check.json."], None

    try:
        check_doc = json.loads(check_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"Corrupt scene_check.json: {exc}"], None

    reasons: list[str] = []
    if check_doc.get("passed") is not True:
        reasons.append("check/scene_check.json passed is not True.")
    if check_doc.get("physics_skipped") is True or check_doc.get("physics_passed") is not True:
        reasons.append("Live physics verification has not passed (physics_skipped or physics_passed is not True).")

    recorded_scene_sha = None
    recorded_check_sha = None
    for item in reversed(state.get("rounds_history") or ()):
        if isinstance(item, Mapping) and int(item.get("round", -1)) == rnum:
            recorded_scene_sha = item.get("scene_sha256")
            recorded_check_sha = item.get("check_sha256")
            break

    actual_scene_sha = sha256_file(s_path)
    actual_check_sha = sha256_file(check_path)
    digests = check_doc.get("digests") or {}
    if digests.get("scene.yaml") != actual_scene_sha:
        reasons.append("scene.yaml SHA-256 mismatch against check/scene_check.json.")
    if recorded_scene_sha is not None and recorded_scene_sha != actual_scene_sha:
        reasons.append("scene.yaml SHA-256 mismatch against state.json round record.")
    if recorded_check_sha is not None and recorded_check_sha != actual_check_sha:
        reasons.append("check/scene_check.json SHA-256 mismatch against state.json round record.")

    physics_path = c_dir / "physics_check.json"
    expected_physics_sha = digests.get("physics_check.json")
    if not physics_path.is_file():
        reasons.append("check/physics_check.json is missing.")
    elif expected_physics_sha and sha256_file(physics_path) != expected_physics_sha:
        reasons.append("check/physics_check.json SHA-256 mismatch.")
    else:
        try:
            physics_doc = json.loads(physics_path.read_text(encoding="utf-8"))
            if physics_doc.get("passed") is not True:
                reasons.append("check/physics_check.json passed is not True.")
        except (OSError, json.JSONDecodeError) as exc:
            reasons.append(f"Corrupt physics_check.json: {exc}")

    for ref_item in check_doc.get("asset_references") or ():
        if not isinstance(ref_item, Mapping):
            continue
        ref = str(ref_item.get("ref", ""))
        dkey = str(ref_item.get("digest_key", ""))
        expected_sha = digests.get(dkey)
        resolved = resolve_scene_asset_file(ref, scene_dir=s_path.parent)
        if resolved is None or not resolved.is_file():
            reasons.append(f"Referenced asset missing at verification time: {ref!r}")
        elif expected_sha and sha256_file(resolved) != expected_sha:
            reasons.append(f"Referenced asset SHA-256 mismatch: {ref!r}")

    if "images.json" in digests:
        images_path = c_dir / "images.json"
        if not images_path.is_file():
            reasons.append("check/images.json is missing.")
        elif sha256_file(images_path) != digests["images.json"]:
            reasons.append("check/images.json SHA-256 mismatch.")
        else:
            try:
                images_doc = json.loads(images_path.read_text(encoding="utf-8"))
                for view in images_doc.get("views") or ():
                    rel_png = view.get("path")
                    exp_png_sha = view.get("sha256")
                    if rel_png:
                        png_file = c_dir / str(rel_png)
                        if not png_file.is_file():
                            reasons.append(f"Captured view PNG missing: {rel_png}")
                        elif exp_png_sha and sha256_file(png_file) != exp_png_sha:
                            reasons.append(f"Captured view PNG SHA-256 mismatch: {rel_png}")
            except (OSError, json.JSONDecodeError) as exc:
                reasons.append(f"Corrupt images.json: {exc}")

    return len(reasons) == 0, reasons, check_doc


def project_status(
    output_dir: Path,
    state: Mapping[str, Any],
    *,
    verify_if_passed: bool = True,
) -> dict[str, Any]:
    """Return canonical machine-readable workflow projection."""
    rnum = int(state.get("round", 0))
    status = str(state.get("status", "initialized"))
    passed = bool(state.get("passed", False))
    next_action = str(state.get("next_action", "none"))
    error_obj = state.get("error")

    req_path = request_file(output_dir, rnum) if rnum >= 1 and request_file(output_dir, rnum).is_file() else None
    sc_path = scene_file(output_dir, rnum) if rnum >= 1 and scene_file(output_dir, rnum).is_file() else None
    chk_path = (check_dir(output_dir, rnum) / "scene_check.json") if rnum >= 1 and (check_dir(output_dir, rnum) / "scene_check.json").is_file() else None
    fin_file = final_dir(output_dir) / "scene.yaml"
    fin_path = str(fin_file) if fin_file.is_file() else None

    if verify_if_passed and status in ("passed", "finalized"):
        ok, reasons, _ = verify_round_evidence(output_dir, state, round_num=rnum)
        if not ok:
            passed = False
            status = "failed"
            next_action = "none"
            error_obj = {
                "code": "evidence_mismatch",
                "message": "; ".join(reasons),
                "reasons": reasons,
            }
        elif status == "finalized" and fin_path is not None and sc_path is not None:
            if sha256_file(fin_file) != sha256_file(sc_path):
                passed = False
                status = "failed"
                next_action = "none"
                error_obj = {
                    "code": "evidence_mismatch",
                    "message": "final/scene.yaml does not match verified round scene.yaml",
                }

    return {
        "schema": WORKFLOW_SCHEMA,
        "output_dir": str(output_dir),
        "status": status,
        "passed": passed,
        "backend": state.get("backend"),
        "sim_backend": state.get("sim_backend"),
        "round": rnum,
        "max_rounds": int(state.get("max_rounds", 4)),
        "next_action": next_action,
        "request_path": str(req_path) if req_path is not None else None,
        "scene_path": str(sc_path) if sc_path is not None else None,
        "check_path": str(chk_path) if chk_path is not None else None,
        "final_path": fin_path,
        "error": error_obj,
        "warnings": list(state.get("warnings") or ()),
    }
