"""Agent-native inspection, preflight, and diagnostic helpers for Unisis CLI."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import socket
from pathlib import Path
from typing import Any

from .engine.registry import SUPPORTED_ENGINES
from .workflows.errors import WorkflowError
from .workflows.runs import inspect_run, versions
from .workflows.runtimes import discover_profiles, profile_path, profile_root
from .workflows.storage import dataset_manifest_path, read_json
from .workflows.tasks.base import TaskContract

_LFS_PROBE_EXTENSIONS = {".obj", ".stl", ".glb", ".gltf", ".dae", ".png", ".jpg"}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _parse_skill_frontmatter(text: str) -> tuple[str | None, str | None]:
    """Extract name and description from YAML frontmatter without requiring PyYAML."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, None
    name: str | None = None
    description: str | None = None
    for line in lines[1:]:
        stripped = line.strip()
        if stripped == "---":
            break
        if ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip().strip("'\"")
        if key == "name" and val:
            name = val
        elif key == "description" and val:
            description = val
    return name, description


def discover_skills(repo_root: Path | None = None) -> dict[str, dict[str, str]]:
    """Discover repository skills under skills/*/SKILL.md."""
    root = repo_root or _repo_root()
    skills_dir = root / "skills"
    if not skills_dir.is_dir():
        return {}
    discovered: dict[str, dict[str, str]] = {}
    for skill_file in sorted(skills_dir.glob("*/SKILL.md")):
        try:
            text = skill_file.read_text(encoding="utf-8")
        except OSError:
            continue
        name, description = _parse_skill_frontmatter(text)
        skill_name = name or skill_file.parent.name
        discovered[skill_name] = {
            "description": description or "",
            "path": str(skill_file.relative_to(root)),
        }
    return discovered


def apply_config_overrides(data: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply dotted key=value JSON/string overrides to a configuration mapping."""
    updated = copy.deepcopy(data)
    for item in overrides or ():
        if "=" not in item:
            raise WorkflowError(
                "invalid_input",
                f"Invalid --set override: {item!r}; expected key=value",
                stage="config.override",
            )
        key_path, raw_value = item.split("=", 1)
        segments = [seg.strip() for seg in key_path.split(".")]
        if not segments or any(not seg for seg in segments):
            raise WorkflowError(
                "invalid_input",
                f"Invalid --set key path: {item!r}; expected dotted non-empty segments",
                stage="config.override",
            )
        try:
            parsed_value: Any = json.loads(raw_value)
        except json.JSONDecodeError:
            parsed_value = raw_value
        cursor: Any = updated
        for seg in segments[:-1]:
            if seg not in cursor:
                cursor[seg] = {}
            elif not isinstance(cursor[seg], dict):
                raise WorkflowError(
                    "invalid_input",
                    f"Cannot traverse non-object key {seg!r} in --set {item!r}",
                    stage="config.override",
                )
            cursor = cursor[seg]
        cursor[segments[-1]] = parsed_value
    return updated


def inspect_primitives(name: str | None = None) -> dict[str, Any]:
    """Return structured metadata and prompt schemas for synthesis primitives."""
    from .synthesis.agent.primitive_registry import (
        PRIMITIVE_SPECS,
        PRIMITIVE_SPECS_BY_NAME,
        compact_tool_schema,
    )

    if name is not None:
        spec = PRIMITIVE_SPECS_BY_NAME.get(name)
        if spec is None:
            raise WorkflowError(
                "invalid_input",
                f"Unknown synthesis primitive: {name}",
                stage="cli.primitives",
                details={"available": [s.name for s in PRIMITIVE_SPECS]},
            )
        return {
            "schema_version": 1,
            "primitive": {**spec.catalog_entry(), "prompt_schema": spec.prompt_schema()},
        }
    return {
        "schema_version": 1,
        "count": len(PRIMITIVE_SPECS),
        "compact_schema": compact_tool_schema(),
        "primitives": [
            {**spec.catalog_entry(), "prompt_schema": spec.prompt_schema()}
            for spec in PRIMITIVE_SPECS
        ],
    }


def _resolve_asset_reference(raw_path: str, scene_dir: Path) -> bool:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.exists()
    if (Path.cwd() / candidate).exists():
        return True
    if (scene_dir / candidate).exists():
        return True
    if (_repo_root() / candidate).exists():
        return True
    try:
        from .validation.scene import resolve_entity_mesh_file

        resolved = resolve_entity_mesh_file(scene_dir, raw_path)
    except (ValueError, OSError):
        return False
    return resolved is not None and Path(resolved).exists()


def validate_scene_file(path: Path, *, strict_llm_contract: bool = False) -> dict[str, Any]:
    """Validate a unisis.validation/v1 scene or bundle YAML without starting physics."""
    if importlib.util.find_spec("yaml") is None:
        raise WorkflowError(
            "dependency_unavailable",
            "PyYAML is required for scene validation",
            stage="scene.validate",
            suggested_action=(
                "Run using `uv run unisis ...` in the root simulation environment or install pyyaml."
            ),
        )
    if not path.is_file():
        raise WorkflowError(
            "invalid_input",
            f"Scene file not found: {path}",
            stage="scene.read",
            details={"path": str(path)},
        )

    import yaml

    from .validation.agent.scene_contract import validate_llm_scene_contract
    from .validation.scene_contract_general import validate_general_scene
    from .validation.spec import load_bundle

    try:
        with path.open("r", encoding="utf-8") as handle:
            doc = yaml.safe_load(handle)
        if not isinstance(doc, dict):
            raise ValueError("YAML root must be a mapping")
        scene_spec, task = load_bundle(path)
    except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as exc:
        raise WorkflowError(
            "invalid_scene",
            str(exc),
            stage="scene.validate",
            details={"path": str(path)},
        ) from exc

    has_task = bool("task" in doc or "success" in doc)
    has_scene = scene_spec is not None
    entities: list[Any] = []
    entity_ids: list[str] = []
    camera_aliases: list[str] = []
    sensor_count = 0
    missing_files: list[str] = []
    llm_contract_valid: bool | None = None
    llm_contract_error: str | None = None

    if scene_spec is not None:
        raw_entities = scene_spec.raw.get("entities", [])
        if isinstance(raw_entities, list):
            entities = raw_entities
            for entity in raw_entities:
                if not isinstance(entity, dict):
                    continue
                if entity.get("id"):
                    entity_ids.append(str(entity["id"]))
                file_ref = entity.get("file")
                if isinstance(file_ref, str) and file_ref.strip():
                    if not _resolve_asset_reference(file_ref, path.parent):
                        missing_files.append(file_ref)
                flex_cfg = entity.get("flex")
                if isinstance(flex_cfg, dict):
                    flex_ref = flex_cfg.get("file")
                    if isinstance(flex_ref, str) and flex_ref.strip():
                        if not _resolve_asset_reference(flex_ref, path.parent):
                            missing_files.append(flex_ref)
        raw_sensors = scene_spec.raw.get("sensors", [])
        if isinstance(raw_sensors, list):
            sensor_count = len(raw_sensors)
            for sensor in raw_sensors:
                if (
                    isinstance(sensor, dict)
                    and str(sensor.get("scope", "")).strip().lower() == "scene"
                    and sensor.get("alias")
                ):
                    camera_aliases.append(str(sensor["alias"]).strip())
        general_errors, _general_warnings = validate_general_scene(scene_spec.raw)
        if general_errors:
            raise WorkflowError(
                "invalid_scene",
                general_errors[0]["description"],
                stage="scene.validate",
                details={"path": str(path), "errors": general_errors},
            )
        try:
            validate_llm_scene_contract(scene_spec.raw)
            llm_contract_valid = True
        except ValueError as exc:
            llm_contract_valid = False
            llm_contract_error = str(exc)
            if strict_llm_contract:
                raise WorkflowError(
                    "invalid_scene",
                    llm_contract_error,
                    stage="scene.llm_contract",
                    details={"path": str(path)},
                ) from exc

    if missing_files:
        raise WorkflowError(
            "invalid_scene",
            f"Referenced asset files not found: {', '.join(missing_files)}",
            stage="scene.assets",
            details={"path": str(path), "missing_files": missing_files},
        )

    return {
        "valid": True,
        "path": str(path),
        "has_scene": has_scene,
        "has_task": has_task,
        "task_name": task.name,
        "entity_count": len(entities),
        "entity_ids": entity_ids,
        "sensor_count": sensor_count,
        "camera_aliases": camera_aliases,
        "missing_files": missing_files,
        "llm_contract_valid": llm_contract_valid,
        "llm_contract_error": llm_contract_error,
        "signals": dict(task.signals),
        "stages": [stage.name for stage in task.stages],
        "ontology_tags": task.ontology_tags or [],
    }


def _profile_venv_ready(profile: Path) -> bool:
    return (profile / ".venv" / "bin" / "python").is_file() or (
        profile / ".venv" / "Scripts" / "python.exe"
    ).is_file()


def preflight_workflow(
    kind: str,
    config: Any,
    *,
    runtime: str | None = None,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify runtime profiles, dataset provenance, and output directory availability."""
    checks: dict[str, Any] = {}
    checked = ["configuration"]
    remaining_unchecked = [
        "dependencies",
        "assets",
        "device",
        "execution",
        "semantic_compatibility",
    ]

    if runtime:
        profile = profile_path(runtime, capability=kind)
        venv_ready = _profile_venv_ready(profile)
        checks["runtime"] = {
            "profile": runtime,
            "path": str(profile),
            "locked": True,
            "venv_ready": venv_ready,
        }
        checked.append("runtime")
        if not venv_ready:
            raise WorkflowError(
                "dependency_unavailable",
                f"Runtime profile environment is not synced: {runtime}",
                stage="config.preflight",
                details={"profile": runtime, "path": str(profile)},
                suggested_action=f"Run uv sync --locked --project {profile}",
            )
        if "dependencies" in remaining_unchecked:
            remaining_unchecked.remove("dependencies")

    policy = getattr(config, "policy", None)
    policy_runtime = getattr(policy, "runtime", None) if policy is not None else None
    if policy_runtime:
        p_profile = profile_path(policy_runtime, capability="policy")
        p_venv_ready = _profile_venv_ready(p_profile)
        checks["policy_runtime"] = {
            "profile": policy_runtime,
            "path": str(p_profile),
            "locked": True,
            "venv_ready": p_venv_ready,
        }
        checked.append("policy_runtime")
        if not p_venv_ready:
            raise WorkflowError(
                "dependency_unavailable",
                f"Policy runtime profile environment is not synced: {policy_runtime}",
                stage="config.preflight",
                details={"profile": policy_runtime, "path": str(p_profile)},
                suggested_action=f"Run uv sync --locked --project {p_profile}",
            )

    if kind == "train":
        dataset_root = Path(config.dataset)
        try:
            manifest = read_json(dataset_manifest_path(dataset_root))
            info = read_json(dataset_root / "meta/info.json")
            TaskContract.model_validate(manifest["contract"])
            repo_id = manifest["dataset"]["repo_id"]
            if not isinstance(repo_id, str) or not repo_id.strip():
                raise ValueError("dataset.repo_id must be nonempty")
            total_frames = info.get("total_frames")
            if (
                isinstance(total_frames, bool)
                or not isinstance(total_frames, (int, float))
                or int(total_frames) < 1
            ):
                raise ValueError("meta/info.json total_frames must be >= 1")
            fps = info.get("fps")
            if (
                isinstance(fps, bool)
                or not isinstance(fps, (int, float))
                or float(fps) <= 0
            ):
                raise ValueError("meta/info.json fps must be > 0")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise WorkflowError(
                "invalid_dataset",
                "Dataset needs valid meta/workflows.json contract and meta/info.json",
                stage="config.preflight",
                details={"dataset": str(dataset_root)},
            ) from exc
        checks["dataset"] = {
            "path": str(dataset_root),
            "repo_id": repo_id,
            "frames": info.get("total_frames"),
        }
        checked.append("dataset")

    if run_dir is not None:
        resolved_run_dir = run_dir.resolve()
        if resolved_run_dir.exists():
            raise WorkflowError(
                "output_exists",
                f"Run directory already exists: {resolved_run_dir}",
                stage="config.preflight",
                details={"run_dir": str(resolved_run_dir)},
            )
        checks["run_dir"] = {"path": str(resolved_run_dir), "available": True}
        checked.append("run_dir")

    return {
        "valid": True,
        "kind": kind,
        "checked": checked,
        "unchecked": remaining_unchecked,
        "checks": checks,
        "config": config.model_dump(mode="json"),
    }


def read_run_events(path: Path, *, tail: int = 50) -> dict[str, Any]:
    """Read and tail structured events.jsonl for a workflow run directory."""
    if tail < 1:
        raise WorkflowError(
            "invalid_input",
            "--tail must be >= 1",
            stage="cli.parse",
        )
    manifest = inspect_run(path)
    events_file = path.resolve() / "events.jsonl"
    if not events_file.is_file():
        return {
            "run_id": manifest["run_id"],
            "status": manifest["status"],
            "total_events": 0,
            "events": [],
        }
    events: list[Any] = []
    for raw_line in events_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        events.append(json.loads(line))
    return {
        "run_id": manifest["run_id"],
        "status": manifest["status"],
        "total_events": len(events),
        "events": events[-tail:],
    }


def _check_tcp_listening(host: str, port: int, timeout_s: float = 0.15) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _inspect_assets(repo_root: Path) -> dict[str, Any]:
    assets_dir = repo_root / "assets"
    if not assets_dir.is_dir():
        return {
            "path": str(assets_dir),
            "present": False,
            "populated": False,
            "lfs_pointer_detected": False,
        }
    has_entries = any(assets_dir.iterdir())
    lfs_pointer = False
    for candidate in assets_dir.rglob("*"):
        if not candidate.is_file() or candidate.suffix.lower() not in _LFS_PROBE_EXTENSIONS:
            continue
        try:
            with candidate.open("rb") as handle:
                prefix = handle.read(64)
            if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
                lfs_pointer = True
                break
        except OSError:
            continue
    return {
        "path": str(assets_dir),
        "present": True,
        "populated": has_entries,
        "lfs_pointer_detected": lfs_pointer,
    }


def _inspect_llm(*, llm_profile: str | None, live_llm: bool) -> dict[str, Any]:
    from .utils.llm_config import LLMConfig, LLMConfigError

    try:
        cfg = LLMConfig.from_env(profile=llm_profile)
    except (LLMConfigError, RuntimeError) as exc:
        return {"configured": False, "error": str(exc)}

    result: dict[str, Any] = {
        "configured": True,
        "profile": llm_profile or os.environ.get("UNISIS_LLM_PROFILE"),
        "model": cfg.model,
        "base_url": cfg.base_url,
    }
    if live_llm:
        from .synthesis.agent.llm_smoke import run_smoke

        try:
            reply = run_smoke(profile=llm_profile)
            result["live_ok"] = True
            result["reply"] = reply
        except Exception as exc:
            result["live_ok"] = False
            result["live_error"] = type(exc).__name__
    return result


def doctor(
    *,
    profile: str | None = None,
    llm_profile: str | None = None,
    live_llm: bool = False,
) -> dict[str, Any]:
    """Non-destructive diagnostic report for environments, profiles, assets, LLM, and renderer."""
    import sys

    warnings: list[str] = []
    if "UV_PROJECT_ENVIRONMENT" in os.environ:
        warnings.append(
            "UV_PROJECT_ENVIRONMENT is exported; automatic profile launches may target the wrong venv."
        )

    profiles = discover_profiles()
    if profile is not None:
        if profile not in profiles:
            raise WorkflowError(
                "runtime_unavailable",
                f"Runtime profile not found: {profile}",
                stage="cli.doctor",
                details={"available": sorted(profiles)},
            )
        profiles = {profile: profiles[profile]}

    root = profile_root()
    profile_status = {
        name: {
            **meta,
            "venv_ready": _profile_venv_ready(root / name),
        }
        for name, meta in profiles.items()
    }

    return {
        "schema_version": 1,
        "environment": {
            "python_executable": sys.executable,
            "uv_available": shutil.which("uv") is not None,
            "warnings": warnings,
        },
        "versions": versions(),
        "simulation_backends": {
            name: {
                "installed": importlib.util.find_spec(cfg["package"]) is not None,
                "uv_extra": cfg.get("uv_extra"),
            }
            for name, cfg in SUPPORTED_ENGINES.items()
        },
        "assets": _inspect_assets(_repo_root()),
        "runtime_profiles": profile_status,
        "llm": _inspect_llm(llm_profile=llm_profile, live_llm=live_llm),
        "renderer": {
            "tcp_9888_listening": _check_tcp_listening("127.0.0.1", 9888),
            "http_9889_listening": _check_tcp_listening("127.0.0.1", 9889),
        },
    }
