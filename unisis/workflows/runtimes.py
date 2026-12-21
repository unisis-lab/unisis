"""Launch locked runtime profiles in independent processes."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import WorkflowError


class RuntimeProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = ""
    capabilities: tuple[str, ...] = Field(min_length=1)


def profile_root():
    configured = os.environ.get("UNISIS_RUNTIME_ROOT")
    return (
        Path(configured).expanduser().resolve()
        if configured
        else (Path(__file__).resolve().parents[2] / "profiles")
    )


def discover_profiles():
    profiles = {}
    for project in sorted(profile_root().glob("*/pyproject.toml")):
        metadata = (
            tomllib.loads(project.read_text())
            .get("tool", {})
            .get("unisis", {})
            .get("runtime")
        )
        if metadata is not None:
            try:
                metadata = RuntimeProfile.model_validate(metadata).model_dump(
                    mode="json"
                )
            except ValidationError as exc:
                raise WorkflowError(
                    "invalid_runtime",
                    f"Invalid runtime declaration in {project}: {exc}",
                ) from exc
            profiles[project.parent.name] = {
                **metadata,
                "locked": (project.parent / "uv.lock").is_file(),
            }
    return profiles


def profile_path(name, capability=None):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise WorkflowError(
            "invalid_runtime", "Runtime name must identify a profile directory"
        )
    profiles = discover_profiles()
    if name not in profiles:
        raise WorkflowError("runtime_unavailable", f"Runtime profile not found: {name}")
    descriptor = profiles[name]
    if not descriptor["locked"]:
        raise WorkflowError(
            "runtime_unlocked", f"Runtime profile needs uv.lock: {name}"
        )
    if capability is not None and capability not in descriptor.get("capabilities", []):
        raise WorkflowError(
            "unsupported_capability", f"Runtime {name} does not declare {capability}"
        )
    profile = profile_root() / name
    return profile


def launch_run(name, operation, config, run_dir, *, config_payload=None):
    profile = profile_path(name, capability=operation)
    uv = shutil.which("uv")
    if uv is None:
        raise WorkflowError(
            "dependency_unavailable", "Install uv to launch runtime profiles"
        )
    config_arg = "-" if config_payload is not None else str(Path(config).resolve())
    command = [
        uv,
        "run",
        "--locked",
        "--project",
        str(profile),
        "unisis",
        operation,
        "--config",
        config_arg,
        "--run-dir",
        str(Path(run_dir).resolve()),
    ]
    # Capture the single JSON result so even a uv startup failure has a structured response.
    environment = os.environ.copy()
    environment.pop("VIRTUAL_ENV", None)
    environment.pop("UV_PROJECT_ENVIRONMENT", None)
    environment["UNISIS_RUNTIME_PROFILE"] = str(profile)
    stdin_payload = (
        json.dumps(config_payload, ensure_ascii=False, allow_nan=False)
        if config_payload is not None
        else None
    )
    result = subprocess.run(
        command,
        env=environment,
        input=stdin_payload,
        stdout=subprocess.PIPE,
        text=True,
        check=False,
    )
    try:
        payload = json.loads(result.stdout)
        if not isinstance(payload, dict) or (
            result.returncode and "error" not in payload
        ):
            raise ValueError("Worker did not return a result or structured error")
    except (ValueError, TypeError) as exc:
        raise WorkflowError(
            "runtime_start_failed",
            "Runtime did not return a valid JSON result; inspect stderr",
            category="dependency",
            stage="runtime.launch",
            details={"profile": name, "exit_code": result.returncode},
            suggested_action=(
                f"Run uv sync --locked --project {profile} and resolve its dependency or "
                "startup error before starting a fresh run."
            ),
        ) from exc
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    return result.returncode


def runtime_metadata():
    profile = os.environ.get("UNISIS_RUNTIME_PROFILE")
    if profile is None:
        candidate = Path(sys.prefix).parent
        if (candidate / "uv.lock").is_file() and (
            candidate / "pyproject.toml"
        ).is_file():
            metadata = tomllib.loads((candidate / "pyproject.toml").read_text())
            if metadata.get("tool", {}).get("unisis", {}).get("runtime"):
                profile = str(candidate)
    result = {"python_executable": sys.executable, "prefix": sys.prefix}
    if profile:
        lock = Path(profile) / "uv.lock"
        result.update(
            profile=Path(profile).name,
            lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest(),
        )
    return result
