"""Demonstrate Unisis's agent-native JSON CLI control plane.

Executes machine-readable inspection, static scene validation, stdin workflow
config overrides (--config - --set k=v), and structured WorkflowError handling,
asserting that every CLI stdout payload is strictly valid JSON.

Usage:
    uv run python -m examples.agent.cli_control_plane
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_SCENE = Path("examples/validation/lift_safety_bundle.yaml")
DEFAULT_WORKFLOW_CONFIG = Path("examples/workflows/eval-libero-smolvla.json")
DEFAULT_OUTPUT = Path("outputs/agent/control-plane-report.json")


def run_cli_json(
    argv: list[str],
    *,
    stdin_text: str | None = None,
) -> tuple[int, dict[str, Any], str]:
    """Invoke `python -m unisis.cli` and parse its single JSON stdout payload."""
    proc = subprocess.run(
        [sys.executable, "-m", "unisis.cli", *argv],
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    raw_stdout = proc.stdout.strip()
    if not raw_stdout:
        raise RuntimeError(
            f"unisis.cli {argv} produced empty stdout (rc={proc.returncode}, stderr={proc.stderr})"
        )
    payload = json.loads(raw_stdout)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object on stdout, got {type(payload).__name__}")
    return proc.returncode, payload, proc.stderr


def run_checks(scene_path: Path, workflow_config_path: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    rc, cap, _ = run_cli_json(["capabilities"])
    cap_ok = (
        rc == 0
        and isinstance(cap.get("simulation_backends"), dict)
        and len(cap.get("synthesis_primitives", [])) >= 8
        and isinstance(cap.get("agent_skills"), dict)
    )
    checks.append(
        {
            "name": "capabilities",
            "passed": cap_ok,
            "backends": [
                k for k, v in cap.get("simulation_backends", {}).items() if v.get("installed")
            ],
            "primitives": cap.get("synthesis_primitives", []),
            "skills": sorted(cap.get("agent_skills", {}).keys()),
        }
    )

    rc, doc, _ = run_cli_json(["doctor"])
    doc_ok = rc == 0 and isinstance(doc.get("assets"), dict) and isinstance(doc.get("environment"), dict)
    checks.append(
        {
            "name": "doctor",
            "passed": doc_ok,
            "uv_available": doc.get("environment", {}).get("uv_available"),
            "assets_present": doc.get("assets", {}).get("present"),
            "lfs_pointer_detected": doc.get("assets", {}).get("lfs_pointer_detected"),
        }
    )

    rc, prim, _ = run_cli_json(["primitives", "--name", "grasp_object"])
    prim_obj = prim.get("primitive", {})
    prim_ok = (
        rc == 0
        and prim_obj.get("name") == "grasp_object"
        and bool(prim_obj.get("prompt_schema"))
    )
    checks.append(
        {
            "name": "primitives_grasp_object",
            "passed": prim_ok,
            "primitive_name": prim_obj.get("name"),
        }
    )

    rc, scene_res, _ = run_cli_json(["scene", "validate", str(scene_path)])
    scene_ok = (
        rc == 0
        and scene_res.get("valid") is True
        and scene_res.get("has_scene") is True
        and scene_res.get("has_task") is True
        and scene_res.get("missing_files") == []
    )
    checks.append(
        {
            "name": "scene_validate",
            "passed": scene_ok,
            "task_name": scene_res.get("task_name"),
            "entity_count": scene_res.get("entity_count"),
        }
    )

    cfg_text = workflow_config_path.read_text(encoding="utf-8")
    rc, val_res, _ = run_cli_json(
        [
            "validate",
            "--kind",
            "eval",
            "--config",
            "-",
            "--set",
            "policy.device=cpu",
            "--set",
            "video.mode=none",
        ],
        stdin_text=cfg_text,
    )
    val_ok = (
        rc == 0
        and val_res.get("valid") is True
        and val_res.get("config", {}).get("policy", {}).get("device") == "cpu"
        and val_res.get("config", {}).get("video", {}).get("mode") == "none"
    )
    checks.append(
        {
            "name": "validate_stdin_overrides",
            "passed": val_ok,
            "policy_device": val_res.get("config", {}).get("policy", {}).get("device"),
            "video_mode": val_res.get("config", {}).get("video", {}).get("mode"),
        }
    )

    rc, err_res, _ = run_cli_json(
        [
            "validate",
            "--kind",
            "eval",
            "--config",
            "-",
            "--set",
            "bad_override_without_equals",
        ],
        stdin_text=cfg_text,
    )
    err = err_res.get("error", {})
    err_ok = (
        rc == 2
        and err.get("code") == "invalid_input"
        and err.get("stage") == "config.override"
    )
    checks.append(
        {
            "name": "structured_workflow_error",
            "passed": err_ok,
            "exit_code": rc,
            "error_code": err.get("code"),
            "error_stage": err.get("stage"),
        }
    )

    return {
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--workflow-config", type=Path, default=DEFAULT_WORKFLOW_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run_checks(args.scene, args.workflow_config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
