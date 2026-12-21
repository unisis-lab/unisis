"""CLI subcommands for `unisis scene ...`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from unisis.cli_inspect import validate_scene_file
from unisis.workflows.errors import WorkflowError

if TYPE_CHECKING:
    from unisis.validation.workflow import TaskInputSpec


def add_scene_subcommands(scene_parser: argparse.ArgumentParser) -> None:
    """Register all subcommands under `unisis scene`."""
    sub = scene_parser.add_subparsers(dest="scene_operation", required=True)

    val = sub.add_parser(
        "validate", help="Validate a scene or bundle YAML without starting physics"
    )
    val.add_argument("path", type=Path)
    val.add_argument(
        "--strict-llm-contract",
        action="store_true",
        help="Require strict LLM scene contract keys (create_scene, camera, sensors)",
    )

    cat = sub.add_parser(
        "catalog", help="List discovered local robots and scene mesh assets"
    )
    cat.add_argument("--kind", choices=("all", "robots", "objects"), default="all")
    cat.add_argument("--query", type=str, default=None)
    cat.add_argument("--assets-dir", type=Path, default=None)
    cat.add_argument("--with-bounds", action="store_true")
    cat.add_argument("--limit", type=int, default=200)

    chk = sub.add_parser(
        "check",
        help="Run static verification, cross-backend physics check, and multi-view camera capture",
    )
    chk.add_argument("path", type=Path)
    chk.add_argument(
        "--backend", choices=("genesis", "mujoco", "newton"), default="genesis"
    )
    chk.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    chk.add_argument(
        "--newton-solver",
        choices=("auto", "xpbd", "mujoco", "steel"),
        default=None,
    )
    chk.add_argument("--steps", type=int, default=200)
    chk.add_argument("--tolerance", type=float, default=0.05)
    chk.add_argument("--angle-tolerance", type=float, default=15.0)
    chk.add_argument("--static-only", action="store_true")
    chk.add_argument("--output", type=Path, default=None)
    chk.add_argument("--require-cameras", action="store_true")
    chk.add_argument("--no-render", action="store_true")

    bld = sub.add_parser(
        "build", help="Initialize or resume an api/agent staged scene construction workspace"
    )
    bld.add_argument("--output", type=Path, required=True)
    bld.add_argument("--prompt", type=str, default=None)
    bld.add_argument("--input", type=Path, default=None)
    bld.add_argument("--backend", choices=("auto", "api", "agent"), default="auto")
    bld.add_argument(
        "--sim-backend", choices=("genesis", "mujoco", "newton"), default="genesis"
    )
    bld.add_argument("--steps", type=int, default=200)
    bld.add_argument("--tolerance", type=float, default=0.05)
    bld.add_argument("--angle-tolerance", type=float, default=15.0)
    bld.add_argument("--max-rounds", type=int, default=4)
    bld.add_argument("--robot", type=str, default=None)
    bld.add_argument("--required-entity", action="append", default=[])
    bld.add_argument("--require-cameras", action="store_true")
    bld.add_argument("--assets-dir", type=Path, default=None)
    bld.add_argument("--static-only", action="store_true")
    bld.add_argument(
        "--auto-finalize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Automatically copy verified scene.yaml into final/ once check passes.",
    )
    bld.add_argument("--llm-profile", type=str, default=None)

    rsp = sub.add_parser(
        "respond", help="Submit an agent JSON response (`response.json`) for the active round"
    )
    rsp.add_argument("--output", type=Path, required=True)
    rsp.add_argument("--response", type=Path, required=True)

    rep = sub.add_parser(
        "repair", help="Advance a `needs_repair` workspace to the next repair round"
    )
    rep.add_argument("--output", type=Path, required=True)
    rep.add_argument("--llm-profile", type=str, default=None)

    fin = sub.add_parser(
        "finalize", help="Verify evidence hashes and copy verified scene.yaml to final/"
    )
    fin.add_argument("--output", type=Path, required=True)

    st = sub.add_parser("status", help="Inspect workspace status and evidence hashes")
    st.add_argument("--output", type=Path, required=True)


def _load_task_input_from_args(args: argparse.Namespace) -> TaskInputSpec | None:
    from unisis.validation.workflow import TaskInputSpec

    if args.input is not None:
        raw = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise WorkflowError(
                "invalid_input",
                "--input file must contain a JSON object",
                stage="scene.build",
            )
        return TaskInputSpec.model_validate(raw)
    if args.prompt is not None:
        return TaskInputSpec(
            prompt=args.prompt,
            required_entities=list(args.required_entity or ()),
            robot=args.robot,
            sim_backend=args.sim_backend,
            steps=args.steps,
            tolerance_m=args.tolerance,
            angle_tolerance_deg=args.angle_tolerance,
            require_cameras=bool(args.require_cameras),
            extra_assets_dir=str(args.assets_dir) if args.assets_dir is not None else None,
        )
    return None


def execute_scene_command(args: argparse.Namespace) -> dict[str, Any]:
    """Execute a `unisis scene ...` subcommand and translate domain errors to WorkflowError."""
    from unisis.validation.scene_catalog import build_scene_catalog
    from unisis.validation.scene_check import check_scene
    from unisis.validation.workflow import (
        SceneWorkflowError,
        build_or_resume_scene,
        finalize_scene_workspace,
        get_workspace_status,
        prepare_scene_repair,
        submit_scene_response,
    )

    op = args.scene_operation
    try:
        if op == "validate":
            return validate_scene_file(
                args.path, strict_llm_contract=args.strict_llm_contract
            )
        if op == "catalog":
            return build_scene_catalog(
                kind=args.kind,
                query=args.query,
                assets_dir=args.assets_dir,
                with_bounds=bool(args.with_bounds),
                limit=args.limit,
            )
        if op == "check":
            return check_scene(
                args.path,
                backend=args.backend,
                device=args.device,
                newton_solver=args.newton_solver,
                steps=args.steps,
                tolerance=args.tolerance,
                angle_tolerance_deg=args.angle_tolerance,
                static_only=bool(args.static_only),
                output_dir=args.output,
                require_cameras=bool(args.require_cameras),
                render_views=not bool(args.no_render),
            )
        if op == "build":
            task_input = _load_task_input_from_args(args)
            return build_or_resume_scene(
                args.output,
                task_input=task_input,
                backend=args.backend,
                max_rounds=args.max_rounds,
                static_only=bool(args.static_only),
                auto_finalize=args.auto_finalize,
                llm_profile=args.llm_profile,
            )
        if op == "respond":
            return submit_scene_response(args.output, args.response)
        if op == "repair":
            return prepare_scene_repair(args.output, llm_profile=args.llm_profile)
        if op == "finalize":
            return finalize_scene_workspace(args.output)
        if op == "status":
            return get_workspace_status(args.output)
    except SceneWorkflowError as exc:
        raise WorkflowError(
            exc.code,
            exc.message,
            stage=exc.stage,
            details=exc.details,
            suggested_action=exc.suggested_action,
        ) from exc

    raise WorkflowError(
        "invalid_input",
        f"Unknown scene subcommand: {op!r}",
        stage="scene.dispatch",
    )
