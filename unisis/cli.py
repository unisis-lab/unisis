"""Unified command-line entry point for Unisis."""

import argparse
import importlib.util
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from .cli_inspect import (
    apply_config_overrides,
    discover_skills,
    doctor,
    inspect_primitives,
    preflight_workflow,
    read_run_events,
)
from .cli_scene import add_scene_subcommands, execute_scene_command
from .engine.registry import SUPPORTED_ENGINES
from .workflows.collection.config import NativeCollectConfig
from .workflows.errors import WorkflowError, at_stage
from .workflows.evaluation.config import BenchmarkEvaluationConfig
from .workflows.runs import Run, inspect_run, request_stop, versions
from .workflows.runtimes import discover_profiles
from .workflows.storage import read_json
from .workflows.training.finetune import FineTuneConfig

SCHEMAS = {
    "collect": NativeCollectConfig,
    "train": FineTuneConfig,
    "eval": BenchmarkEvaluationConfig,
}


def capabilities():
    def installed(module):
        return importlib.util.find_spec(module) is not None

    from .synthesis.agent.primitive_registry import primitive_names

    synthesis_primitives = list(primitive_names())

    return {
        "schema_version": 1,
        "versions": versions(),
        "simulation_backends": {
            name: {
                "installed": installed(cfg["package"]),
                "uv_extra": cfg.get("uv_extra"),
            }
            for name, cfg in SUPPORTED_ENGINES.items()
        },
        "synthesis_primitives": synthesis_primitives,
        "training": {
            "lerobot-finetune": {"mode": "checkpoint-finetune", "resume": False}
        },
        "batch_size": 1,
        "benchmark_evaluation": {
            "providers": ["libero"],
            "policy_adapters": ["lerobot"],
        },
        "native_collection": {
            "providers": ["libero"],
            "policy_adapters": ["lerobot"],
            "format": "lerobot",
            "action_target": "applied_action",
        },
        "trainer_adapters": ["lerobot-finetune"],
        "runtime_profiles": discover_profiles(),
        "agent_skills": discover_skills(),
        "scene_validation": {
            "schema": "unisis.validation/v1",
            "generator": "ValidationScenarioAgent",
            "evaluator": "ValidationEngine",
            "supports_scene_cameras": True,
        },
        "scene_catalog": {
            "schema": "unisis.scene_catalog/v1",
            "kinds": ["all", "robots", "objects"],
        },
        "scene_check": {
            "schema": "unisis.scene_check/v1",
            "backends": ["genesis", "mujoco", "newton"],
        },
        "scene_workflow": {
            "schema": "unisis.scene_workflow/v1",
            "backends": ["auto", "api", "agent"],
            "stages": ["build", "respond", "check", "repair", "finalize", "status"],
        },
        "recording": ["lerobot"],
        "visualization": {"provider": "lerobot/rerun", "installed": installed("rerun")},
        "execution": "foreground; use host-managed jobs for asynchronous execution",
        "builtin_unsupported": [
            "real_hardware",
            "native_gpu_batch",
            "online_training",
            "custom_assets",
            "hybrid_training",
        ],
    }


def load_config(kind: str, path: str, overrides: list[str] | None = None):
    try:
        raw = json.loads(sys.stdin.read()) if path == "-" else read_json(path)
        if not isinstance(raw, dict):
            raise ValueError("Configuration root must be a JSON object")
        if overrides:
            raw = apply_config_overrides(raw, overrides)
        config = TypeAdapter(SCHEMAS[kind]).validate_python(raw)
    except WorkflowError:
        raise
    except ValidationError as exc:
        raise WorkflowError(
            "invalid_config",
            "Configuration does not match the command schema",
            stage="config.validate",
            details={
                "kind": kind,
                "path": path,
                "errors": exc.errors(
                    include_input=False, include_context=False, include_url=False
                ),
            },
        ) from exc
    except (ValueError, OSError) as exc:
        raise WorkflowError(
            "invalid_input", str(exc), stage="config.read", details={"path": path}
        ) from exc
    return config


def validate_config(kind, config):
    """Validate concrete configuration without loading a model or simulator."""
    config = TypeAdapter(SCHEMAS[kind]).validate_python(config.model_dump(mode="json"))
    return {
        "valid": True,
        "kind": kind,
        "checked": ["configuration"],
        "unchecked": [
            "dependencies",
            "assets",
            "device",
            "execution",
            "semantic_compatibility",
        ],
        "config": config.model_dump(mode="json"),
    }


class JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise WorkflowError(
            "invalid_input",
            message,
            stage="cli.parse",
            suggested_action=(
                "Run unisis --help or the selected command's --help and correct the arguments."
            ),
        )


def parser():
    root = JsonArgumentParser(
        prog="unisis", description="Simulation workflows; JSON results"
    )
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "capabilities", help="Installed integrations and supported combinations"
    )
    doc = commands.add_parser(
        "doctor", help="Diagnose environments, assets, profiles, LLM, and renderer"
    )
    doc.add_argument("--profile", help="Inspect a single runtime profile")
    doc.add_argument("--llm-profile", help="Select a named ai.profiles entry")
    doc.add_argument(
        "--live-llm",
        action="store_true",
        help="Run a live LLM smoke request against the configured profile",
    )
    primitives = commands.add_parser(
        "primitives", help="Inspect synthesis manipulation primitives and schemas"
    )
    primitives.add_argument("--name", help="Inspect a single primitive by name")
    scene = commands.add_parser(
        "scene",
        help="Validate, catalog, verify, and build unisis.validation/v1 scenes",
    )
    add_scene_subcommands(scene)
    schema = commands.add_parser("schema", help="JSON Schema for configuration")
    schema.add_argument("kind", choices=SCHEMAS)
    validation = commands.add_parser(
        "validate", help="Validate config without starting a simulator"
    )
    validation.add_argument("--kind", choices=SCHEMAS, required=True)
    validation.add_argument("--config", required=True)
    validation.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override dotted config fields before validation",
    )
    validation.add_argument(
        "--preflight",
        action="store_true",
        help="Check runtime profile readiness, dataset provenance, and run-dir availability",
    )
    validation.add_argument("--runtime", help="Runtime profile to verify during preflight")
    validation.add_argument("--run-dir", type=Path, help="Output run-dir to verify during preflight")
    viz = commands.add_parser("viz", help="Reuse LeRobot's local Rerun dataset viewer")
    viz.add_argument("--dataset", type=Path, required=True)
    viz.add_argument("--episode", type=int, default=0)
    viz.add_argument(
        "--out",
        type=Path,
        help="Export .rrd to a new directory instead of opening viewer",
    )
    for name in ("collect", "train", "eval"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--runtime", help="Name of a discovered runtime profile")
        command.add_argument(
            "--set",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="Override dotted config fields before execution",
        )
    run = commands.add_parser("run", help="Inspect, tail events, or request a cooperative stop")
    run.add_argument("operation", choices=("status", "stop", "events"))
    run.add_argument("path", type=Path)
    run.add_argument("--tail", type=int, default=50, help="Number of trailing events to return")
    return root


def execute(args):
    if args.command == "viz":
        from .workflows.visualization import visualize

        return visualize(args.dataset, args.episode, args.out)
    if args.command == "capabilities":
        return capabilities()
    if args.command == "doctor":
        return doctor(
            profile=args.profile,
            llm_profile=args.llm_profile,
            live_llm=args.live_llm,
        )
    if args.command == "primitives":
        return inspect_primitives(name=args.name)
    if args.command == "scene":
        return execute_scene_command(args)
    if args.command == "schema":
        return TypeAdapter(SCHEMAS[args.kind]).json_schema()
    if args.command == "validate":
        config = load_config(args.kind, args.config, args.set)
        if args.preflight:
            return preflight_workflow(
                args.kind,
                config,
                runtime=args.runtime,
                run_dir=args.run_dir,
            )
        return validate_config(args.kind, config)
    if args.command == "run":
        if args.operation == "stop":
            return request_stop(args.path)
        if args.operation == "events":
            return read_run_events(args.path, tail=args.tail)
        return inspect_run(args.path)
    config = load_config(args.command, args.config, getattr(args, "set", None))
    with Run(args.run_dir, args.command, config) as run:
        print(
            json.dumps({"run_id": run.manifest["run_id"], "run_dir": str(run.path)}),
            file=sys.stderr,
        )
        if args.command == "collect":
            from .workflows.collection.native import collect_native

            collect_native(config, run)
        elif args.command == "train":
            from .workflows.training.finetune import train_finetune

            train_finetune(config, run)
        else:
            from .workflows.rollout import run_trials

            run_trials(config, run)
    return run.manifest


def main():
    try:
        args = parser().parse_args()
        if args.command in SCHEMAS and getattr(args, "runtime", None):
            from .workflows.runtimes import launch_run

            overrides = getattr(args, "set", None)
            config = load_config(args.command, args.config, overrides)
            config_payload = (
                config.model_dump(mode="json")
                if (args.config == "-" or overrides)
                else None
            )
            return launch_run(
                args.runtime,
                args.command,
                args.config,
                args.run_dir,
                config_payload=config_payload,
            )
        # Third-party engine banners must not corrupt the CLI's JSON result stream.
        with redirect_stdout(sys.stderr):
            result = execute(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except WorkflowError as exc:
        print(json.dumps({"error": at_stage(exc, "command.execute").as_dict()}))
        return 2
    except (ValidationError, ValueError, OSError, KeyError) as exc:
        print(json.dumps({"error": at_stage(exc, "command.execute").as_dict()}))
        return 2
    except KeyboardInterrupt:
        print(
            json.dumps(
                {
                    "error": WorkflowError(
                        "interrupted", "Run interrupted", stage="command.execute"
                    ).as_dict()
                }
            )
        )
        return 130
    except Exception as exc:
        print(json.dumps({"error": at_stage(exc, "command.execute").as_dict()}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
