"""Unified command-line entry point for Unisis."""

import argparse
import importlib.util
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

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

    return {
        "schema_version": 1,
        "versions": versions(),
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
        "recording": ["lerobot"],
        "visualization": {"provider": "lerobot/rerun", "installed": installed("rerun")},
        "execution": "foreground; use host-managed jobs for asynchronous execution",
        "builtin_unsupported": [
            "real_hardware",
            "native_gpu_batch",
            "scene_generation",
            "online_training",
            "custom_assets",
            "hybrid_training",
        ],
    }


def load_config(kind: str, path: str):
    try:
        config = TypeAdapter(SCHEMAS[kind]).validate_python(read_json(path))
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
    schema = commands.add_parser("schema", help="JSON Schema for configuration")
    schema.add_argument("kind", choices=SCHEMAS)
    validation = commands.add_parser(
        "validate", help="Validate config without starting a simulator"
    )
    validation.add_argument("--kind", choices=SCHEMAS, required=True)
    validation.add_argument("--config", required=True)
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
    run = commands.add_parser("run", help="Inspect or request a cooperative stop")
    run.add_argument("operation", choices=("status", "stop"))
    run.add_argument("path", type=Path)
    return root


def execute(args):
    if args.command == "viz":
        from .workflows.visualization import visualize

        return visualize(args.dataset, args.episode, args.out)
    if args.command == "capabilities":
        return capabilities()
    if args.command == "schema":
        return TypeAdapter(SCHEMAS[args.kind]).json_schema()
    if args.command == "validate":
        config = load_config(args.kind, args.config)
        return validate_config(args.kind, config)
    if args.command == "run":
        if args.operation == "stop":
            return request_stop(args.path)
        return inspect_run(args.path)
    config = load_config(args.command, args.config)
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
        if getattr(args, "runtime", None):
            from .workflows.runtimes import launch_run

            load_config(args.command, args.config)
            return launch_run(
                args.runtime,
                args.command,
                args.config,
                args.run_dir,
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
