"""Run local or remote decisions against a Scene YAML robot."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path

DEFAULT_SCENE = Path(__file__).resolve().parent / "scenes" / "franka_block.yaml"
DEFAULT_MODEL = "aac6fef/laya-multilingual-mlx"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Use local, HTTP, or combined planner/selector models for robot teleoperation."
    )
    parser.add_argument(
        "--backend", choices=("laya", "llm", "decision", "combined"), default="laya"
    )
    parser.add_argument(
        "--llm-profile",
        "--profile",
        dest="llm_profile",
        help="Named LLM configuration profile (requires --backend llm or combined).",
    )
    parser.add_argument(
        "--decision-endpoint",
        help="Decision service endpoint override (requires --backend decision or combined).",
    )
    parser.add_argument(
        "--plan-interval",
        type=int,
        help="Replan after this many selections (combined only; default: 4).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run bounded decisions without the Genesis viewer.",
    )
    parser.add_argument("--task", required=True, help="Goal for the action selector.")
    parser.add_argument("--scene-yaml", type=Path, default=DEFAULT_SCENE)
    parser.add_argument(
        "--robot", help="Robot id/name when the scene has multiple robots."
    )
    parser.add_argument("--max-decisions", type=int, default=100)
    parser.add_argument("--step-ms", type=float, default=100.0)
    parser.add_argument(
        "--trace", type=Path, help="Optional JSONL decision trace path."
    )
    args = parser.parse_args(argv)
    if args.llm_profile is not None and args.backend not in ("llm", "combined"):
        parser.error("--llm-profile requires --backend llm or combined")
    if args.decision_endpoint is not None and args.backend not in (
        "decision",
        "combined",
    ):
        parser.error("--decision-endpoint requires --backend decision or combined")
    if args.plan_interval is not None:
        if args.backend != "combined":
            parser.error("--plan-interval requires --backend combined")
        if args.plan_interval <= 0:
            parser.error("--plan-interval must be a positive integer")
    if args.max_decisions <= 0:
        parser.error("--max-decisions must be positive")
    if not math.isfinite(args.step_ms) or args.step_ms <= 0:
        parser.error("--step-ms must be finite and positive")

    # Keep --help usable without importing or initializing simulation/model runtimes.
    from examples.teleop.agentic.ai.runner import AgenticTeleopRunner
    from examples.teleop.agentic.scene_loader import load_scene

    env = None
    backend = None
    try:
        if args.backend == "llm":
            from examples.teleop.agentic.ai.llm_backend import LLMBackend
            from unisis.utils.llm_config import LLMConfig

            backend = LLMBackend(LLMConfig.from_env(profile=args.llm_profile))
        elif args.backend in ("decision", "combined"):
            from examples.teleop.agentic.ai.decision_http_backend import (
                DecisionHTTPBackend,
            )

            if args.backend == "combined":
                from examples.teleop.agentic.ai.hierarchical_backend import (
                    HierarchicalDecisionBackend,
                )
                from unisis.utils.llm_config import LLMConfig

                planner_config = LLMConfig.from_env(profile=args.llm_profile)
            backend = DecisionHTTPBackend.from_env(endpoint=args.decision_endpoint)
            if args.backend == "combined":
                # Until construction succeeds, backend still owns the selector
                # so the finally block closes it on an initialization failure.
                backend = HierarchicalDecisionBackend(
                    planner_config,
                    backend,
                    plan_interval=4
                    if args.plan_interval is None
                    else args.plan_interval,
                )
        else:
            from examples.teleop.agentic.ai.laya_mlx_backend import LayaMLXBackend

            backend = LayaMLXBackend(DEFAULT_MODEL)
        env, adapter = load_scene(
            args.scene_yaml,
            robot_name=args.robot,
            show_viewer=not args.headless,
        )
        if args.backend in ("llm", "decision", "combined") and not args.headless:
            backend.ui_pump = env.pump_interactive_ui
        env.step(200.0)
        runner = AgenticTeleopRunner(
            env,
            adapter,
            backend,
            task=args.task,
            step_ms=args.step_ms,
            trace_path=args.trace,
            headless=args.headless,
        )
        result = runner.run(max_decisions=args.max_decisions)
        return result.exit_code
    except KeyboardInterrupt:
        return 130
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            close_backend = getattr(backend, "close", None)
            if callable(close_backend):
                close_backend()


if __name__ == "__main__":
    raise SystemExit(main())
