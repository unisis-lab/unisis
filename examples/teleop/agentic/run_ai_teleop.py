"""Run local Laya or LLM decisions against a Scene YAML robot."""

from __future__ import annotations

import argparse
from pathlib import Path

from examples.teleop.agentic.ai.runner import AgenticTeleopRunner
from examples.teleop.agentic.scene_loader import load_scene

DEFAULT_SCENE = Path(__file__).resolve().parent / "scenes" / "franka_block.yaml"
DEFAULT_MODEL = "aac6fef/laya-multilingual-mlx"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Use Laya MLX or an LLM for robot teleoperation."
    )
    parser.add_argument("--backend", choices=("laya", "llm"), default="laya")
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
    args = parser.parse_args()

    if args.backend == "llm":
        from examples.teleop.agentic.ai.llm_backend import LLMBackend
        from unisis.utils.llm_config import LLMConfig

        backend = LLMBackend(LLMConfig.from_env())
    else:
        from examples.teleop.agentic.ai.laya_mlx_backend import LayaMLXBackend

        backend = LayaMLXBackend(DEFAULT_MODEL)
    env, adapter = load_scene(args.scene_yaml, robot_name=args.robot)
    try:
        if args.backend == "llm":
            backend.ui_pump = env.pump_interactive_ui
        env.step(200.0)
        runner = AgenticTeleopRunner(
            env,
            adapter,
            backend,
            task=args.task,
            step_ms=args.step_ms,
            trace_path=args.trace,
        )
        runner.run(max_decisions=args.max_decisions)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
