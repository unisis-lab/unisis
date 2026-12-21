"""Plug a custom DecisionBackend into Unisis's shared teleop runner and evaluator.

Demonstrates `unisis.teleop.contracts.DecisionBackend` offline without external
LLM/HTTP services, running the exact same `AgenticTeleopRunner` and frozen
`task_suite.evaluate_trace` acceptance criteria used for remote models.

Usage:
    uv run python -m examples.teleop.agentic.custom_decision_backend --task object_relative
    uv run python -m examples.teleop.agentic.custom_decision_backend --task xyz_stages
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from examples.teleop.agentic.task_suite import INITIAL_TCP, TASKS, evaluate_trace
from unisis.teleop.contracts import Decision, DecisionRequest

DEFAULT_SCENE = Path(__file__).resolve().parent / "scenes" / "franka_block.yaml"
DEFAULT_OUTPUT_DIR = Path("outputs/agentic/custom-backend")
_TASKS_BY_NAME = {task.name: task for task in TASKS}


class RuleDecisionBackend:
    """Minimal stateful DecisionBackend satisfying all frozen tasks in task_suite."""

    def __init__(self, task_name: str) -> None:
        if task_name not in _TASKS_BY_NAME:
            raise ValueError(f"Unknown task {task_name!r}; expected one of {sorted(_TASKS_BY_NAME)}")
        self.task_name = task_name
        self._phase = 0

    def metadata(self) -> dict[str, Any]:
        return {"type": "RuleDecisionBackend", "task_name": self.task_name}

    def _choice(self, request: DecisionRequest, action_id: str, reason: str) -> Decision:
        if action_id not in request.actions:
            raise ValueError(f"Action {action_id!r} missing from request.actions")
        probs = {k: (1.0 if k == action_id else 0.0) for k in request.actions}
        return Decision(action_id=action_id, probabilities=probs, confidence=1.0, reason=reason)

    def decide(self, request: DecisionRequest) -> Decision:
        obs = request.observation
        x, y, z = obs.tcp_position
        opening = float(obs.gripper_opening_m or 0.0)
        blocks = [obj for obj in obs.objects if obj.name == "wood_block"]
        block_pos = blocks[0].position if blocks else (0.5, 0.0, 0.025)

        if self.task_name == "object_relative":
            tx = block_pos[0] - 0.020
            ty = block_pos[1] + 0.015
            if self._phase == 0:
                if abs(x - tx) <= 0.003 and abs(y - ty) <= 0.003:
                    self._phase = 1
                elif x < tx - 0.003:
                    return self._choice(request, "forward", "align +X toward object offset")
                elif x > tx + 0.003:
                    return self._choice(request, "back", "align -X toward object offset")
                elif y < ty - 0.003:
                    return self._choice(request, "left", "align +Y toward object offset")
                else:
                    return self._choice(request, "right", "align -Y toward object offset")
            return self._choice(request, "hold", "object-relative alignment achieved")

        if self.task_name == "xyz_stages":
            if self._phase == 0:
                if x >= 0.466:
                    self._phase = 1
                else:
                    return self._choice(request, "forward", "stage 1: reach X >= 0.466")
            if self._phase == 1:
                if y >= 0.015:
                    self._phase = 2
                else:
                    return self._choice(request, "left", "stage 2: reach Y >= 0.015")
            if self._phase == 2:
                if z >= 0.270:
                    self._phase = 3
                else:
                    return self._choice(request, "up", "stage 3: reach Z >= 0.270")
            return self._choice(request, "hold", "all XYZ stages complete")

        if self.task_name == "negative_yz":
            if self._phase == 0:
                if y <= -0.015:
                    self._phase = 1
                else:
                    return self._choice(request, "right", "stage 1: reach Y <= -0.015")
            if self._phase == 1:
                if z <= 0.240:
                    self._phase = 2
                else:
                    return self._choice(request, "down", "stage 2: reach Z <= 0.240")
            return self._choice(request, "hold", "negative YZ stages complete")

        if self.task_name == "close_move_open":
            if self._phase == 0:
                if opening <= 0.010:
                    self._phase = 1
                else:
                    return self._choice(request, "close", "stage 1: close gripper <= 0.010")
            if self._phase == 1:
                if y <= -0.015:
                    self._phase = 2
                else:
                    return self._choice(request, "right", "stage 2: move -Y <= -0.015")
            if self._phase == 2:
                if opening >= 0.070:
                    self._phase = 3
                else:
                    return self._choice(request, "open", "stage 3: open gripper >= 0.070")
            return self._choice(request, "hold", "close-move-open complete")

        # out_and_back
        if self._phase == 0:
            if x >= 0.466:
                self._phase = 1
            else:
                return self._choice(request, "forward", "stage 1: move +X >= 0.466")
        if self._phase == 1:
            if abs(x - INITIAL_TCP[0]) <= 0.003:
                self._phase = 2
            else:
                return self._choice(request, "back", "stage 2: return -X to initial band")
        return self._choice(request, "hold", "out-and-back complete")


def run(args: argparse.Namespace) -> dict[str, Any]:
    from examples.teleop.agentic.ai.runner import AgenticTeleopRunner
    from examples.teleop.agentic.scene_loader import load_scene

    task_spec = _TASKS_BY_NAME[args.task]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{args.task}-trace.jsonl"
    if trace_path.exists():
        trace_path.unlink()

    env, adapter = load_scene(args.scene_yaml, show_viewer=bool(args.vis))
    try:
        env.step(200.0)
        backend = RuleDecisionBackend(args.task)
        runner = AgenticTeleopRunner(
            env,
            adapter,
            backend,
            task=task_spec.prompt,
            step_ms=args.step_ms,
            trace_path=trace_path,
            headless=not args.vis,
        )
        run_result = runner.run(max_decisions=task_spec.max_decisions)
    finally:
        env.close()

    records = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    evaluation = evaluate_trace(task_spec, records)
    report = {
        "task": args.task,
        "run_status": run_result.status,
        "decisions": run_result.decisions,
        "trace_path": str(trace_path),
        **evaluation,
    }
    report_path = out_dir / f"{args.task}-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=tuple(_TASKS_BY_NAME.keys()),
        default="object_relative",
    )
    parser.add_argument("--scene-yaml", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--step-ms", type=float, default=100.0)
    parser.add_argument("-v", "--vis", action="store_true", help="Show the native viewer")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run(args)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report.get("pass") else 1)


if __name__ == "__main__":
    main()
