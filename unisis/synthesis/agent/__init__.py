"""LLM-driven task agent: plan atomic primitives and retry in simulation."""

from __future__ import annotations

from typing import Any

__all__ = [
    "TaskAgentRunner",
    "TaskAgentResult",
    "evaluate_final_subtasks",
    "write_experiment_report",
    "write_primitive_script",
    "write_revise_stats_json",
]


def __getattr__(name: str) -> Any:
    if name == "TaskAgentRunner":
        from unisis.synthesis.agent.runner import TaskAgentRunner

        return TaskAgentRunner
    if name == "TaskAgentResult":
        from unisis.synthesis.agent.runner_types import TaskAgentResult

        return TaskAgentResult
    if name == "evaluate_final_subtasks":
        from unisis.synthesis.agent.subtask_evaluator import evaluate_final_subtasks

        return evaluate_final_subtasks
    if name == "write_experiment_report":
        from unisis.synthesis.agent.report import write_experiment_report

        return write_experiment_report
    if name == "write_primitive_script":
        from unisis.synthesis.agent.script import write_primitive_script

        return write_primitive_script
    if name == "write_revise_stats_json":
        from unisis.synthesis.agent.revise_stats import write_revise_stats_json

        return write_revise_stats_json
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
