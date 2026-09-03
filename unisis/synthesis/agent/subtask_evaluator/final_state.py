"""Reusable final-state evaluation for a complete Agent task."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from unisis.synthesis.agent.runner_types import Subgoal
from unisis.synthesis.utils import UnisisBaseEnv

from .dispatcher import evaluate_subtask


def _normalize_subgoal(raw: Subgoal | Mapping[str, Any], index: int) -> Subgoal:
    if isinstance(raw, Subgoal):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"Subtask {index} must be a mapping or Subgoal.")

    resolved = raw.get("resolved") or {}
    primitives = raw.get("primitives") or []
    depends_on = raw.get("depends_on") or []
    if not isinstance(resolved, dict):
        raise ValueError(f"Subtask {index}.resolved must be an object.")
    if not isinstance(primitives, list):
        raise ValueError(f"Subtask {index}.primitives must be a list.")
    if not isinstance(depends_on, list):
        raise ValueError(f"Subtask {index}.depends_on must be a list.")
    return Subgoal(
        id=str(raw.get("id") or f"subtask_{index}"),
        instruction=str(raw.get("instruction") or ""),
        action=str(raw.get("action") or ""),
        resolved=resolved,
        primitives=primitives,
        depends_on=[str(value) for value in depends_on],
    )


def evaluate_final_subtasks(
    env: UnisisBaseEnv,
    *,
    subtasks: Sequence[Subgoal | Mapping[str, Any]],
    primitive_results: Sequence[dict[str, Any]] | None = None,
    settle_steps: int = 0,
) -> dict[str, Any]:
    """Evaluate every Agent subtask against the task's final simulator state.

    This performs no primitive checks and does not invoke any task-level or
    LIBERO goal checker. Primitive results are optional because current
    final-state evaluators only need the simulator state and the frozen plan.
    """
    normalized = [
        _normalize_subgoal(subtask, index)
        for index, subtask in enumerate(subtasks, start=1)
    ]
    if not normalized:
        raise ValueError("At least one subtask is required for final-state checking.")

    primitive_count = sum(len(subtask.primitives or []) for subtask in normalized)
    if primitive_results is not None and len(primitive_results) != primitive_count:
        raise ValueError(
            "primitive_results count does not match the subtask plans: "
            f"{len(primitive_results)} != {primitive_count}."
        )

    final_settle_steps = max(0, int(settle_steps))
    if final_settle_steps:
        env.step(final_settle_steps)
    results: list[dict[str, Any]] = []
    result_offset = 0
    for index, subtask in enumerate(normalized, start=1):
        primitives = subtask.primitives or []
        next_offset = result_offset + len(primitives)
        subtask_primitive_results = (
            []
            if primitive_results is None
            else list(primitive_results[result_offset:next_offset])
        )
        result_offset = next_offset
        evaluation = evaluate_subtask(
            env,
            subgoal=subtask,
            resolved=subtask.resolved,
            plan_primitives=primitives,
            primitive_results=subtask_primitive_results,
        )
        results.append(
            {
                "index": index,
                "id": subtask.id,
                "instruction": subtask.instruction,
                "action": subtask.action,
                "success": bool(evaluation.get("success")),
                "evaluation": evaluation,
            }
        )

    passed = sum(1 for result in results if result["success"])
    return {
        "success": passed == len(results),
        "passed": passed,
        "total": len(results),
        "subtasks": results,
    }
