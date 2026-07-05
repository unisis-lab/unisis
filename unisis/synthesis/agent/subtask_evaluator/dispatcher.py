from __future__ import annotations

from typing import Any

from unisis.synthesis.agent.runner_types import Subgoal
from unisis.synthesis.utils import UnisisBaseEnv

from .pick_place import evaluate_pick_place_subtask


def evaluate_subtask(
    env: UnisisBaseEnv,
    *,
    subgoal: Subgoal,
    resolved: dict[str, Any],
    plan_primitives: list[dict[str, Any]],
    primitive_results: list[dict[str, Any]],
) -> dict[str, Any]:
    action = str(subgoal.action)

    if action == "pick_place":
        return evaluate_pick_place_subtask(
            env,
            subgoal=subgoal,
            resolved=resolved,
            plan_primitives=plan_primitives,
            primitive_results=primitive_results,
        )

    return {
        "success": False,
        "reason": "UNKNOWN_SUBTASK_ACTION",
        "action": action,
    }
