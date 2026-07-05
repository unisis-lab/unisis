from __future__ import annotations

from typing import Any

from unisis.synthesis.agent.primitive_evaluator.put_into_region import (
    evaluate_put_into_region,
)
from unisis.synthesis.agent.runner_types import Subgoal
from unisis.synthesis.utils import UnisisBaseEnv


def evaluate_pick_place_subtask(
    env: UnisisBaseEnv,
    *,
    subgoal: Subgoal,
    resolved: dict[str, Any],
    plan_primitives: list[dict[str, Any]],
    primitive_results: list[dict[str, Any]],
) -> dict[str, Any]:
    del subgoal, plan_primitives, primitive_results
    region = str(resolved.get("target_region") or "contain_region")
    return evaluate_put_into_region(
        env,
        source=str(resolved["source_object"]),
        target_object=str(resolved["target_container"]),
        params={"region": region},
        default_region=region,
    )
