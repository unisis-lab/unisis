from __future__ import annotations

from typing import Any

from unisis.synthesis.agent.primitive_evaluator.put_into_region import (
    evaluate_put_into_region,
    evaluate_put_on_region,
    infer_placement_from_plan,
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
    del subgoal, primitive_results
    region = str(resolved.get("target_region") or "contain_region")
    placement_relation, placement_params = infer_placement_from_plan(plan_primitives)
    params = dict(placement_params)
    if "region" not in params and region:
        params["region"] = region
    if placement_relation == "on":
        return evaluate_put_on_region(
            env,
            source=str(resolved["source_object"]),
            target_object=str(resolved["target_container"]),
            params=params,
            default_region=region,
        )
    return evaluate_put_into_region(
        env,
        source=str(resolved["source_object"]),
        target_object=str(resolved["target_container"]),
        params=params,
        default_region=region,
    )
