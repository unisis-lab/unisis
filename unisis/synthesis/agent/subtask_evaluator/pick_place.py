from __future__ import annotations

from typing import Any

import numpy as np

from unisis.synthesis.agent.primitive_evaluator.put_into_region import (
    _placement_kwargs_from_primitive_params,
    _resolve_placement_region,
    infer_placement_from_plan,
)
from unisis.synthesis.agent.runner_types import Subgoal
from unisis.synthesis.utils import UnisisBaseEnv

from .goal_point import build_goal_point_region
from .region_check import check_object_in_region
from .support_surface import resolve_support_surface_region


def _parse_xyz(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    try:
        values = np.asarray(raw, dtype=np.float64).reshape(-1)[:3]
    except (TypeError, ValueError):
        return None
    if values.shape != (3,):
        return None
    return [float(x) for x in values]


def _effective_region(
    resolved: dict[str, Any],
    placement_params: dict[str, Any],
) -> str | None:
    for raw in (placement_params.get("region"), resolved.get("target_region")):
        if raw is None:
            continue
        name = str(raw).strip()
        if name:
            return name
    return None


def _region_unavailable_result(
    *,
    source: str,
    target: str,
    relation: str,
    region: str | None,
    reason: str,
) -> dict[str, Any]:
    return {
        "success": False,
        "reason": reason,
        "object_name": source,
        "target_object_name": target,
        "region": region,
        "relation": relation,
        "check_method": "subtask_region",
    }


def evaluate_pick_place_subtask(
    env: UnisisBaseEnv,
    *,
    subgoal: Subgoal,
    resolved: dict[str, Any],
    plan_primitives: list[dict[str, Any]],
    primitive_results: list[dict[str, Any]],
) -> dict[str, Any]:
    del subgoal, primitive_results
    placement_relation, placement_params = infer_placement_from_plan(plan_primitives)
    source = str(resolved["source_object"])
    target = str(resolved["target_container"])
    region = _effective_region(resolved, placement_params)

    if placement_relation == "on" and region is None:
        if _parse_xyz(resolved.get("goal_point")) is not None:
            region_info = build_goal_point_region(resolved)
            if region_info is None:
                return _region_unavailable_result(
                    source=source,
                    target=target,
                    relation="on",
                    region=None,
                    reason="GOAL_POINT_UNAVAILABLE",
                )
            return check_object_in_region(
                env,
                source=source,
                target_object=target,
                region_info=region_info,
                relation="on",
                region=None,
            )

        region_info = resolve_support_surface_region(env, target)
        if region_info is None:
            return _region_unavailable_result(
                source=source,
                target=target,
                relation="on",
                region=None,
                reason="SUPPORT_SURFACE_UNAVAILABLE",
            )
        return check_object_in_region(
            env,
            source=source,
            target_object=target,
            region_info=region_info,
            relation="on",
            region=None,
        )

    region_info = _resolve_placement_region(
        env,
        object_name=source,
        target_object=target,
        region=region,
        relation=placement_relation,
        placement_kwargs=_placement_kwargs_from_primitive_params(placement_params),
    )
    if region_info is None:
        return _region_unavailable_result(
            source=source,
            target=target,
            relation=placement_relation,
            region=region,
            reason="REGION_UNAVAILABLE",
        )

    enriched = dict(region_info)
    enriched["check_method"] = "subtask_placement_region"
    return check_object_in_region(
        env,
        source=source,
        target_object=target,
        region_info=enriched,
        relation=placement_relation,
        region=region,
    )
