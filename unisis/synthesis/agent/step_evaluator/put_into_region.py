from __future__ import annotations

from typing import Any

from unisis.synthesis.agent.evaluator import evaluate_pick_into_basket
from unisis.synthesis.utils import UnisisBaseEnv


def evaluate_put_into_region(
    env: UnisisBaseEnv,
    *,
    source: str,
    basket: str,
    params: dict[str, Any],
    default_region: str,
) -> dict[str, Any]:
    step_region = str(params.get("region") or default_region)
    result = evaluate_pick_into_basket(
        env,
        object_name=source,
        basket_name=basket,
        region=step_region,
    )
    result["check"] = "place"
    return result
