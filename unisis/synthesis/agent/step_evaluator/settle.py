from __future__ import annotations

from typing import Any

from unisis.synthesis.agent.evaluator import evaluate_pick_into_basket
from unisis.synthesis.utils import UnisisBaseEnv


def evaluate_settle(
    env: UnisisBaseEnv,
    *,
    source: str,
    basket: str,
    region: str,
) -> dict[str, Any]:
    result = evaluate_pick_into_basket(
        env,
        object_name=source,
        basket_name=basket,
        region=region,
    )
    result["check"] = "final"
    return result
