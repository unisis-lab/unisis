from __future__ import annotations

from typing import Any

from unisis.synthesis.utils import UnisisBaseEnv

from .put_into_region import (
    evaluate_put_into_region,
    evaluate_put_on_region,
)


def evaluate_settle(
    env: UnisisBaseEnv,
    *,
    source: str,
    target_object: str,
    region: str,
    placement_relation: str = "in",
    placement_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    params = dict(placement_params or {})
    if "region" not in params and region:
        params["region"] = region
    if placement_relation == "on":
        return evaluate_put_on_region(
            env,
            source=source,
            target_object=target_object,
            params=params,
            default_region=region,
        )
    return evaluate_put_into_region(
        env,
        source=source,
        target_object=target_object,
        params=params,
        default_region=region,
    )
