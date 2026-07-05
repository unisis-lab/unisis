from __future__ import annotations

from typing import Any

from unisis.synthesis.utils import UnisisBaseEnv

from .put_into_region import evaluate_put_into_region


def evaluate_settle(
    env: UnisisBaseEnv,
    *,
    source: str,
    target_object: str,
    region: str,
) -> dict[str, Any]:
    return evaluate_put_into_region(
        env,
        source=source,
        target_object=target_object,
        params={"region": region},
        default_region=region,
    )
