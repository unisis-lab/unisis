from __future__ import annotations

import logging

from unisis.synthesis import UnisisBaseEnv
from unisis.synthesis.api.queries.state_queries import get_object_position

from .common import as_xyz
from .context import PrimitiveEvalContext

logger = logging.getLogger(__name__)


def evaluate_open_gripper(
    env: UnisisBaseEnv,
    *,
    source: str,
    ctx: PrimitiveEvalContext,
) -> dict[str, object]:
    try:
        z = float(as_xyz(get_object_position(env, source))[2])
        ctx.baseline_object_z = z
    except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("open_gripper baseline height lookup skipped for %s: %s", source, exc)
    return {"success": True, "reason": "OK"}
