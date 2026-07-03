from __future__ import annotations

from unisis.synthesis.utils import UnisisBaseEnv
from unisis.synthesis.utils.api.queries.state_queries import get_object_position

from .common import as_xyz
from .context import PrimitiveEvalContext


def evaluate_open_gripper(
    env: UnisisBaseEnv,
    *,
    source: str,
    ctx: PrimitiveEvalContext,
) -> dict[str, object]:
    try:
        z = float(as_xyz(get_object_position(env, source))[2])
        ctx.baseline_object_z = z
    except Exception:
        pass
    return {"success": True, "reason": "OK", "check": "open_gripper"}
