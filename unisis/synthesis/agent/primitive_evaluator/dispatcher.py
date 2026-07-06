from __future__ import annotations

from typing import Any

from unisis.synthesis.utils import UnisisBaseEnv

from .close_gripper import evaluate_close_gripper
from .context import PrimitiveEvalContext
from .grasp_object import evaluate_grasp_object
from .move_relative_pose import evaluate_move_relative_pose
from .open_gripper import evaluate_open_gripper
from .put_into_region import evaluate_put_into_region
from .settle import evaluate_settle


def evaluate_primitive(
    env: UnisisBaseEnv,
    *,
    primitive: dict[str, Any],
    resolved: dict[str, Any],
    ctx: PrimitiveEvalContext,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tool = str(primitive.get("tool", ""))
    params = (
        primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
    )
    source = str(resolved.get("source_object", ""))
    target_object = str(resolved.get("target_container", ""))
    region = str(resolved.get("target_region") or "contain_region")

    if resolved.get("subtask_action") == "set_turn_state":
        if result is not None and not result.get("ok", True):
            return {"success": False, "reason": "EXEC_ERROR"}
        return {"success": True, "reason": "EXECUTION_ONLY_OK"}

    if tool == "open_gripper":
        return evaluate_open_gripper(env, source=source, ctx=ctx)

    if tool == "grasp_object":
        return evaluate_grasp_object(env, source=source, result=result)

    if tool == "close_gripper":
        return evaluate_close_gripper(env, source=source)

    if tool == "move_relative_pose":
        return evaluate_move_relative_pose(env, params=params, ctx=ctx)

    if tool == "put_into_region":
        return evaluate_put_into_region(
            env,
            source=source,
            target_object=target_object,
            params=params,
            default_region=region,
        )

    if tool == "settle":
        return evaluate_settle(
            env, source=source, target_object=target_object, region=region
        )

    return {"success": True, "reason": "NO_CHECK"}
