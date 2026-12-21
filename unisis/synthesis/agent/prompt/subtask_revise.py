"""Subtask-level primitive root-cause revision prompts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from unisis.synthesis.agent.prompt.common import json_block
from unisis.synthesis.agent.runner_types import Subgoal

SYSTEM_SUBTASK_PRIMITIVE_REVISE = """\
Context: A subtask-level controller is diagnosing a failed robot primitive plan.

One primitive failed after its own parameter retries were exhausted. The failure
may be caused by that primitive, or by one earlier primitive that left the robot
or object in a bad state.

Choose exactly ONE primitive to revise.

Constraints:
- Output ONLY JSON, no prose.
- revise_index is zero-based.
- revise_index must be between 0 and failed_index, inclusive.
- Do not choose more than one primitive.
- Do not add, remove, reorder, or switch primitive tools.
- The primitive layer will revise params for the chosen primitive; this decision
  only selects the root-cause primitive.

Output schema:
{
  "revise_index": 0,
  "reason": "Explain why this primitive should be revised.",
  "confidence": "low|medium|high"
}

Decision guidance:
- If the failed primitive's own params are the likely cause, choose failed_index.
- If the failed primitive depends on an earlier grasp, lift, or placement setup,
  choose the earliest earlier primitive whose params plausibly caused the bad
  state.
- Prefer a specific earlier primitive only when the failure evidence supports it.
- If uncertain, choose failed_index.
"""


@dataclass(frozen=True, slots=True)
class SubtaskPrimitiveRevisePrompt:
    system: str
    user: str


def _primitive_brief(primitive: dict[str, Any]) -> dict[str, Any]:
    return {
        "tool": primitive.get("tool"),
        "params": (
            primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
        ),
    }


def _result_brief(result: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "tool": result.get("tool"),
        "ok": result.get("ok"),
        "primitive_index": result.get("primitive_index"),
        "params": result.get("params")
        if isinstance(result.get("params"), dict)
        else {},
    }
    primitive_check = result.get("primitive_check")
    if isinstance(primitive_check, dict):
        out["primitive_check"] = primitive_check
    error = result.get("error")
    if error:
        out["error"] = str(error)
    attempts = result.get("primitive_attempts")
    if isinstance(attempts, list):
        out["primitive_attempt_count"] = len(attempts)
    return out


def build_subtask_primitive_revise_prompt(
    scene: dict[str, Any],
    *,
    subgoal: Subgoal,
    resolved: dict[str, Any],
    failed_index: int,
    failed_check: dict[str, Any],
    plan_primitives: list[dict[str, Any]],
    primitive_results: list[dict[str, Any]],
    verified_primitives: list[dict[str, Any]],
    history: list[dict[str, Any]],
) -> SubtaskPrimitiveRevisePrompt:
    """Build a prompt for selecting one root-cause primitive to revise."""
    del history  # The compact prompt uses current pass evidence only for now.
    candidate_primitives = [
        {
            "index": i,
            **_primitive_brief(primitive),
            "verified": i < len(verified_primitives),
        }
        for i, primitive in enumerate(plan_primitives[: failed_index + 1])
    ]
    executed_results = [
        _result_brief(result) for result in primitive_results[: failed_index + 1]
    ]
    user = "\n".join(
        [
            f"task:{json_block(scene.get('task_text', ''))}",
            f"subgoal:{json_block(subgoal.__dict__)}",
            f"resolved:{json_block(resolved)}",
            f"failed_index:{failed_index}",
            f"failed_check:{json_block(failed_check)}",
            f"candidate_primitives:{json_block(candidate_primitives)}",
            f"primitive_results:{json_block(executed_results)}",
        ]
    )
    return SubtaskPrimitiveRevisePrompt(
        system=SYSTEM_SUBTASK_PRIMITIVE_REVISE,
        user=user,
    )
