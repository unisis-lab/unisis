"""Task layer: decompose natural-language tasks into ordered subgoals."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from unisis.synthesis.agent import agent_log
from unisis.synthesis.agent.prompts import build_task_decompose_prompt
from unisis.synthesis.agent.runner_types import Subgoal, TaskPlan

if TYPE_CHECKING:
    from unisis.synthesis.agent.runner import TaskAgentRunner

_SUPPORTED_TASK_ACTIONS = {
    "pick_place",
    "set_turn_state",
    "open",
    "close",
    "unsupported",
}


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


class TaskLayer:
    def __init__(self, runner: TaskAgentRunner) -> None:
        self._runner = runner

    def decompose(
        self,
        scene: dict[str, Any],
    ) -> TaskPlan:
        """NL task -> ordered subgoals without primitive-level params."""
        prompt = build_task_decompose_prompt(scene)
        raw = self._runner._llm_json(
            "decompose_task",
            prompt.system,
            prompt.user,
        )
        task_summary = str(raw.get("task_summary") or scene.get("task_text") or "")
        raw_subgoals = raw.get("subgoals")
        if not isinstance(raw_subgoals, list) or not raw_subgoals:
            raise ValueError(f"LLM decompose_task missing subgoals: {raw}")

        subgoals = [
            self._normalize_subgoal(item, index=i)
            for i, item in enumerate(raw_subgoals, start=1)
        ]
        if self._runner.verbose:
            agent_log.log_info(
                "Task decomposed: " + ", ".join(f"{s.id}:{s.action}" for s in subgoals),
                scope="Task",
            )
        return TaskPlan(task_summary=task_summary, subgoals=subgoals)

    def _normalize_subgoal(self, raw: Any, *, index: int) -> Subgoal:
        if not isinstance(raw, dict):
            raise ValueError(f"subgoals[{index - 1}] must be an object: {raw!r}")
        action = str(raw.get("action") or "unsupported").strip()
        if action not in _SUPPORTED_TASK_ACTIONS:
            action = "unsupported"
        resolved = raw.get("resolved") if isinstance(raw.get("resolved"), dict) else {}
        args = raw.get("args") if isinstance(raw.get("args"), dict) else {}
        depends_on_raw = (
            raw.get("depends_on") if isinstance(raw.get("depends_on"), list) else []
        )
        subgoal_id = str(raw.get("id") or f"subtask_{index}")
        instruction = str(raw.get("instruction") or subgoal_id)

        if action == "pick_place":
            for key in ("source_object", "target_container"):
                if key not in resolved:
                    raise ValueError(
                        f"pick_place subgoal {subgoal_id!r} missing {key!r}: {raw}"
                    )
            normalized = {
                "source_object": str(resolved["source_object"]),
                "target_container": str(resolved["target_container"]),
                "target_region": str(resolved.get("target_region") or "").strip(),
            }
            goal_point = _parse_xyz(resolved.get("goal_point"))
            if goal_point is not None:
                normalized["goal_point"] = goal_point
                normalized["target_region"] = ""
                goal_half_size = _parse_xyz(resolved.get("goal_half_size"))
                if goal_half_size is not None:
                    normalized["goal_half_size"] = goal_half_size
            resolved = normalized
        elif action == "set_turn_state":
            if "target_object" not in resolved:
                raise ValueError(
                    f"set_turn_state subgoal {subgoal_id!r} missing "
                    f"'target_object': {raw}"
                )
            desired_state = str(resolved.get("desired_state") or "").strip().lower()
            if desired_state not in {"on", "off"}:
                raise ValueError(
                    f"set_turn_state subgoal {subgoal_id!r} must set "
                    f"desired_state to 'on' or 'off': {raw}"
                )
            resolved = {
                "target_object": str(resolved["target_object"]),
                "target_link": str(resolved.get("target_link") or "button"),
                "desired_state": desired_state,
            }
        return Subgoal(
            id=subgoal_id,
            instruction=instruction,
            action=action,
            args={str(k): str(v) for k, v in args.items()},
            resolved=dict(resolved),
            primitives=None,
            depends_on=[str(item) for item in depends_on_raw],
        )

    def revise_task(
        self,
        scene: dict[str, Any],
        resolved: dict[str, Any],
        *,
        primitives: list[dict[str, Any]],
        verified_primitives: list[dict[str, Any]],
        final_check: dict[str, Any],
    ) -> list[dict[str, Any]]:
        del scene, resolved, primitives, verified_primitives, final_check
        raise NotImplementedError(
            "Task-level revision is not implemented yet. "
            "Primitive-level parameter revision is handled by "
            "PrimitiveLayer.revise_params()."
        )
