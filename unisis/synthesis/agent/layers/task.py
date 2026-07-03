"""Task layer: decompose natural-language tasks into ordered subgoals."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from unisis.synthesis.agent.runner_types import Subgoal, SubtaskPlan

if TYPE_CHECKING:
    from unisis.synthesis.agent.runner import TaskAgentRunner


class TaskLayer:
    def __init__(self, runner: TaskAgentRunner) -> None:
        self._runner = runner

    def decompose(
        self,
        scene: dict[str, Any],
    ) -> tuple[list[Subgoal], SubtaskPlan]:
        """NL task → ordered subgoals.

        Current stub: one pick-place subgoal from the combined resolve+plan LLM call.
        Future: multiple subgoals (e.g. turn_on then place_on).
        """
        resolved, plan = self._runner.subtask_layer.resolve_and_plan_combined(scene)
        subgoal = Subgoal(
            action="pick_place",
            args={},
            resolved=resolved,
            primitives=plan.primitives,
        )
        return [subgoal], plan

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
