"""Plan a current subtask, then select one action through a separate backend."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from unisis.teleop.contracts import (
    Decision,
    DecisionBackend,
    DecisionRequest,
    decision_state,
)
from unisis.utils.llm_client import chat_completion_raw, parse_json_object
from unisis.utils.llm_config import LLMConfig

_MAX_PLAN_TEXT = 512
_SYSTEM = """Plan the current short subtask for a robot action selector.
Use the original task, measured observation, allowed actions, and previous_feedback.
Return only JSON with exactly two nonempty string fields: subtask and reason.
Keep subtask at most 512 characters and reason brief, at most 200 characters.
Decompose the goal: identify the first stage not yet satisfied by measured state,
respecting the original stage order. Output ONLY that one current stage.
Do not copy the complete goal, repeat already satisfied stages, or list future
stages. Once every goal condition is satisfied, output only hold and observe.
Preserve the current stage's exact numeric thresholds and all global constraints
(such as keeping fingers open). Include a measured stop/hold condition for this
stage so the selector stops at its threshold until the next planning update.
Do not invent looser thresholds. Do not select an action or return done.
The selector can use only the supplied actions, whose units and world axes are
fixed. It cannot rotate the gripper unless the allowed actions explicitly permit it.
Use observation.tcp_position for gripper alignment: this is the measured world
grasp center, and its tool offset has already been applied. The hand/IK link origin
in observation.end_effector_position is diagnostic, not a second grasp center.
object_offsets_from_tcp_xyz_m is object reference position minus current TCP.
Object reference positions are not known surfaces or guaranteed grasp points.
An accepted action or a close command does not prove grasping or task completion.
If the goal appears satisfied or no allowed action can advance it, describe a
hold-and-observe subtask. This is not a success assertion or a termination signal.
"""


def _public_url(value: str) -> str:
    url = urlsplit(value)
    return urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))


class HierarchicalDecisionBackend:
    """A stateless chat planner above a stateful sequence of selector calls.

    A valid plan is retained if its selector request fails, but that failed call
    does not advance the replanning interval. Invalid plans never replace a
    prior valid plan, and errors always propagate without a fallback action.
    A changed task clears the plan and counters before the next planning call.
    No model-generated text is interpreted as task success.
    """

    def __init__(
        self,
        planner_config: LLMConfig,
        selector: DecisionBackend,
        *,
        plan_interval: int = 4,
        ui_pump: Callable[[], None] | None = None,
    ) -> None:
        if type(plan_interval) is not int or plan_interval <= 0:
            raise ValueError("plan_interval must be a positive integer.")
        # Each planning attempt must be a single request, even when a generic
        # configuration would otherwise inherit the OpenAI SDK retry default.
        self.planner_config = replace(planner_config, max_retries=0)
        self.selector = selector
        self.plan_interval = plan_interval
        self.current_subtask: str | None = None
        self.plan_index = 0
        self._plan_reason: str | None = None
        self._task: str | None = None
        self._decisions_since_plan = 0
        self.ui_pump = ui_pump

    @property
    def ui_pump(self) -> Callable[[], None] | None:
        return self._ui_pump

    @ui_pump.setter
    def ui_pump(self, callback: Callable[[], None] | None) -> None:
        self._ui_pump = callback
        if hasattr(self.selector, "ui_pump"):
            self.selector.ui_pump = callback

    def metadata(self) -> dict[str, Any]:
        """Expose requested planner and live selector identities without secrets."""
        selector: dict[str, str] = {"type": type(self.selector).__name__}
        metadata = getattr(self.selector, "metadata", None)
        if callable(metadata):
            public = metadata()
            if isinstance(public, Mapping):
                for key in ("type", "model", "base_url", "profile"):
                    value = public.get(key)
                    if isinstance(value, str):
                        selector[key] = (
                            _public_url(value) if key == "base_url" else value
                        )
        return {
            "type": "hierarchical",
            "planner": {
                "type": "openai_chat_completions",
                "model": self.planner_config.model,
                "base_url": _public_url(self.planner_config.base_url),
            },
            "selector": selector,
            "current_subtask": self.current_subtask,
            "plan_index": self.plan_index,
        }

    def _plan(self, request: DecisionRequest) -> None:
        # Current measured state is sufficient; retaining synthetic chat history
        # would hide extra planner inputs and leak context across changed tasks.
        raw = chat_completion_raw(
            config=self.planner_config,
            system=_SYSTEM,
            user=json.dumps(
                decision_state(request), ensure_ascii=False, allow_nan=False
            ),
            ui_pump=self.ui_pump,
        )
        plan = parse_json_object(raw)
        if set(plan) != {"subtask", "reason"}:
            raise ValueError("Planner must return exactly subtask and reason.")
        for name in ("subtask", "reason"):
            value = plan[name]
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value.strip()) > _MAX_PLAN_TEXT
            ):
                raise ValueError(
                    f"Planner {name} must be a nonempty string of at most {_MAX_PLAN_TEXT} characters."
                )
        # Commit only a fully validated plan. If validation or HTTP fails, the
        # caller receives the error and the action selector is never invoked.
        self.current_subtask = plan["subtask"].strip()
        self._plan_reason = plan["reason"].strip()
        self.plan_index += 1
        self._decisions_since_plan = 0

    def decide(self, request: DecisionRequest) -> Decision:
        task = request.task.strip()
        if not task:
            raise ValueError("Task must not be empty.")
        if not request.actions:
            raise ValueError("A decision request needs at least one action.")
        if task != self._task:
            self._task = task
            self.current_subtask = None
            self._plan_reason = None
            self.plan_index = 0
            self._decisions_since_plan = 0
        rejected = (
            request.previous_feedback is not None
            and not request.previous_feedback.accepted
        )
        if (
            self.current_subtask is None
            or self._decisions_since_plan >= self.plan_interval
            or rejected
        ):
            self._plan(request)

        selected = self.selector.decide(
            replace(
                request,
                task=f"Original goal: {request.task}\nCurrent subtask: {self.current_subtask}",
            )
        )
        if (
            not isinstance(selected, Decision)
            or selected.action_id not in request.actions
        ):
            raise ValueError("Selector must return a Decision with an allowed action.")
        self._decisions_since_plan += 1
        reason = f"Planner: {self._plan_reason}"
        if selected.reason:
            reason += f"\nSelector: {selected.reason}"
        return replace(selected, reason=reason)

    def close(self) -> None:
        close = getattr(self.selector, "close", None)
        if callable(close):
            close()
