"""Per-primitive revise conversation for the execute-and-check retry loop."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from unisis.synthesis.agent.prompts import slim_primitive_check, slim_tunable_params
from unisis.synthesis.agent.serialize import to_json_safe
from unisis.utils.llm_client import parse_json_object

if TYPE_CHECKING:
    from unisis.synthesis.agent.runner import TaskAgentRunner


def _slim_primitive_params(primitive: dict[str, Any]) -> dict[str, Any]:
    tool = str(primitive.get("tool", ""))
    params = (
        primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
    )
    if not params:
        return {}
    slim = slim_tunable_params([primitive])
    if slim:
        return slim
    return dict(params)


def _param_changes(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, Any] | None:
    old_params = before.get("params") if isinstance(before.get("params"), dict) else {}
    new_params = after.get("params") if isinstance(after.get("params"), dict) else {}
    changes: dict[str, Any] = {}
    for key in sorted(set(old_params) | set(new_params)):
        if old_params.get(key) != new_params.get(key):
            changes[key] = new_params.get(key)
    return changes or None


@dataclass
class ReviseTurn:
    attempt: int
    primitive: dict[str, Any]
    result: dict[str, Any]
    primitive_check: dict[str, Any]
    user: str
    assistant_raw: str
    revised_primitive: dict[str, Any] | None = None


@dataclass
class PrimitiveReviseSession:
    """Owns chat + simulation history for one primitive's retry loop."""

    primitive_index: int
    tool: str
    run: int
    system: str
    simulation_attempts: list[dict[str, Any]] = field(default_factory=list)
    turns: list[ReviseTurn] = field(default_factory=list)

    def chat_history(self) -> list[dict[str, str]]:
        history: list[dict[str, str]] = []
        for turn in self.turns:
            history.append({"role": "user", "content": turn.user})
            history.append({"role": "assistant", "content": turn.assistant_raw})
        return history

    def record_simulation(
        self,
        *,
        attempt: int,
        primitive: dict[str, Any],
        result: dict[str, Any],
        primitive_check: dict[str, Any],
    ) -> None:
        self.simulation_attempts.append(
            {
                "attempt": attempt,
                "run": self.run,
                "primitive": copy.deepcopy(primitive),
                "result": copy.deepcopy(result),
                "primitive_check": copy.deepcopy(primitive_check),
            }
        )

    def primitive_attempts(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self.simulation_attempts)

    def attempt_history(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for turn in self.turns:
            metrics = slim_primitive_check(turn.primitive_check)
            if str(turn.primitive_check.get("reason", "") or "") == "EXEC_ERROR":
                error = turn.result.get("error")
                if error:
                    metrics["error"] = str(error)
            entry: dict[str, Any] = {
                "attempt": turn.attempt,
                "params": _slim_primitive_params(turn.primitive),
                "reason": str(turn.primitive_check.get("reason", "") or ""),
                "metrics": metrics,
            }
            if turn.revised_primitive is not None:
                entry["param_changes"] = _param_changes(
                    turn.primitive, turn.revised_primitive
                )
                scene_analysis = str(
                    turn.revised_primitive.get("scene_analysis", "") or ""
                ).strip()
                failure_analysis = str(
                    turn.revised_primitive.get("failure_analysis", "") or ""
                ).strip()
                if scene_analysis:
                    entry["scene_analysis"] = scene_analysis
                if failure_analysis:
                    entry["failure_analysis"] = failure_analysis
            entries.append(entry)
        return entries

    def revise(
        self,
        runner: TaskAgentRunner,
        *,
        user: str,
        attempt: int,
        primitive: dict[str, Any],
        result: dict[str, Any],
        primitive_check: dict[str, Any],
        llm_phase: str = "primitive_revise",
        validate_primitive: Any,
        merge_revised_primitive: Any,
    ) -> dict[str, Any]:
        """One failed simulation round followed by an LLM revise Q&A turn."""
        assistant_raw = runner._call_llm(
            llm_phase,
            self.system,
            user,
            history=self.chat_history(),
        )
        parsed = parse_json_object(assistant_raw)
        revised = validate_primitive(parsed)
        revised = merge_revised_primitive(primitive, revised, primitive_check)
        turn = ReviseTurn(
            attempt=attempt,
            primitive=copy.deepcopy(primitive),
            result=copy.deepcopy(result),
            primitive_check=copy.deepcopy(primitive_check),
            user=user,
            assistant_raw=assistant_raw,
            revised_primitive=copy.deepcopy(revised),
        )
        self.turns.append(turn)
        return revised

    def to_json_safe(self) -> dict[str, Any]:
        return to_json_safe(
            {
                "primitive_index": self.primitive_index,
                "tool": self.tool,
                "run": self.run,
                "system": self.system,
                "simulation_attempts": self.simulation_attempts,
                "turns": [
                    {
                        "attempt": turn.attempt,
                        "primitive": turn.primitive,
                        "result": turn.result,
                        "primitive_check": turn.primitive_check,
                        "user": turn.user,
                        "assistant_raw": turn.assistant_raw,
                        "revised_primitive": turn.revised_primitive,
                    }
                    for turn in self.turns
                ],
            }
        )
