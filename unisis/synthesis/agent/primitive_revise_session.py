"""Per-primitive revise conversation for the execute-and-check retry loop."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from unisis.synthesis.agent.serialize import to_json_safe
from unisis.utils.llm_client import parse_json_object

if TYPE_CHECKING:
    from unisis.synthesis.agent.runner import TaskAgentRunner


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
        runner._record_revise_event(
            subtask_retry=self.run,
            primitive_index=self.primitive_index,
            tool=self.tool,
            attempt=attempt,
            primitive_check=primitive_check,
            revised_primitive=revised,
        )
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
