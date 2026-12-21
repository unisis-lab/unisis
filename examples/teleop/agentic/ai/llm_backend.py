"""Choose fixed teleop actions with an OpenAI-compatible chat model."""

from __future__ import annotations

import json
from collections.abc import Callable
from urllib.parse import urlsplit, urlunsplit

from unisis.teleop.contracts import (
    Decision,
    DecisionRequest,
    decision_state,
)
from unisis.utils.llm_client import chat_completion_raw, parse_json_object
from unisis.utils.llm_config import LLMConfig

_SYSTEM = """You control a robot through a finite action interface.
Use the task, measured simulator state, recent decisions, and execution feedback
to choose exactly one allowed action for the next update. Coordinates are in
the Genesis world frame: forward=+X, left=+Y, up=+Z; distances are meters.
Each translation is only 0.005 m. Orientation is fixed. Object positions are
reference positions, not known grasp points or surface bounds. Never infer
successful grasping merely from a close command being accepted.
observation.tcp_position is the world position of the gripper's grasp center
(TCP). Use this position for task distances and gripper alignment.
observation.end_effector_position is the IK link origin (hand for Franka),
provided for diagnostics; it is not the TCP. The TCP offset has already been
rotated into the world frame and applied; do not apply another tool offset.
object_offsets_from_tcp_xyz_m contains object reference position minus TCP
position. Object reference positions do not specify their top surfaces.
previous_feedback.actual_delta_xyz measures motion of the IK link origin.
Reason about the task's stages and offsets from the current TCP.
Use feedback to avoid repeating ineffective actions. Choose hold when the
task is satisfied or cannot be advanced with the allowed actions.
Return only a JSON object with action_id and a brief reason, for example:
{"action_id": "up", "reason": "Raise the gripper before moving over the block."}
Do not return action probabilities.
"""


class LLMBackend:
    """Keep a short decision history and validate each generated action."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        ui_pump: Callable[[], None] | None = None,
    ) -> None:
        self.config = config
        self.ui_pump = ui_pump
        self.history: list[dict[str, str]] = []

    def metadata(self) -> dict[str, str]:
        """Identify the remote model in traces without serializing credentials."""
        url = urlsplit(self.config.base_url)
        # Keep routing identity, never URL userinfo/query credentials.
        public_url = urlunsplit(
            (url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", "")
        )
        return {
            "type": "openai_chat_completions",
            "model": self.config.model,
            "base_url": public_url,
        }

    def decide(self, request: DecisionRequest) -> Decision:
        user = json.dumps(decision_state(request), ensure_ascii=False, allow_nan=False)
        raw = chat_completion_raw(
            config=self.config,
            system=_SYSTEM,
            user=user,
            history=self.history,
            ui_pump=self.ui_pump,
        )
        result = parse_json_object(raw)
        action_id = result.get("action_id")
        if not isinstance(action_id, str) or action_id not in request.actions:
            raise ValueError(f"LLM returned an unknown action: {action_id!r}")
        reason = result.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("LLM must return a nonempty reason string.")
        self.history.extend(
            [
                {"role": "user", "content": user},
                {"role": "assistant", "content": raw},
            ]
        )
        # Retain four complete turns; every new request carries current state.
        self.history = self.history[-8:]
        return Decision(action_id=action_id, probabilities={}, reason=reason.strip())
