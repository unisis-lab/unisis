"""Adapt Laya MLX typed decisions to the robot decision interface."""

from __future__ import annotations

import math

from examples.teleop.agentic.ai.contracts import Decision, DecisionRequest


class LayaMLXBackend:
    """Keep one MLX agent loaded and request one action choice at a time."""

    def __init__(self, model: str) -> None:
        if not model.strip():
            raise ValueError("Laya model ID or local path must not be empty.")
        try:
            import laya_mlx as laya
        except ImportError as exc:
            raise RuntimeError(
                "laya-mlx is unavailable. Install the agentic-robotic uv extra "
                "on an Apple Silicon Mac."
            ) from exc
        self.agent = laya.load(model, dtype="float16")

    def decide(self, request: DecisionRequest) -> Decision:
        if not request.actions:
            raise ValueError("A decision request needs at least one action.")

        observation = request.observation
        ee_pos = observation.end_effector_position
        state = {
            "task": request.task,
            "frame": "Genesis world coordinates; forward=+X, left=+Y, up=+Z",
            "gripper": {
                "position_xyz_m": [round(value, 4) for value in ee_pos],
                "opening_m": observation.gripper_opening_m,
            },
            "objects": [
                {
                    "name": obj.name,
                    "type": obj.kind,
                    "position_xyz_m": [round(value, 4) for value in obj.position],
                    "from_gripper_xyz_m": [
                        round(target - current, 4)
                        for target, current in zip(obj.position, ee_pos)
                    ],
                }
                for obj in observation.objects
            ],
        }
        if request.previous_feedback is not None:
            feedback = request.previous_feedback
            state["previous_action"] = {
                "id": feedback.action_id,
                "accepted": feedback.accepted,
                "actual_delta_xyz_m": [
                    round(value, 4) for value in feedback.actual_delta_xyz
                ],
                "reason": feedback.reason,
            }
        questions = {
            "next_action": {
                "type": "choice",
                # Laya never generates text: it scores every option at its [MASK] position in one
                # forward pass, so prose directives ("use the offsets", "choose hold if ...") are
                # not policy. Ask one short question, and point it at the state keys the option
                # texts are matched against -- naming a key once here is far cheaper than
                # repeating it in all nine options.
                "instructions": (
                    "Which gripper action best advances `task`, using the "
                    "`from_gripper_xyz_m` offsets?"
                ),
                "criteria": request.actions,
            }
        }
        result = self.agent.predict(state, questions)
        answer = result["answers"]["next_action"]
        action_id = answer["choice"]
        probabilities = answer["probabilities"]
        if action_id not in request.actions:
            raise ValueError(f"Laya returned an unknown action: {action_id!r}")
        if set(probabilities) != set(request.actions) or any(
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
            for value in probabilities.values()
        ):
            raise ValueError("Laya returned invalid action probabilities")
        confidence = answer.get("confidence")
        if confidence is not None and (
            not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            raise ValueError("Laya returned invalid confidence")
        return Decision(
            action_id=action_id,
            probabilities={key: float(value) for key, value in probabilities.items()},
            confidence=float(confidence) if confidence is not None else None,
        )
