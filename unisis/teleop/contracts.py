"""Model-independent request and response contracts for robot decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class ObjectObservation:
    name: str
    kind: str
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class SceneObservation:
    # The end-effector fields describe the IK link origin, not the TCP.
    end_effector_position: tuple[float, float, float]
    end_effector_orientation: tuple[float, float, float, float]
    tcp_position: tuple[float, float, float]
    gripper_opening_m: float | None
    objects: tuple[ObjectObservation, ...]


@dataclass(frozen=True, slots=True)
class StepFeedback:
    action_id: str
    accepted: bool
    actual_delta_xyz: tuple[float, float, float]
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    task: str
    observation: SceneObservation
    actions: dict[str, str]
    previous_feedback: StepFeedback | None = None


@dataclass(frozen=True, slots=True)
class Decision:
    action_id: str
    probabilities: dict[str, float]
    confidence: float | None = None
    reason: str | None = None


class DecisionBackend(Protocol):
    """Choose one action ID from a request's allowed actions."""

    def decide(self, request: DecisionRequest) -> Decision: ...


def decision_state(request: DecisionRequest) -> dict[str, Any]:
    """Use the same measured TCP and feedback for every remote protocol."""
    if not request.actions:
        raise ValueError("A decision request needs at least one action.")
    state = asdict(request)
    state["frame"] = (
        "World coordinates: +X forward, +Y left, +Z up; distances in meters."
    )
    state["object_offsets_from_tcp_xyz_m"] = {
        obj.name: [
            round(target - current, 6)
            for target, current in zip(obj.position, request.observation.tcp_position)
        ]
        for obj in request.observation.objects
    }
    return state


__all__ = [
    "Decision",
    "DecisionBackend",
    "DecisionRequest",
    "ObjectObservation",
    "SceneObservation",
    "StepFeedback",
    "decision_state",
]
