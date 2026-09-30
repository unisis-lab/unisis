"""Model-independent request and response types for robot decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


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
