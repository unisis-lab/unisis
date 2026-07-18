"""Data types for the three-layer task agent (task / subtask / primitive)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskAgentResult:
    success: bool
    attempts: int
    resolved: dict[str, Any] = field(default_factory=dict)
    last_plan: dict[str, Any] = field(default_factory=dict)
    last_evaluation: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    verified_primitives: list[dict[str, Any]] = field(default_factory=list)
    validation_runs: list[dict[str, Any]] = field(default_factory=list)
    learning_successes: list[dict[str, Any]] = field(default_factory=list)
    primitive_revisions: list[dict[str, Any]] = field(default_factory=list)
    revise_events: list[dict[str, Any]] = field(default_factory=list)
    verified_subtasks: list[dict[str, Any]] = field(default_factory=list)
    llm_transcript_dir: str = ""


@dataclass
class Subgoal:
    """One ordered sub-goal from the task layer (e.g. pick_place, turn_on)."""

    id: str = ""
    instruction: str = ""
    action: str = "pick_place"
    resolved: dict[str, Any] = field(default_factory=dict)
    primitives: list[dict[str, Any]] | None = None
    depends_on: list[str] = field(default_factory=list)


@dataclass
class TaskPlan:
    task_summary: str
    subgoals: list[Subgoal]


@dataclass
class SubtaskPlan:
    plan_summary: str
    adjustment_zh: str
    primitives: list[dict[str, Any]]


@dataclass
class SubtaskRunOutcome:
    failed: bool
    primitive_results: list[dict[str, Any]]
    verified_primitives: list[dict[str, Any]]
    fail_event: str | None = None
    fail_primitive_index: int | None = None
    fail_primitive_check: dict[str, Any] | None = None
    primitive_revisions: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SubtaskRetryOutcome:
    """Result of running one subtask with outer retry + final check."""

    success: bool
    attempts: int
    verified_primitives: list[dict[str, Any]]
    last_primitive_results: list[dict[str, Any]]
    primitive_revisions: list[dict[str, Any]]
    last_eval: dict[str, Any]
    plan_primitives: list[dict[str, Any]]


@dataclass
class SubtaskPrimitiveRevisionDecision:
    revise_index: int
    reason: str
    confidence: str | None = None


@dataclass
class PrimitiveExecutionOutcome:
    result: dict[str, Any]
    primitive_check: dict[str, Any]
    attempts: list[dict[str, Any]]
    succeeded: bool
    revision_session: Any | None = None


@dataclass
class PendingPrimitiveRecheck:
    primitive_index: int
    primitive: dict[str, Any]
    deadline: float
