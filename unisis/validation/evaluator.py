"""
Offline trajectory evaluation: success (with hold), safety, stages, termination reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from unisis.validation.conditions import eval_predicate_at
from unisis.validation.signals import default_signal_registry
from unisis.validation.spec import TaskSpec


def _uses_tracked_object_signal(task: TaskSpec) -> bool:
    return any(str(sig).startswith("object.") for sig in task.signals.values())


def _resolve_tracked_ctx(
    task: TaskSpec, trajectory: List[Dict[str, Any]]
) -> tuple[Dict[str, Any], Optional[str]]:
    if not _uses_tracked_object_signal(task):
        return {}, None
    allow = task.tracked_entity_allowlist or []
    if not allow and task.tracked_entity_id:
        allow = [task.tracked_entity_id]
    step_tids = [step.get("tracked_entity_id") for step in trajectory]
    n_present = sum(1 for t in step_tids if t is not None)
    if n_present == 0:
        if not task.tracked_entity_id or task.tracked_entity_id not in allow:
            return {}, "invalid_tracked_entity"
        return {"tracked_entity_id": task.tracked_entity_id}, None
    if n_present != len(trajectory):
        return {}, "invalid_tracked_entity"
    first = str(step_tids[0])
    for t in step_tids:
        if t is None or str(t) != first:
            return {}, "invalid_tracked_entity"
    if first not in allow:
        return {}, "invalid_tracked_entity"
    return {"tracked_entity_id": first}, None


@dataclass
class EpisodeEvaluationResult:
    success: bool
    unsafe: bool
    warnings: List[str]
    reached_stages: Dict[str, int]
    termination_reason: str  # success_hold | unsafe | timeout | incomplete
    termination_step: Optional[int]
    success_hold_achieved_step: Optional[int]


def _build_signal_matrix(
    task: TaskSpec, trajectory: List[Dict[str, Any]], ctx: Dict[str, Any]
) -> Dict[str, List[float]]:
    names = list(task.signals.keys())
    series: Dict[str, List[float]] = {n: [] for n in names}
    for step in trajectory:
        for alias, prim in task.signals.items():
            fn = default_signal_registry.get(prim)
            series[alias].append(float(fn(step, ctx)))
    return series


def evaluate_trajectory(
    task: TaskSpec, trajectory: List[Dict[str, Any]]
) -> EpisodeEvaluationResult:
    if not trajectory:
        return EpisodeEvaluationResult(
            success=False,
            unsafe=False,
            warnings=[],
            reached_stages={},
            termination_reason="incomplete",
            termination_step=None,
            success_hold_achieved_step=None,
        )

    ctx_base, track_err = _resolve_tracked_ctx(task, trajectory)
    if track_err:
        return EpisodeEvaluationResult(
            success=False,
            unsafe=False,
            warnings=[],
            reached_stages={},
            termination_reason=track_err,
            termination_step=0,
            success_hold_achieved_step=None,
        )

    signals = _build_signal_matrix(task, trajectory, ctx_base)
    stage_reached: Dict[str, bool] = {s.name: False for s in task.stages}
    reached_at: Dict[str, int] = {}
    warnings: List[str] = []
    unsafe = False
    unsafe_step: Optional[int] = None
    success_hold_steps = task.termination.success_hold_steps
    max_steps = min(len(trajectory), task.termination.max_steps)
    success_streak = 0
    success_at: Optional[int] = None

    for i in range(max_steps):
        for st in task.stages:
            if stage_reached[st.name]:
                continue
            if eval_predicate_at(st.when, i, signals, stage_reached):
                stage_reached[st.name] = True
                reached_at[st.name] = i

        for pred in task.safety_fail:
            if eval_predicate_at(pred, i, signals, stage_reached):
                unsafe = True
                if unsafe_step is None:
                    unsafe_step = i
                if task.termination.stop_on_unsafe:
                    return EpisodeEvaluationResult(
                        success=False,
                        unsafe=True,
                        warnings=warnings,
                        reached_stages=reached_at,
                        termination_reason="unsafe",
                        termination_step=i,
                        success_hold_achieved_step=success_at,
                    )

        for pred in task.safety_warn:
            if eval_predicate_at(pred, i, signals, stage_reached):
                key = str(pred)
                if key not in warnings:
                    warnings.append(key)

        if eval_predicate_at(task.success, i, signals, stage_reached):
            success_streak += 1
        else:
            success_streak = 0
        if success_streak >= success_hold_steps:
            success_at = i
            return EpisodeEvaluationResult(
                success=True,
                unsafe=unsafe,
                warnings=warnings,
                reached_stages=reached_at,
                termination_reason="success_hold",
                termination_step=i,
                success_hold_achieved_step=i,
            )

    return EpisodeEvaluationResult(
        success=False,
        unsafe=unsafe,
        warnings=warnings,
        reached_stages=reached_at,
        termination_reason="timeout",
        termination_step=max_steps - 1,
        success_hold_achieved_step=success_at,
    )
