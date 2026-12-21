"""
Task validation engine: YAML task/scene specs, trajectory evaluation, safety semantics.

Public API:
    ValidationEngine — load YAML, materialize scene, evaluate trajectories
    evaluate_trajectory — low-level evaluation from TaskSpec + steps
    Trajectory recording — unisis.Unisis.enable_trajectory_recording (see docs)
"""

from importlib import import_module
from typing import TYPE_CHECKING

from unisis.scene.position import (
    parse_position_spec,
    resolve_position_in_entity_config,
)
from unisis.validation.evaluator import EpisodeEvaluationResult, evaluate_trajectory
from unisis.validation.spec import (
    SceneSpec,
    TaskSpec,
    TerminationSpec,
    load_bundle,
    load_scene_yaml,
    load_task_yaml,
    task_from_dict,
)

if TYPE_CHECKING:
    from unisis.validation.engine import ValidationEngine


def __getattr__(name: str):
    if name == "ValidationEngine":
        value = getattr(import_module("unisis.validation.engine"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ValidationEngine",
    "EpisodeEvaluationResult",
    "evaluate_trajectory",
    "TaskSpec",
    "SceneSpec",
    "TerminationSpec",
    "load_task_yaml",
    "load_scene_yaml",
    "load_bundle",
    "task_from_dict",
    "parse_position_spec",
    "resolve_position_in_entity_config",
]
