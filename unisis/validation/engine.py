"""
ValidationEngine: load task/scene YAML, materialize scene on Unisis, evaluate trajectories.

This is the primary entry point for tactile / safety-oriented task validation (not a toy runner).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from unisis import Unisis
from unisis.scene.entities import BaseEntity
from unisis.validation.evaluator import EpisodeEvaluationResult, evaluate_trajectory
from unisis.validation.scene import materialize_scene
from unisis.validation.spec import SceneSpec, TaskSpec, load_bundle, load_task_yaml


def _validate_bundle_tracked_entities(
    scene: Optional[SceneSpec], task: TaskSpec
) -> None:
    if scene is None or not task.tracked_entity_allowlist:
        return
    raw = scene.raw.get("entities") or []
    ids = {str(e["id"]) for e in raw if isinstance(e, dict) and e.get("id")}
    for tid in task.tracked_entity_allowlist:
        if tid not in ids:
            raise ValueError(
                f"tracked_entity_allowlist entry {tid!r} is not a scene entity id "
                f"(available: {sorted(ids)})"
            )


class ValidationEngine:
    """
    Holds a parsed task specification and optionally a scene recipe.

    Typical flow:
        engine = ValidationEngine.from_yaml("task.yaml")
        result = engine.evaluate_trajectory(steps)

    With scene:
        engine = ValidationEngine.from_yaml("full.yaml")
        entities, tactile_handles = engine.materialize_scene(sim)
        # configure trajectory recording with tactile_handles, then run sim, then evaluate
    """

    def __init__(
        self,
        task: TaskSpec,
        scene: Optional[SceneSpec] = None,
        *,
        source_path: Optional[Path] = None,
    ):
        self.task = task
        self.scene = scene
        self.source_path = source_path

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ValidationEngine":
        path = Path(path)
        scene, task = load_bundle(path)
        _validate_bundle_tracked_entities(scene, task)
        return cls(task=task, scene=scene, source_path=path)

    @classmethod
    def from_task_yaml(cls, path: str | Path) -> "ValidationEngine":
        return cls(task=load_task_yaml(path), scene=None, source_path=Path(path))

    def materialize_scene(
        self,
        sim: Unisis,
        *,
        project_root: Optional[str] = None,
        show_viewer: Optional[bool] = None,
        enable_unity_sync: Optional[bool] = None,
        tactile_fallback: bool = True,
        log_timing: bool = False,
    ) -> Tuple[Dict[str, BaseEntity], Dict[str, str]]:
        if self.scene is None:
            raise RuntimeError(
                "No scene: block in YAML; use a combined task+scene file"
            )
        pr = project_root
        if pr is None and self.source_path is not None:
            pr = str(self.source_path.parent)
        return materialize_scene(
            sim,
            self.scene,
            project_root=pr,
            bundle_path=self.source_path,
            show_viewer=show_viewer,
            enable_unity_sync=enable_unity_sync,
            tactile_fallback=tactile_fallback,
            log_timing=log_timing,
        )

    def evaluate_trajectory(
        self, steps: List[Dict[str, Any]]
    ) -> EpisodeEvaluationResult:
        return evaluate_trajectory(self.task, steps)
