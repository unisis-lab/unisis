from __future__ import annotations

from pathlib import Path
from typing import Any

from .checker import LiberoGoalChecker


def print_libero_goal_evaluation(
    env: Any,
    scene_yaml_path: str | Path,
    *,
    draw_debug_regions: bool = True,
) -> None:
    checker = LiberoGoalChecker.from_scene_yaml(scene_yaml_path)
    result = checker.evaluate(env, draw_debug_regions=draw_debug_regions)
    print("[libero goal] ===== evaluation =====")
    print(f"[libero goal] goal: {checker.problem.goal}")
    print(f"[libero goal] success: {result.success}")
    for predicate_result in result.predicate_results:
        print(
            f"[libero goal] {predicate_result.expression}: {predicate_result.success}"
        )
    print("[libero goal] ======================")
