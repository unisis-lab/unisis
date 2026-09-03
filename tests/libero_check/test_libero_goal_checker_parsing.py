from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unisis.synthesis.utils.libero_goal_checker import (  # noqa: E402
    GoalPredicate,
    LiberoGoalChecker,
    resolve_bddl_path_from_scene_yaml,
)

SCENE_ROOT = ROOT / "examples" / "synthesis" / "scene_yaml" / "libero"
LIBERO_EXAMPLE_SUITES = (
    "libero_10",
    "libero_object",
    "libero_90",
    "libero_goal",
    "libero_spatial",
)


def _libero_scene_yamls() -> list[Path]:
    scene_yamls: list[Path] = []
    for suite in LIBERO_EXAMPLE_SUITES:
        scene_yamls.extend(sorted((SCENE_ROOT / suite).glob("*.yaml")))
    return scene_yamls


@pytest.mark.parametrize(
    "scene_yaml_path",
    _libero_scene_yamls(),
    ids=lambda path: f"{path.parent.name}/{path.stem}",
)
def test_libero_goal_checker_parses_goals_like_libero(
    scene_yaml_path: Path,
) -> None:
    bddl_utils = _import_libero_bddl_utils()
    bddl_path = resolve_bddl_path_from_scene_yaml(scene_yaml_path)

    scene_problem = LiberoGoalChecker.from_scene_yaml(scene_yaml_path).problem
    bddl_problem = LiberoGoalChecker.from_bddl_file(bddl_path).problem
    libero_problem = bddl_utils.robosuite_parse_problem(str(bddl_path))

    assert scene_problem.goal == bddl_problem.goal
    assert _normalize_unisis_goal_state(scene_problem.goal_state) == (
        _normalize_libero_goal_state(libero_problem["goal_state"])
    )
    assert _normalize_unisis_goal_state(bddl_problem.goal_state) == (
        _normalize_libero_goal_state(libero_problem["goal_state"])
    )


def _import_libero_bddl_utils():
    pytest.importorskip("libero")
    try:
        from libero.libero.envs import bddl_utils
    except ImportError as exc:
        pytest.skip(f"LIBERO bddl_utils is not importable: {exc}")
    return bddl_utils


def _normalize_unisis_goal_state(
    goal_state: tuple[GoalPredicate, ...],
) -> tuple[tuple[str, ...], ...]:
    return tuple((predicate.name.lower(), *predicate.args) for predicate in goal_state)


def _normalize_libero_goal_state(
    goal_state: list[list[str]],
) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(predicate) for predicate in goal_state)
