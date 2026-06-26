from __future__ import annotations

# Long-running Genesis integration test.
#
# Recommended isolated run:
#   uv run --extra dev pytest --forked tests/libero_check/test_libero_goal_checker_examples.py
#
# Recommended parallel isolated run:
#   uv run --extra dev pytest -n 2 --forked tests/libero_check/test_libero_goal_checker_examples.py
#
# Example: run all suites except libero_90:
#   uv run --extra dev pytest -n 2 --forked tests/libero_check/test_libero_goal_checker_examples.py -k "not libero_90"
#
# Example: run with a fixed Genesis seed:
#   LIBERO_TEST_SEED=0 uv run --extra dev pytest --forked tests/libero_check/test_libero_goal_checker_examples.py
#
# Notes:
# - --forked isolates each parametrized example in a subprocess, which helps
#   avoid accumulated Genesis/quadrants native state in long runs.
# - -n comes from pytest-xdist and controls parallel worker count.
# - Avoid filtering with -k "libero_goal": the file/function names contain that
#   substring, so it matches every parametrized case.
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unisis.synthesis.utils.libero_goal_checker import LiberoGoalChecker  # noqa: E402
from unisis.synthesis.utils.libero_goal_checker.checker import (  # noqa: E402
    LiberoGoalCheckResult,
)

SCRIPT_ROOT = ROOT / "examples" / "synthesis" / "libero"
SCENE_ROOT = ROOT / "examples" / "synthesis" / "scene_yaml" / "libero"
LIBERO_EXAMPLE_SUITES = (
    "libero_10",
    "libero_object",
    # "libero_90",
    # "libero_goal",
    # "libero_spatial",
)
VIS_ENV_VAR = "LIBERO_TEST_VIS"
SEED_ENV_VAR = "LIBERO_TEST_SEED"


def _libero_example_scripts() -> list[Path]:
    scripts: list[Path] = []
    for suite in LIBERO_EXAMPLE_SUITES:
        scripts.extend(sorted((SCRIPT_ROOT / suite).glob("*.yaml.py")))
    return scripts


def _scene_yaml_for_script(script_path: Path) -> Path:
    suite = script_path.parent.name
    return SCENE_ROOT / suite / script_path.name.removesuffix(".py")


@pytest.mark.parametrize(
    "script_path",
    _libero_example_scripts(),
    ids=lambda path: f"{path.parent.name}/{path.stem}",
)
def test_libero_example_script_completes_libero_goal(
    script_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script_module(script_path)
    results: list[LiberoGoalCheckResult] = []

    class GoalEvaluationCapturedError(Exception):
        pass

    def capture_goal_evaluation(env: Any, scene_yaml_path: str | Path) -> None:
        results.append(LiberoGoalChecker.from_scene_yaml(scene_yaml_path).evaluate(env))
        raise GoalEvaluationCapturedError

    monkeypatch.setattr(
        module,
        "print_libero_goal_evaluation",
        capture_goal_evaluation,
        raising=False,
    )
    if hasattr(module, "print_button_physics"):
        monkeypatch.setattr(
            module,
            "print_button_physics",
            lambda *args, **kwargs: None,
        )

    # Example scripts resolve scene_yaml relative to the process cwd.
    monkeypatch.chdir(ROOT)
    with pytest.raises(GoalEvaluationCapturedError):
        _run_script(
            module,
            show_viewer=_enable_libero_test_viewer(),
            seed=_libero_test_seed(),
        )

    assert results, f"{script_path} did not evaluate the Libero goal."
    assert results[-1].success, _format_failures(results[-1])


def _load_script_module(script_path: Path) -> Any:
    module_name = (
        f"libero_goal_script_{script_path.parent.name}_"
        f"{script_path.stem.replace('.', '_')}"
    )
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {script_path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_script(module: Any, *, show_viewer: bool, seed: int | None) -> None:
    module.main(show_viewer=show_viewer, seed=seed)


def _format_failures(result: LiberoGoalCheckResult) -> str:
    failures = [
        predicate.expression
        for predicate in result.predicate_results
        if not predicate.success
    ]
    return f"failed predicates: {failures}"


def _enable_libero_test_viewer() -> bool:
    value = os.getenv(VIS_ENV_VAR, "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _libero_test_seed() -> int | None:
    value = os.getenv(SEED_ENV_VAR)
    if value is None or not value.strip():
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{SEED_ENV_VAR} must be an integer, got {value!r}.") from exc
