from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from unisis.synthesis.utils.libero_goal_checker import LiberoGoalChecker
from unisis.synthesis.utils.libero_goal_checker.checker import LiberoGoalCheckResult
from unisis.synthesis.utils.libero_goal_checker.object_states import (
    LiberoRegionState,
    object_type_for_name,
    resolve_joint_name,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCRIPT_ROOT = ROOT / "examples" / "synthesis" / "libero"
SCENE_ROOT = ROOT / "examples" / "synthesis" / "scene_yaml" / "libero"
LIBERO_EXAMPLE_SUITES = ("libero_10", "libero_object")
VIS_ENV_VAR = "LIBERO_TEST_VIS"


class FakeLiberoEntity:
    def __init__(
        self,
        name: str,
        *,
        size: tuple[float, float, float],
        pos: tuple[float, float, float] = (0.0, 0.0, 0.1),
        joints: tuple[str, ...] = (),
    ) -> None:
        self.id = name
        self.type = "box"
        self.config = {"size": size}
        self._pos = np.array(pos, dtype=np.float64)
        self._quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._joint_values = {joint: 0.0 for joint in joints}

    def get_pos(self) -> np.ndarray:
        return self._pos

    def set_pos(self, pos: np.ndarray) -> None:
        self._pos = np.array(pos, dtype=np.float64)

    def get_quat(self) -> np.ndarray:
        return self._quat

    def get_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self._pos, self._quat

    def get_contacts_with(self, other: Any) -> list[object]:
        return [object()]

    def get_joints(self) -> list[dict[str, str]]:
        return [{"name": name} for name in self._joint_values]

    def get_joint_state_value(self, name: str) -> dict[str, float]:
        return {"angle": self._joint_values[name]}

    def set_joint_state_value(self, name: str, value: float) -> None:
        self._joint_values[name] = value


class FakeLiberoEnv:
    def __init__(self) -> None:
        self.entities_by_name: dict[str, FakeLiberoEntity] = {}

    def add_entity(self, name: str, object_type: str | None = None) -> FakeLiberoEntity:
        entity = FakeLiberoEntity(
            name,
            size=_fake_size_for_object_type(object_type or name),
            pos=_fake_pos_for_object_type(object_type or name),
            joints=_joint_names_for_object_type(object_type or name),
        )
        self.entities_by_name[name] = entity
        return entity

    def get_entity(self, name: str) -> FakeLiberoEntity | None:
        return self.entities_by_name.get(name)

    def require_entity(self, name: str) -> FakeLiberoEntity:
        entity = self.get_entity(name)
        if entity is None:
            raise KeyError(f"Entity {name!r} was not found in fake env.")
        return entity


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
def test_libero_goal_checker_accepts_completed_example_goals(script_path: Path) -> None:
    checker = LiberoGoalChecker.from_scene_yaml(_scene_yaml_for_script(script_path))
    env = _make_completed_fake_env(checker)

    result = checker.evaluate(env)

    assert checker.check(env) is True
    assert result.success, _format_failures(result)
    assert all(predicate.success for predicate in result.predicate_results)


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
        module.main(show_viewer=_enable_libero_test_viewer())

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


def _make_completed_fake_env(checker: LiberoGoalChecker) -> FakeLiberoEnv:
    env = FakeLiberoEnv()
    problem = checker.problem
    for name, object_type in problem.object_types.items():
        _ensure_entity(env, name, object_type)
    for region in problem.regions.values():
        _ensure_entity(
            env,
            region.target,
            problem.object_types.get(region.target, region.target),
        )

    for index, predicate in enumerate(problem.goal_state):
        if predicate.name == "In":
            _place_inside(env, checker, predicate.args[0], predicate.args[1])
        elif predicate.name == "On":
            _place_on(env, checker, predicate.args[0], predicate.args[1], index=index)
        elif predicate.name in {"Open", "Close", "Turnon", "Turnoff"}:
            _set_articulation_success(env, checker, predicate.args[0], predicate.name)
        elif predicate.name in {"True", "PrintJointState"}:
            continue
        else:
            raise AssertionError(f"Unsupported test predicate: {predicate}")
    return env


def _ensure_entity(
    env: FakeLiberoEnv,
    name: str,
    object_type: str | None = None,
) -> FakeLiberoEntity:
    entity = env.get_entity(name)
    if entity is not None:
        return entity
    return env.add_entity(name, object_type)


def _place_inside(
    env: FakeLiberoEnv,
    checker: LiberoGoalChecker,
    object_name: str,
    target_name: str,
) -> None:
    object_type = object_type_for_name(checker.problem, object_name)
    obj = _ensure_entity(env, object_name, object_type)
    region = checker.problem.region(target_name)
    if region is not None:
        center, _, _ = LiberoRegionState(
            env,
            target_name,
            checker.problem,
            region,
        )._region_pose_size()
        obj.set_pos(center)
        return

    target = _ensure_entity(
        env,
        target_name,
        object_type_for_name(checker.problem, target_name),
    )
    obj.set_pos(target.get_pos())


def _place_on(
    env: FakeLiberoEnv,
    checker: LiberoGoalChecker,
    object_name: str,
    target_name: str,
    *,
    index: int,
) -> None:
    object_type = object_type_for_name(checker.problem, object_name)
    obj = _ensure_entity(env, object_name, object_type)
    region = checker.problem.region(target_name)
    xy_offset = np.array([0.01 * index, 0.0, 0.0], dtype=np.float64)
    if region is not None:
        center, _, size = LiberoRegionState(
            env,
            target_name,
            checker.problem,
            region,
        )._region_pose_size()
        obj.set_pos(center + xy_offset + np.array([0.0, 0.0, size[2] + 0.02]))
        return

    target = _ensure_entity(
        env,
        target_name,
        object_type_for_name(checker.problem, target_name),
    )
    target_half_z = 0.5 * _fake_size_for_object_type(target_name)[2]
    obj_half_z = 0.5 * _fake_size_for_object_type(object_type)[2]
    obj.set_pos(
        target.get_pos() + xy_offset + np.array([0.0, 0.0, target_half_z + obj_half_z])
    )


def _set_articulation_success(
    env: FakeLiberoEnv,
    checker: LiberoGoalChecker,
    target_name: str,
    predicate_name: str,
) -> None:
    region = checker.problem.region(target_name)
    parent_name = region.target if region is not None else target_name
    region_name = region.name if region is not None else None
    object_type = object_type_for_name(checker.problem, parent_name)
    entity = _ensure_entity(env, parent_name, object_type)
    joint_name = resolve_joint_name(entity, object_type, region_name)
    if joint_name is None:
        raise AssertionError(f"Could not resolve joint for {target_name!r}.")
    entity.set_joint_state_value(
        joint_name,
        _successful_joint_value(object_type, predicate_name),
    )


def _successful_joint_value(object_type: str, predicate_name: str) -> float:
    if object_type == "microwave":
        return -1.5 if predicate_name == "Open" else 0.0
    if object_type == "short_cabinet":
        return 0.2 if predicate_name == "Open" else -0.01
    if object_type == "short_fridge":
        return 2.2 if predicate_name == "Open" else -0.01
    if object_type in {"wooden_cabinet", "white_cabinet"}:
        return -0.2 if predicate_name == "Open" else 0.05
    if object_type == "flat_stove":
        return 0.6 if predicate_name == "Turnon" else -0.01
    raise AssertionError(
        f"No successful joint value for {predicate_name} on {object_type}."
    )


def _joint_names_for_object_type(object_type: str) -> tuple[str, ...]:
    if object_type in {"wooden_cabinet", "white_cabinet", "short_cabinet"}:
        return ("top_level", "middle_level", "bottom_level")
    if object_type == "flat_stove":
        return ("button",)
    if object_type == "microwave":
        return ("microjoint",)
    return ()


def _fake_size_for_object_type(object_type: str) -> tuple[float, float, float]:
    if object_type == "floor":
        return (4.0, 4.0, 0.02)
    if "table" in object_type:
        return (1.6, 1.2, 0.10)
    if "cabinet" in object_type:
        return (0.34, 0.24, 0.36)
    if object_type == "flat_stove":
        return (0.32, 0.24, 0.06)
    if object_type == "microwave":
        return (0.38, 0.30, 0.26)
    if object_type in {"basket", "desk_caddy"}:
        return (0.30, 0.24, 0.18)
    if object_type == "plate":
        return (0.14, 0.14, 0.02)
    return (0.05, 0.05, 0.05)


def _fake_pos_for_object_type(object_type: str) -> tuple[float, float, float]:
    if object_type == "floor":
        return (0.0, 0.0, -0.01)
    if "table" in object_type:
        return (0.0, 0.0, 0.0)
    return (0.0, 0.0, 0.12)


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
