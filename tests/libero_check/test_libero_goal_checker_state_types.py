from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unisis.synthesis.utils.libero_goal_checker import (  # noqa: E402
    LiberoGoalChecker,
    resolve_bddl_path_from_scene_yaml,
)
from unisis.synthesis.utils.libero_goal_checker.object_states import (  # noqa: E402
    LiberoObjectState,
    LiberoRegionState,
    make_object_state,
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
def test_libero_goal_checker_classifies_states_like_libero(
    scene_yaml_path: Path,
) -> None:
    components = _import_libero_components()
    bddl_path = resolve_bddl_path_from_scene_yaml(scene_yaml_path)

    unisis_problem = LiberoGoalChecker.from_bddl_file(bddl_path).problem
    libero_problem = components.bddl_utils.robosuite_parse_problem(str(bddl_path))

    libero_env = _make_minimal_libero_env(libero_problem)
    components.bddl_base_domain.BDDLBaseDomain._generate_object_state_wrapper(
        libero_env,
        skip_object_names=[],
    )

    expected = _libero_state_classification(
        libero_env.object_states_dict,
        object_state_cls=components.base_object_states.ObjectState,
        site_object_state_cls=components.base_object_states.SiteObjectState,
    )
    actual = _unisis_state_classification(tuple(expected), unisis_problem)

    assert actual == expected


def _import_libero_components() -> SimpleNamespace:
    pytest.importorskip("libero")
    try:
        from libero.libero.envs import bddl_base_domain, bddl_utils
        from libero.libero.envs.object_states import base_object_states
    except ImportError as exc:
        pytest.skip(f"LIBERO state components are not importable: {exc}")
    return SimpleNamespace(
        bddl_base_domain=bddl_base_domain,
        bddl_utils=bddl_utils,
        base_object_states=base_object_states,
    )


def _make_minimal_libero_env(libero_problem: dict[str, Any]) -> SimpleNamespace:
    objects_dict = _make_category_objects(libero_problem["objects"])
    fixtures_dict = _make_category_objects(libero_problem["fixtures"])
    object_sites_dict = {
        name: SimpleNamespace(parent_name=region["target"])
        for name, region in libero_problem["regions"].items()
    }
    all_objects = {
        **objects_dict,
        **fixtures_dict,
    }

    def get_object(name: str) -> Any:
        return all_objects.get(name)

    return SimpleNamespace(
        objects_dict=objects_dict,
        fixtures_dict=fixtures_dict,
        object_sites_dict=object_sites_dict,
        get_object=get_object,
    )


def _make_category_objects(
    category_to_names: dict[str, list[str]],
) -> dict[str, SimpleNamespace]:
    return {
        name: SimpleNamespace(category_name="__libero_state_type_test__")
        for names in category_to_names.values()
        for name in names
    }


def _libero_state_classification(
    object_states_dict: dict[str, Any],
    *,
    object_state_cls: type[Any],
    site_object_state_cls: type[Any],
) -> dict[str, tuple[str, str | None]]:
    classification: dict[str, tuple[str, str | None]] = {}
    for name, state in object_states_dict.items():
        if isinstance(state, object_state_cls):
            classification[name] = ("object", None)
        elif isinstance(state, site_object_state_cls):
            classification[name] = ("site", state.parent_name)
        else:
            raise AssertionError(f"Unexpected LIBERO state type for {name!r}: {state}")
    return classification


def _unisis_state_classification(
    names: tuple[str, ...],
    problem: Any,
) -> dict[str, tuple[str, str | None]]:
    classification: dict[str, tuple[str, str | None]] = {}
    for name in names:
        state = make_object_state(None, name, problem)
        if isinstance(state, LiberoObjectState):
            classification[name] = ("object", None)
        elif isinstance(state, LiberoRegionState):
            classification[name] = ("site", state.parent_name)
        else:
            raise AssertionError(f"Unexpected Unisis state type for {name!r}: {state}")
    return classification
