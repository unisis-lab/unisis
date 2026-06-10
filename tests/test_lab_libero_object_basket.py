from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv
from unisis.synthesis.utils.engines.grasp.geometry import (
    invert_transform,
    make_transform,
    to_numpy,
)
from unisis.synthesis.utils.engines.placement.site_engine import _load_mjcf_sites

BASKET_CHECK_TOLERANCE = np.array([0.02, 0.02, 0.08], dtype=np.float64)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_demo_module():
    script_path = (
        _repo_root()
        / "examples"
        / "synthesis"
        / "demo"
        / "franka_libero_object_basket_demo.py"
    )
    module_name = script_path.stem
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {script_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


DEMO = _load_demo_module()
LIBERO_SCENE_YAMLS = tuple(task.scene_yaml for task in DEMO.LIBERO_BASKET_TASKS)


def _check_object_in_basket(
    env: UnisisBaseEnv,
    object_name: str,
    *,
    basket_name: str = DEMO.BASKET_NAME,
    region_name: str = DEMO.BASKET_CONTAIN_REGION,
) -> bool:
    object_entity = env.require_entity(object_name)
    basket_entity = env.require_entity(basket_name)
    sites = _load_mjcf_sites(basket_entity)
    site = sites.get(region_name)
    if site is None:
        raise KeyError(f"Basket site {region_name!r} was not found on {basket_name!r}.")

    half_size = site["half_size"]
    if half_size is None:
        raise ValueError(f"Basket site {region_name!r} has no size.")

    object_pos, _ = object_entity.get_pose()
    basket_pos, basket_quat = basket_entity.get_pose()
    region_tf = make_transform(basket_pos, basket_quat) @ site["transform"]
    object_pos_h = np.append(to_numpy(object_pos).reshape(3), 1.0)
    object_local = (invert_transform(region_tf) @ object_pos_h)[:3]

    inside = bool(
        np.all(np.abs(object_local) <= to_numpy(half_size) + BASKET_CHECK_TOLERANCE)
    )
    print(
        "[basket-check] "
        f"{object_name} local_pos={np.round(object_local, 4).tolist()} "
        f"half_size={np.round(half_size, 4).tolist()} inside={inside}"
    )
    return inside


def test_lab_libero_basket_task_table_matches_scene_yamls() -> None:
    lab_libero_dir = _repo_root() / "examples" / "lab" / "libero"
    registered_scene_yamls = set(LIBERO_SCENE_YAMLS)
    lab_scene_yamls = {
        path.name for path in lab_libero_dir.glob("franka_*_basket.yaml")
    }

    assert len(registered_scene_yamls) == 10
    assert registered_scene_yamls == lab_scene_yamls


@pytest.mark.parametrize(
    "scene_yaml",
    LIBERO_SCENE_YAMLS,
    ids=lambda scene_yaml: Path(scene_yaml).stem,
)
def test_lab_libero_object_places_item_in_basket(scene_yaml: str) -> None:
    task = DEMO.resolve_libero_basket_task(scene_yaml)
    scene_yaml_path = DEMO.resolve_scene_yaml_path(scene_yaml)

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=True,
            enable_unity_sync=False,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path)
        DEMO.run_libero_basket_episode(env, task)
        assert _check_object_in_basket(
            env,
            task.object_name,
        ), f"{scene_yaml}: {task.object_name} is not inside basket contain_region."
    finally:
        env.close()
