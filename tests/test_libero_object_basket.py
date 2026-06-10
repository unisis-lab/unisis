from __future__ import annotations

import importlib.util
from collections.abc import Callable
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

SETTLE_STEPS = 1000
BASKET_CHECK_TOLERANCE = np.array([0.02, 0.02, 0.08], dtype=np.float64)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _libero_object_scripts() -> list[Path]:
    script_dir = _repo_root() / "examples" / "synthesis" / "libero" / "libero_object"
    return sorted(script_dir.glob("pick_up_*.yaml.py"))


def _load_script_module(script_path: Path):
    module_name = f"libero_object_{script_path.stem.replace('.', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {script_path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_object_name(module) -> str:
    for name in dir(module):
        if name.endswith("_NAME") and name not in {"BASKET_NAME"}:
            return getattr(module, name)
    raise AttributeError(f"No object *_NAME constant found in {module.__file__}.")


def _resolve_put_in_basket(module) -> Callable[[UnisisBaseEnv], None]:
    for name in dir(module):
        if name.startswith("put_") and name.endswith("_in_basket"):
            return getattr(module, name)
    raise AttributeError(f"No put_*_in_basket function found in {module.__file__}.")


def _scene_yaml_path(script_path: Path) -> Path:
    scene_name = script_path.name.removesuffix(".py")
    return (
        _repo_root()
        / "examples"
        / "synthesis"
        / "scene_yaml"
        / "libero"
        / "libero_object"
        / scene_name
    )


def _check_object_in_basket(
    env: UnisisBaseEnv,
    object_name: str,
    *,
    basket_name: str = "basket_1",
    region_name: str = "contain_region",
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


def _run_basket_episode(
    env: UnisisBaseEnv,
    put_in_basket: Callable[[UnisisBaseEnv], None],
) -> None:
    env.step(200)
    put_in_basket(env)
    env.step(SETTLE_STEPS)


@pytest.mark.parametrize(
    "script_path",
    _libero_object_scripts(),
    ids=lambda path: path.stem,
)
def test_libero_object_places_item_in_basket(script_path: Path) -> None:
    module = _load_script_module(script_path)
    object_name = _resolve_object_name(module)
    put_in_basket = _resolve_put_in_basket(module)
    scene_yaml_path = _scene_yaml_path(script_path)

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=True,
            enable_unity_sync=False,
            auto_add_ground=False,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        _run_basket_episode(env, put_in_basket)
        assert _check_object_in_basket(
            env, object_name
        ), f"{script_path.name}: {object_name} is not inside basket contain_region."
    finally:
        env.close()
