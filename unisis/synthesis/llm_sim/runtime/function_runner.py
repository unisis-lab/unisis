from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

from unisis.synthesis.utils import UnisisBaseEnv


def load_module_from_path(module_path: str | Path) -> ModuleType:
    module_path = Path(module_path).resolve()
    spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from '{module_path}'.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_function_from_path(
    module_path: str | Path,
    function_name: str = "run_subtask",
) -> Callable[[UnisisBaseEnv], Any]:
    module = load_module_from_path(module_path)
    function = getattr(module, function_name, None)
    if function is None:
        raise AttributeError(
            f"Function '{function_name}' was not found in '{Path(module_path)}'."
        )
    return function


def run_with_env(
    env: UnisisBaseEnv,
    runner: Callable[[UnisisBaseEnv], Any],
    *,
    pre_steps: int = 0,
    post_steps: int = 0,
) -> Any:
    env.step(pre_steps)
    result = runner(env)
    env.step(post_steps)
    return result


def run_from_file(
    env: UnisisBaseEnv,
    module_path: str | Path,
    *,
    function_name: str = "run_subtask",
    pre_steps: int = 0,
    post_steps: int = 0,
) -> Any:
    runner = load_function_from_path(module_path, function_name=function_name)
    return run_with_env(env, runner, pre_steps=pre_steps, post_steps=post_steps)
