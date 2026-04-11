from __future__ import annotations

from typing import Any

from ..base_env import UnisisBaseEnv
from .common import not_implemented


def reset(env: UnisisBaseEnv) -> Any:
    not_implemented("reset")


def step(env: UnisisBaseEnv, action: Any) -> Any:
    not_implemented("step")


def compute_success(env: UnisisBaseEnv) -> bool:
    not_implemented("compute_success")


def compute_reward(env: UnisisBaseEnv) -> float:
    not_implemented("compute_reward")


def get_task_observation(env: UnisisBaseEnv) -> dict[str, Any]:
    not_implemented("get_task_observation")
