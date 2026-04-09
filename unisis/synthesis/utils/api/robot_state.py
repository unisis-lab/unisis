from __future__ import annotations

from typing import Any

from ..base_env import UnisisBaseEnv
from .common import not_implemented


def get_eef_pose(env: UnisisBaseEnv) -> tuple[Any, Any]:
    not_implemented("get_eef_pose")


def get_grasped_object(env: UnisisBaseEnv) -> str | None:
    not_implemented("get_grasped_object")


def check_grasped(
    env: UnisisBaseEnv, object_name: str, link_name: str | None = None
) -> bool:
    not_implemented("check_grasped")


def open_gripper(env: UnisisBaseEnv) -> None:
    not_implemented("open_gripper")


def close_gripper(env: UnisisBaseEnv) -> None:
    not_implemented("close_gripper")
