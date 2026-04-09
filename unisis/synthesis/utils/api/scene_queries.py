from __future__ import annotations

from typing import Any

from ..base_env import UnisisBaseEnv
from .common import not_implemented


def get_object_pose(env: UnisisBaseEnv, name: str) -> tuple[Any, Any]:
    not_implemented("get_object_pose")


def get_object_position(env: UnisisBaseEnv, name: str) -> Any:
    not_implemented("get_object_position")


def get_object_orientation(env: UnisisBaseEnv, name: str) -> Any:
    not_implemented("get_object_orientation")


def get_link_pose(
    env: UnisisBaseEnv, object_name: str, link_name: str
) -> tuple[Any, Any]:
    not_implemented("get_link_pose")


def get_joint_state(env: UnisisBaseEnv, object_name: str, joint_name: str) -> Any:
    not_implemented("get_joint_state")


def get_joint_limit(
    env: UnisisBaseEnv, object_name: str, joint_name: str
) -> tuple[Any, Any]:
    not_implemented("get_joint_limit")
