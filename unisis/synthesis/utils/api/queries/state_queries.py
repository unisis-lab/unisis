from __future__ import annotations

from typing import Any

from ...base_env import UnisisBaseEnv
from ..common import not_implemented


def get_object_pose(env: UnisisBaseEnv, name: str) -> tuple[Any, Any]:
    entity = env.require_entity(name)
    return entity.get_pose()


def get_object_position(env: UnisisBaseEnv, name: str) -> Any:
    pos, _ = get_object_pose(env, name)
    return pos


def get_object_orientation(env: UnisisBaseEnv, name: str) -> Any:
    _, quat = get_object_pose(env, name)
    return quat


def get_link_pose(
    env: UnisisBaseEnv, object_name: str, link_name: str
) -> tuple[Any, Any]:
    entity = env.require_entity(object_name)
    return entity.get_link_pose(link_name)


def get_site_pose(
    env: UnisisBaseEnv, object_name: str, site_name: str
) -> tuple[Any, Any]:
    not_implemented("get_site_pose")


def get_joint_state(env: UnisisBaseEnv, object_name: str, joint_name: str) -> Any:
    entity = env.require_entity(object_name)
    return entity.get_joint_state_value(joint_name)


def get_joint_limit(
    env: UnisisBaseEnv, object_name: str, joint_name: str
) -> tuple[Any, Any]:
    entity = env.require_entity(object_name)
    return entity.get_joint_limit_value(joint_name)


def get_eef_pose(env: UnisisBaseEnv) -> tuple[Any, Any]:
    not_implemented("get_eef_pose")


def get_grasped_object(env: UnisisBaseEnv) -> str | None:
    not_implemented("get_grasped_object")
