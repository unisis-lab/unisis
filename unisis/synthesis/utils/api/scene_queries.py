from __future__ import annotations

from typing import Any

import numpy as np

from ..base_env import UnisisBaseEnv
from ..grasp.geometry import to_numpy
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


def has_collision(env: UnisisBaseEnv, object_name: str) -> bool:
    entity = env.require_entity(object_name)
    backend_entity = env.resolve_backend_entity(entity)
    if not hasattr(backend_entity, "detect_collision"):
        return False
    try:
        return bool(backend_entity.detect_collision())
    except Exception:
        return False


def is_in_contact(
    env: UnisisBaseEnv,
    object_a_name: str,
    object_b_name: str,
) -> bool:
    entity_a = env.require_entity(object_a_name)
    entity_b = env.require_entity(object_b_name)
    backend_a = env.resolve_backend_entity(entity_a)
    backend_b = env.resolve_backend_entity(entity_b)
    if not hasattr(backend_a, "get_contacts"):
        return False
    try:
        contacts = backend_a.get_contacts(
            with_entity=backend_b,
            exclude_self_contact=False,
        )
    except Exception:
        return False
    if contacts is None:
        return False
    if isinstance(contacts, dict):
        if "valid_mask" in contacts:
            valid_mask = to_numpy(contacts["valid_mask"])
            try:
                return bool(np.any(valid_mask))
            except Exception:
                return bool(valid_mask)
        if "geom_a" in contacts:
            geom_a = to_numpy(contacts["geom_a"])
            try:
                if len(geom_a) == 0:
                    return False
            except Exception:
                return bool(geom_a)
            return True
        return False
    try:
        return len(contacts) > 0
    except TypeError:
        return bool(contacts)
