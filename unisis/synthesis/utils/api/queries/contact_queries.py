from __future__ import annotations

import numpy as np

from ...base_env import UnisisBaseEnv
from ...engines.grasp.geometry import to_numpy
from ..common import not_implemented


def has_collision(env: UnisisBaseEnv, object_name: str) -> bool:
    entity = env.require_entity(object_name)
    return bool(entity.has_collision())


def is_in_contact(
    env: UnisisBaseEnv,
    object_a_name: str,
    object_b_name: str,
) -> bool:
    entity_a = env.require_entity(object_a_name)
    entity_b = env.require_entity(object_b_name)
    contacts = entity_a.get_contacts_with(entity_b)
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


def check_grasped(
    env: UnisisBaseEnv, object_name: str, link_name: str | None = None
) -> bool:
    not_implemented("check_grasped")


def is_grasped(
    env: UnisisBaseEnv, object_name: str, link_name: str | None = None
) -> bool:
    not_implemented("is_grasped")
