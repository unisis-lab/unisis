from __future__ import annotations

import numpy as np

from ...engines.grasp.geometry import to_numpy
from ...env.base_env import UnisisBaseEnv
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


def _contacts_have_any(contacts) -> bool:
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
                return len(geom_a) > 0
            except TypeError:
                return bool(geom_a)
        return False
    try:
        return len(contacts) > 0
    except TypeError:
        return bool(contacts)


def _robot_links_in_contact(
    env: UnisisBaseEnv,
    object_name: str,
    *,
    link_names: list[str] | tuple[str, ...],
) -> bool:
    obj = env.resolve_backend_entity(env.require_entity(object_name))
    robot_adapter = env.require_robot_adapter()
    robot = robot_adapter.get_backend_robot()
    if not hasattr(obj, "get_contacts") or not hasattr(robot, "get_link"):
        return False

    contact_link_indices: set[int] = set()
    for link_name in link_names:
        try:
            link = robot.get_link(str(link_name))
        except Exception:
            link = None
        if link is not None and hasattr(link, "idx"):
            contact_link_indices.add(int(link.idx))
    if not contact_link_indices:
        return False

    contacts = obj.get_contacts(with_entity=robot, exclude_self_contact=False)
    if not _contacts_have_any(contacts):
        return False
    if not isinstance(contacts, dict):
        return True

    link_a = to_numpy(contacts.get("link_a", []))
    link_b = to_numpy(contacts.get("link_b", []))
    if link_a.size == 0 and link_b.size == 0:
        return True

    valid_mask = contacts.get("valid_mask")
    if valid_mask is not None:
        valid = np.asarray(to_numpy(valid_mask), dtype=bool).reshape(-1)
    else:
        valid = np.ones(max(link_a.size, link_b.size), dtype=bool)

    link_a_flat = np.asarray(link_a).reshape(-1)
    link_b_flat = np.asarray(link_b).reshape(-1)
    contact_links = np.asarray(sorted(contact_link_indices))
    link_contact = np.isin(link_a_flat, contact_links) | np.isin(
        link_b_flat, contact_links
    )
    if valid.shape != link_contact.shape:
        valid = np.resize(valid, link_contact.shape)
    return bool(np.any(valid & link_contact))


def is_gripper_in_contact(
    env: UnisisBaseEnv,
    object_name: str,
    *,
    link_names: list[str] | tuple[str, ...] | None = None,
) -> bool:
    """Return whether any gripper contact link is touching the named object."""
    robot_adapter = env.require_robot_adapter()

    if link_names is None:
        link_names = tuple(getattr(robot_adapter, "FINGER_TIP_LINK_NAMES", ()))
    if not link_names:
        link_names = (robot_adapter.get_ee_link_name(),)

    return _robot_links_in_contact(env, object_name, link_names=tuple(link_names))


def is_ee_link_in_contact(env: UnisisBaseEnv, object_name: str) -> bool:
    """Return whether the robot end-effector link is touching the named object."""
    robot_adapter = env.require_robot_adapter()
    return _robot_links_in_contact(
        env,
        object_name,
        link_names=(robot_adapter.get_ee_link_name(),),
    )


def check_grasped(
    env: UnisisBaseEnv, object_name: str, link_name: str | None = None
) -> bool:
    not_implemented("check_grasped")


def is_grasped(
    env: UnisisBaseEnv, object_name: str, link_name: str | None = None
) -> bool:
    not_implemented("is_grasped")
