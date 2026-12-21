from __future__ import annotations

from typing import Any

from ...env.base_env import UnisisBaseEnv
from ..common import not_implemented


def get_bounding_box(env: UnisisBaseEnv, name: str) -> tuple[Any, Any]:
    not_implemented("get_bounding_box")


def get_link_bounding_box(
    env: UnisisBaseEnv, object_name: str, link_name: str
) -> tuple[Any, Any]:
    not_implemented("get_link_bounding_box")


def get_site_bounding_box(
    env: UnisisBaseEnv, object_name: str, site_name: str
) -> tuple[Any, Any]:
    not_implemented("get_site_bounding_box")


def is_in_bbox(env: UnisisBaseEnv, position: Any, bbox_min: Any, bbox_max: Any) -> bool:
    not_implemented("is_in_bbox")


def compute_distance(env: UnisisBaseEnv, a: Any, b: Any) -> float:
    not_implemented("compute_distance")
