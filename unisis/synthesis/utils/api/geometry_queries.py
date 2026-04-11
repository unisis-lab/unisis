from __future__ import annotations

from typing import Any

from ..base_env import UnisisBaseEnv
from .common import not_implemented


def get_bounding_box(env: UnisisBaseEnv, name: str) -> tuple[Any, Any]:
    not_implemented("get_bounding_box")


def get_link_bounding_box(
    env: UnisisBaseEnv, object_name: str, link_name: str
) -> tuple[Any, Any]:
    not_implemented("get_link_bounding_box")


def is_in_bbox(env: UnisisBaseEnv, position: Any, bbox_min: Any, bbox_max: Any) -> bool:
    not_implemented("is_in_bbox")


def compute_distance(env: UnisisBaseEnv, a: Any, b: Any) -> float:
    not_implemented("compute_distance")


def is_on_top_of(env: UnisisBaseEnv, object_a: str, object_b: str) -> bool:
    not_implemented("is_on_top_of")


def is_inside(env: UnisisBaseEnv, object_a: str, object_b: str) -> bool:
    not_implemented("is_inside")
