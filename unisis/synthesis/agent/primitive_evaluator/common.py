from __future__ import annotations

from typing import Any

import numpy as np

from unisis.synthesis.utils import UnisisBaseEnv
from unisis.synthesis.utils.api.queries.state_queries import (
    get_eef_pose,
    get_object_position,
)


def as_xyz(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1)[:3]


def object_ee_positions(
    env: UnisisBaseEnv, object_name: str
) -> tuple[np.ndarray, np.ndarray]:
    obj_pos = as_xyz(get_object_position(env, object_name))
    ee_pos = as_xyz(get_eef_pose(env)[0])
    return obj_pos, ee_pos


def object_ee_distance(env: UnisisBaseEnv, object_name: str) -> float:
    obj_pos, ee_pos = object_ee_positions(env, object_name)
    return float(np.linalg.norm(obj_pos - ee_pos))


def object_ee_xy_distance(env: UnisisBaseEnv, object_name: str) -> float:
    """Horizontal EE-to-object-center distance for top-down checks."""
    obj_pos, ee_pos = object_ee_positions(env, object_name)
    return float(np.linalg.norm(obj_pos[:2] - ee_pos[:2]))
