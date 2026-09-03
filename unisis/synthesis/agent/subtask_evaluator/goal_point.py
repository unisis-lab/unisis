from __future__ import annotations

from typing import Any

import numpy as np

from unisis.synthesis.utils.engines.grasp.geometry import rotmat_to_quat_wxyz

_DEFAULT_GOAL_HALF_SIZE = (0.1, 0.1, 0.1)


def _parse_xyz(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    try:
        values = np.asarray(raw, dtype=np.float64).reshape(-1)[:3]
    except (TypeError, ValueError):
        return None
    if values.shape != (3,):
        return None
    return [float(x) for x in values]


def build_goal_point_region(resolved: dict[str, Any]) -> dict[str, Any] | None:
    """Build a tight oriented box region from subgoal resolved goal_point fields."""
    goal_point = _parse_xyz(resolved.get("goal_point"))
    if goal_point is None:
        return None

    goal_half_size = _parse_xyz(resolved.get("goal_half_size"))
    if goal_half_size is None:
        goal_half_size = list(_DEFAULT_GOAL_HALF_SIZE)

    center_pos = np.asarray(goal_point, dtype=np.float64)
    half_size = np.asarray(goal_half_size, dtype=np.float64)
    quat_wxyz = rotmat_to_quat_wxyz(np.eye(3, dtype=np.float64))

    return {
        "center_pos": center_pos,
        "quat_wxyz": quat_wxyz,
        "half_size": half_size,
        "source": "subtask_goal_point",
        "label": "goal_point",
        "check_method": "subtask_goal_point",
        "metadata": {
            "goal_point": goal_point,
            "goal_half_size": goal_half_size,
        },
    }
