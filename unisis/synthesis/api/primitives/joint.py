from __future__ import annotations

from typing import Any

import numpy as np

from ...env.base_env import UnisisBaseEnv
from ..control import execute_joint_path

__all__ = ["move_joint_pose", "move_joint_relative_pose"]


def move_joint_pose(
    env: UnisisBaseEnv,
    joint_targets: dict[str, float],
    *,
    num_waypoints: int = 20,
    control_mode: str = "position",
) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    current_qpos = np.asarray(
        robot_adapter.get_current_qpos(), dtype=np.float64
    ).reshape(-1)
    target_qpos = current_qpos.copy()

    resolved_targets: dict[str, float] = {}
    for joint_name, joint_value in joint_targets.items():
        joint_index = _resolve_joint_index(robot_adapter, joint_name)
        target_qpos[joint_index] = float(joint_value)
        resolved_targets[joint_name] = float(joint_value)

    path = _interpolate_joint_path(
        current_qpos,
        target_qpos,
        num_waypoints=max(1, int(num_waypoints)),
    )
    execution = execute_joint_path(
        env,
        path,
        control_mode=control_mode,
    )
    return {
        "path": path,
        "joint_targets": resolved_targets,
        "target_qpos": target_qpos,
        "control_mode": control_mode,
        **execution,
    }


def move_joint_relative_pose(
    env: UnisisBaseEnv,
    joint_deltas: dict[str, float],
    *,
    num_waypoints: int = 20,
    control_mode: str = "position",
) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    current_qpos = np.asarray(
        robot_adapter.get_current_qpos(), dtype=np.float64
    ).reshape(-1)
    joint_targets: dict[str, float] = {}

    for joint_name, joint_delta in joint_deltas.items():
        joint_index = _resolve_joint_index(robot_adapter, joint_name)
        joint_targets[joint_name] = float(
            current_qpos[joint_index] + float(joint_delta)
        )

    return move_joint_pose(
        env,
        joint_targets,
        num_waypoints=num_waypoints,
        control_mode=control_mode,
    )


def _resolve_joint_index(robot_adapter: Any, joint_name: str) -> int:
    resolver = getattr(robot_adapter, "resolve_joint_index", None)
    if callable(resolver):
        return int(resolver(joint_name))

    joint_names = getattr(robot_adapter, "joint_names", None)
    if joint_names is not None:
        try:
            return int(tuple(joint_names).index(joint_name))
        except ValueError as exc:
            raise ValueError(f"Unknown joint name {joint_name!r}.") from exc

    raise NotImplementedError(
        f"{robot_adapter.__class__.__name__} does not support joint-name resolution."
    )


def _interpolate_joint_path(
    start_qpos: np.ndarray,
    target_qpos: np.ndarray,
    *,
    num_waypoints: int,
) -> list[np.ndarray]:
    if num_waypoints <= 1:
        return [target_qpos.copy()]

    path: list[np.ndarray] = []
    for alpha in np.linspace(0.0, 1.0, num_waypoints + 1)[1:]:
        waypoint = start_qpos + alpha * (target_qpos - start_qpos)
        path.append(waypoint.copy())
    return path
