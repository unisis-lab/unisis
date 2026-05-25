from __future__ import annotations

import json
from typing import Any

import numpy as np

from ..base_env import UnisisBaseEnv
from ..grasp.geometry import to_numpy

# World-frame end-effector pose + gripper opening (meters).
EE_DIMENSION_SCHEMA: dict[str, dict[str, str]] = {
    "x": {"kind": "position", "unit": "m", "frame": "world"},
    "y": {"kind": "position", "unit": "m", "frame": "world"},
    "z": {"kind": "position", "unit": "m", "frame": "world"},
    "qw": {"kind": "orientation", "unit": "unitless", "frame": "world", "format": "quat_wxyz"},
    "qx": {"kind": "orientation", "unit": "unitless", "frame": "world", "format": "quat_wxyz"},
    "qy": {"kind": "orientation", "unit": "unitless", "frame": "world", "format": "quat_wxyz"},
    "qz": {"kind": "orientation", "unit": "unitless", "frame": "world", "format": "quat_wxyz"},
    "gripper_width": {"kind": "gripper", "unit": "m", "frame": "robot"},
}


def describe_robot_telemetry(
    env: UnisisBaseEnv | None = None,
    *,
    adapters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Schema for every registered robot: one end-effector per robot adapter.

    Returns a list of dicts, each with robot name, end-effector link, and dimension metadata.
    """
    resolved = _resolve_adapters(env, adapters)
    if not resolved:
        return []

    out: list[dict[str, Any]] = []
    for robot_name in sorted(resolved.keys()):
        adapter = resolved[robot_name]
        ee_link = adapter.get_ee_link_name()
        out.append(
            {
                "robot": robot_name,
                "end_effector": ee_link,
                "dimensions": dict(EE_DIMENSION_SCHEMA),
            }
        )
    return out


def get_robot_telemetry(
    env: UnisisBaseEnv | None = None,
    *,
    adapters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Current values for every registered robot end-effector."""
    resolved = _resolve_adapters(env, adapters)
    if not resolved:
        return []

    out: list[dict[str, Any]] = []
    for robot_name in sorted(resolved.keys()):
        adapter = resolved[robot_name]
        pos, quat = adapter.get_ee_pose()
        pos = np.asarray(pos, dtype=np.float64).reshape(3)
        quat = np.asarray(quat, dtype=np.float64).reshape(4)
        gripper_width = _read_gripper_width(adapter)

        out.append(
            {
                "robot": robot_name,
                "end_effector": adapter.get_ee_link_name(),
                "values": {
                    "x": float(pos[0]),
                    "y": float(pos[1]),
                    "z": float(pos[2]),
                    "qw": float(quat[0]),
                    "qx": float(quat[1]),
                    "qy": float(quat[2]),
                    "qz": float(quat[3]),
                    "gripper_width": gripper_width,
                },
            }
        )
    return out


def _resolve_adapters(
    env: UnisisBaseEnv | None,
    adapters: dict[str, Any] | None,
) -> dict[str, Any]:
    if adapters is not None:
        return adapters
    if env is None:
        return {}
    return getattr(env, "robot_adapters_by_name", None) or {}


def get_eef_pose(env: UnisisBaseEnv, robot_name: str | None = None) -> tuple[Any, Any]:
    """Default or named robot end-effector pose (position, quaternion wxyz)."""
    adapter = (
        env.require_robot_adapter()
        if robot_name is None
        else env.get_robot_adapter(robot_name)
    )
    if adapter is None:
        raise KeyError(f"Robot adapter {robot_name!r} was not found.")
    return adapter.get_ee_pose()


def format_robot_telemetry_schema_for_log(schema: list[dict[str, Any]]) -> str:
    return "robot_telemetry_schema: " + json.dumps(schema, ensure_ascii=False)


def format_robot_telemetry_values_for_log(samples: list[dict[str, Any]]) -> str:
    return "robot_telemetry: " + json.dumps(samples, ensure_ascii=False)


def _read_gripper_width(adapter: Any) -> float:
    qpos = to_numpy(adapter.get_current_qpos()).reshape(-1)
    if qpos.size == 0:
        return 0.0

    fingers_dof = getattr(adapter, "fingers_dof", None)
    if fingers_dof:
        indices = [int(i) for i in fingers_dof if 0 <= int(i) < qpos.size]
        if indices:
            return float(np.mean(qpos[indices]))

    return float(qpos[-1])


def get_grasped_object(env: UnisisBaseEnv) -> str | None:
    from .common import not_implemented

    not_implemented("get_grasped_object")


def check_grasped(
    env: UnisisBaseEnv, object_name: str, link_name: str | None = None
) -> bool:
    from .common import not_implemented

    not_implemented("check_grasped")
