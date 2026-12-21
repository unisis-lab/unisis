"""Manipulation task environments, robot adapters, primitives, and planning engines."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .adapters import (
        GenesisAdapter,
        GenesisFrankaAdapter,
        GenesisR5aAdapter,
        GenesisRealbot29Adapter,
        GenesisRizon4Adapter,
        NewtonFrankaAdapter,
        RobotAdapter,
    )
    from .api import (
        approach_articulation,
        check_grasped,
        close_gripper,
        compute_distance,
        compute_reward,
        compute_success,
        describe_robot_telemetry,
        execute_articulation,
        execute_joint_path,
        format_robot_telemetry_schema_for_log,
        format_robot_telemetry_values_for_log,
        get_bounding_box,
        get_eef_pose,
        get_grasped_object,
        get_joint_limit,
        get_joint_state,
        get_link_bounding_box,
        get_link_pose,
        get_object_orientation,
        get_object_pose,
        get_object_position,
        get_robot_telemetry,
        get_site_bounding_box,
        get_site_pose,
        get_task_observation,
        grasp_object,
        grasp_object_link,
        has_collision,
        is_closed,
        is_grasped,
        is_in_bbox,
        is_in_contact,
        is_in_region,
        is_in_site_region,
        is_inside,
        is_on_top_of,
        is_open,
        is_turned_on,
        move_joint_pose,
        move_joint_relative_pose,
        move_relative_pose,
        move_to_contact,
        move_to_pose,
        open_gripper,
        put_into_region,
        put_on_region,
        servo_to_ee_pose,
    )
    from .env import BaseEnvConfig, ReplayEnv, UnisisBaseEnv

_ADAPTER_EXPORTS = frozenset(
    {
        "GenesisAdapter",
        "GenesisFrankaAdapter",
        "GenesisR5aAdapter",
        "GenesisRealbot29Adapter",
        "GenesisRizon4Adapter",
        "NewtonFrankaAdapter",
        "RobotAdapter",
    }
)
_ENV_EXPORTS = frozenset({"BaseEnvConfig", "ReplayEnv", "UnisisBaseEnv"})

__all__ = [
    "approach_articulation",
    "GenesisFrankaAdapter",
    "GenesisAdapter",
    "GenesisR5aAdapter",
    "GenesisRealbot29Adapter",
    "GenesisRizon4Adapter",
    "NewtonFrankaAdapter",
    "BaseEnvConfig",
    "ReplayEnv",
    "RobotAdapter",
    "UnisisBaseEnv",
    "check_grasped",
    "close_gripper",
    "compute_distance",
    "compute_reward",
    "compute_success",
    "execute_articulation",
    "execute_joint_path",
    "get_bounding_box",
    "describe_robot_telemetry",
    "format_robot_telemetry_schema_for_log",
    "format_robot_telemetry_values_for_log",
    "get_eef_pose",
    "get_grasped_object",
    "get_robot_telemetry",
    "get_joint_limit",
    "get_joint_state",
    "get_link_bounding_box",
    "get_link_pose",
    "get_object_orientation",
    "get_object_pose",
    "get_object_position",
    "get_site_bounding_box",
    "get_site_pose",
    "get_task_observation",
    "grasp_object",
    "grasp_object_link",
    "has_collision",
    "is_closed",
    "is_grasped",
    "is_in_bbox",
    "is_in_contact",
    "is_in_region",
    "is_in_site_region",
    "is_inside",
    "is_on_top_of",
    "is_open",
    "is_turned_on",
    "move_joint_pose",
    "move_joint_relative_pose",
    "move_to_contact",
    "move_relative_pose",
    "move_to_pose",
    "open_gripper",
    "put_into_region",
    "put_on_region",
    "servo_to_ee_pose",
]
_API_EXPORTS = frozenset(__all__) - _ADAPTER_EXPORTS - _ENV_EXPORTS


def __getattr__(name: str) -> Any:
    if name in _ADAPTER_EXPORTS:
        module = import_module(".adapters", __name__)
    elif name in _ENV_EXPORTS:
        module = import_module(".env", __name__)
    elif name in _API_EXPORTS:
        module = import_module(".api", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value
