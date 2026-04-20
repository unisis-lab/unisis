from __future__ import annotations

from typing import Any

import numpy as np


class RobotAdapter:
    """Unified robot control interface for synthesis APIs."""

    def __init__(self, robot_entity: Any) -> None:
        self.robot_entity = robot_entity

    def configure_robot(self) -> None:
        """Apply robot-specific defaults after the scene has been built."""

    def get_backend_robot(self) -> Any:
        backend_entity = getattr(self.robot_entity, "backend_entity", None)
        return backend_entity if backend_entity is not None else self.robot_entity

    def get_default_qpos(self) -> np.ndarray | None:
        """Return a robot-specific default joint configuration if available."""
        return None

    def reset_to_default_pose(self) -> None:
        """Hard-reset the robot to its default joint configuration when provided."""
        default_qpos = self.get_default_qpos()
        if default_qpos is None:
            return

        if hasattr(self.robot_entity, "set_dofs_position"):
            self.robot_entity.set_dofs_position(default_qpos)
            return

        backend_robot = self.get_backend_robot()
        if hasattr(backend_robot, "set_dofs_position"):
            backend_robot.set_dofs_position(default_qpos)

    def get_ee_link_name(self) -> str:
        raise NotImplementedError

    def get_ee_link(self) -> Any:
        return self.get_backend_robot().get_link(self.get_ee_link_name())

    def get_hand_to_grasp_center_local(self) -> np.ndarray:
        raise NotImplementedError

    def get_default_open_width(self) -> float:
        raise NotImplementedError

    def get_grasp_budget(self) -> int:
        return 24

    def open_gripper(self, width: float | None = None) -> None:
        raise NotImplementedError

    def close_gripper(self) -> None:
        raise NotImplementedError

    def apply_grasp_force(self, grasp_force: Any | None = None) -> None:
        """Apply a sustained grasp force after the gripper has mostly closed."""
        raise NotImplementedError

    def control_motion_qpos(self, target_qpos: Any) -> None:
        """Control the robot motion joints while leaving gripper handling to the adapter."""
        self.get_backend_robot().control_dofs_position(target_qpos)

    def plan_to_pose(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        open_width: float,
        attached_entity: Any | None = None,
        num_waypoints: int = 120,
    ) -> list[np.ndarray]:
        raise NotImplementedError

    def cartesian_push_to_pose(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        open_width: float,
        step_size: float = 0.004,
        settle_steps: int = 6,
    ) -> list[np.ndarray]:
        raise NotImplementedError
