from __future__ import annotations

from typing import Any

import numpy as np

from ..engines.grasp.geometry import quat_to_rotmat_wxyz


class RobotAdapter:
    """Unified robot control interface for synthesis APIs."""

    def __init__(self, robot_entity: Any) -> None:
        self.robot_entity = robot_entity

    def configure_robot(self) -> None:
        """Apply robot-specific defaults after the scene has been built."""

    def get_backend_robot(self) -> Any:
        backend_entity = getattr(self.robot_entity, "backend_entity", None)
        return backend_entity if backend_entity is not None else self.robot_entity

    def get_current_qpos(self) -> np.ndarray:
        """Current controllable joint positions in adapter order."""
        if hasattr(self.robot_entity, "get_dof_positions"):
            qpos = self.robot_entity.get_dof_positions(None)
            return np.asarray(qpos, dtype=np.float64).reshape(-1)
        return np.array([], dtype=np.float64)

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
        return self.robot_entity.get_link(self.get_ee_link_name())

    def get_ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Current end-effector pose in world coordinates."""
        pos, quat = self.robot_entity.get_link_pose(self.get_ee_link_name())
        return (
            np.asarray(pos, dtype=np.float64).reshape(-1),
            np.asarray(quat, dtype=np.float64).reshape(-1),
        )

    def get_hand_to_grasp_center_local(self) -> np.ndarray:
        raise NotImplementedError

    def hand_pose_to_grasp_center(
        self,
        hand_pos: Any,
        hand_quat: Any,
    ) -> np.ndarray:
        """World position of the fingertip-middle / grasp-center alignment point."""
        hand_rotmat = quat_to_rotmat_wxyz(hand_quat)
        return (
            np.asarray(hand_pos, dtype=np.float64).reshape(3)
            + hand_rotmat @ self.get_hand_to_grasp_center_local()
        )

    def grasp_center_to_hand_pose(
        self,
        grasp_center_pos: Any,
        grasp_quat: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Default grasp-frame convention: hand local +Z points from the hand
        # frame toward the grasp center, and local +Y follows the gripper
        # closing axis. Adapters whose EE link uses a different frame (for
        # example, a wrist link whose tool direction is local +X) should
        # override this method and convert the grasp frame into the EE frame.
        hand_rotmat = quat_to_rotmat_wxyz(grasp_quat)
        hand_pos = (
            np.asarray(grasp_center_pos, dtype=np.float64)
            - hand_rotmat @ self.get_hand_to_grasp_center_local()
        )
        return hand_pos, np.asarray(grasp_quat, dtype=np.float64)

    def get_default_open_width(self) -> float:
        raise NotImplementedError

    def get_gripper_opening(self) -> float:
        """Measured total fingertip opening in meters, using this robot's joint mapping."""
        raise NotImplementedError

    def get_grasp_budget(self) -> int:
        return 24

    def open_gripper(self, width: float | None = None) -> None:
        """Open the gripper, optionally stopping at a target opening span.

        ``width`` is the total fingertip opening in meters (same convention as
        ``GraspCandidate.width``). ``None`` opens fully. Adapters map this span
        to robot-specific joint targets internally.
        """
        raise NotImplementedError

    def close_gripper(self, width: float | None = None) -> None:
        """Close the gripper, optionally stopping at a target opening span.

        ``width`` is the total fingertip opening in meters (same convention as
        ``GraspCandidate.width``). ``None`` means fully closed. Adapters map
        this span to robot-specific joint targets internally.
        """
        raise NotImplementedError

    def apply_grasp_force(self, grasp_force: Any | None = None) -> None:
        """Apply a sustained grasp force after the gripper has mostly closed."""
        raise NotImplementedError

    def release_grasp_force(self) -> None:
        """Clear any sustained grasp force before opening the gripper."""

    def control_motion_qpos(self, target_qpos: Any) -> None:
        """Control the robot motion joints while leaving gripper handling to the adapter."""
        self.robot_entity.control_joint_positions(target_qpos)

    def control_motion_qpos_qvel(self, target_qpos: Any, target_qvel: Any) -> None:
        """Control the robot motion joints with position and velocity targets."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support position-velocity control."
        )

    def get_motion_joint_indices(self) -> list[int] | None:
        """DOF indices controlled by control_motion_qpos, or None when all are controlled."""
        return None

    def resolve_joint_index(self, joint_name: str) -> int:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support joint-name resolution."
        )

    def solve_ik_to_pose(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        init_qpos: Any | None = None,
        pos_tol: float | None = None,
        rot_tol: float | None = None,
        max_samples: int | None = None,
    ) -> np.ndarray:
        raise NotImplementedError

    def plan_to_pose(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        open_width: float,
        attached_entity: Any | None = None,
        num_waypoints: int = 100,
    ) -> list[np.ndarray]:
        raise NotImplementedError

    def cartesian_push_to_pose(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        open_width: float,
        step_size: float = 0.004,
        pos_tol: float | None = None,
        rot_tol: float | None = None,
    ) -> list[np.ndarray]:
        raise NotImplementedError
