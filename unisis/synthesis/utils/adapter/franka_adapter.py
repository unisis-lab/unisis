from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ..engines.grasp.geometry import to_numpy
from .base_adapter import RobotAdapter
from .genesis_adapter import GenesisAdapter


class GenesisFrankaAdapter(GenesisAdapter):
    """Genesis/Unisis Franka adapter for grasp-centric manipulation."""

    DEFAULT_JOINT_NAMES = (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
        "finger_joint1",
        "finger_joint2",
    )
    DEFAULT_EE_LINK_NAME = "hand"
    DEFAULT_FINGERS_DOF = (7, 8)
    DEFAULT_HAND_TO_GRASP_CENTER_LOCAL = (0.0, 0.0, 0.103)
    DEFAULT_GRIPPER_OPEN_WIDTH = 0.04
    DEFAULT_JOINT_KP = (4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100)
    DEFAULT_JOINT_KV = (450, 450, 350, 350, 200, 200, 200, 10, 10)
    DEFAULT_FORCE_LOWER = (-87, -87, -87, -87, -12, -12, -12, -100, -100)
    DEFAULT_FORCE_UPPER = (87, 87, 87, 87, 12, 12, 12, 100, 100)
    DEFAULT_GRASP_FORCE = (-3.0, -3.0)

    def plan_to_pose(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        open_width: float,
        attached_entity: Any | None = None,
        num_waypoints: int = 120,
    ) -> list[np.ndarray]:
        _ = (open_width, attached_entity)
        return self._ik_interpolation_plan(
            target_pos=target_pos,
            target_quat=target_quat,
            num_waypoints=num_waypoints,
            init_qpos=self.get_current_qpos(),
        )


class NewtonFrankaAdapter(RobotAdapter):
    """Deprecated Newton FR3 URDF adapter with simple IK interpolation planning."""

    JOINT_NAMES = (
        "fr3_joint1",
        "fr3_joint2",
        "fr3_joint3",
        "fr3_joint4",
        "fr3_joint5",
        "fr3_joint6",
        "fr3_joint7",
        "fr3_finger_joint1",
        "fr3_finger_joint2",
    )
    EE_CANDIDATES = (
        "fr3_hand",
        "fr3_hand_tcp",
        "fr3_link7",
        "fr3_leftfinger",
        "fr3_rightfinger",
    )

    def __init__(
        self,
        robot_entity: Any,
        *,
        ee_link_name: str = "fr3_hand",
        fingers_dof: list[int] | None = None,
        hand_to_grasp_center_local: Any | None = None,
        gripper_open_width: float = 0.04,
        joint_kp: Any | None = None,
        joint_kv: Any | None = None,
        force_lower: Any | None = None,
        force_upper: Any | None = None,
        grasp_force: Any | None = None,
        default_qpos: Any | None = None,
        joint_names: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        warnings.warn(
            "NewtonFrankaAdapter is deprecated and is no longer selected by YAML scene loading.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(robot_entity)
        self.ee_link_name = ee_link_name
        self.fingers_dof = fingers_dof or [7, 8]
        self.joint_names = tuple(joint_names or self.JOINT_NAMES)
        self.hand_to_grasp_center_local = np.asarray(
            hand_to_grasp_center_local
            if hand_to_grasp_center_local is not None
            else [0.0, 0.0, 0.103],
            dtype=np.float64,
        )
        self.gripper_open_width = float(gripper_open_width)
        self.joint_kp = (
            np.asarray(joint_kp, dtype=np.float32)
            if joint_kp is not None
            else np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100])
        )
        self.joint_kv = (
            np.asarray(joint_kv, dtype=np.float32)
            if joint_kv is not None
            else np.array([450, 450, 350, 350, 200, 200, 200, 10, 10])
        )
        self.force_lower = (
            np.asarray(force_lower, dtype=np.float32)
            if force_lower is not None
            else np.array([-87, -87, -87, -87, -12, -12, -12, -100, -100])
        )
        self.force_upper = (
            np.asarray(force_upper, dtype=np.float32)
            if force_upper is not None
            else np.array([87, 87, 87, 87, 12, 12, 12, 100, 100])
        )
        self.grasp_force = (
            np.asarray(grasp_force, dtype=np.float32)
            if grasp_force is not None
            else np.array([-3.0, -3.0], dtype=np.float32)
        )
        self.default_qpos = (
            np.asarray(default_qpos, dtype=np.float32)
            if default_qpos is not None
            else np.array(
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    self.gripper_open_width,
                    self.gripper_open_width,
                ],
                dtype=np.float32,
            )
        )
        self._joint_indices_cache: list[int] | None = None
        self._motion_joint_indices_cache: list[int] | None = None

    def get_ee_link_name(self) -> str:
        candidates = (self.ee_link_name, *self.EE_CANDIDATES)
        resolver = getattr(self.robot_entity, "resolve_preferred_link_name", None)
        if callable(resolver):
            return resolver(candidates, self.ee_link_name)
        return self.ee_link_name

    def get_hand_to_grasp_center_local(self) -> np.ndarray:
        return self.hand_to_grasp_center_local.copy()

    def get_default_open_width(self) -> float:
        return 2.0 * self.gripper_open_width

    def _opening_width_to_finger_qpos(self, opening_width: float) -> float:
        opening_width = float(
            np.clip(opening_width, 0.0, 2.0 * self.gripper_open_width)
        )
        return opening_width / 2.0

    def get_default_qpos(self) -> np.ndarray:
        return self.default_qpos.copy()

    def configure_robot(self) -> None:
        joint_indices = self._resolve_joint_indices()
        self.robot_entity.set_joint_gains(self.joint_kp, self.joint_kv, joint_indices)
        self.robot_entity.set_joint_force_range(
            self.force_lower,
            self.force_upper,
            joint_indices,
        )
        self.reset_to_default_pose(joint_indices=joint_indices)

    def reset_to_default_pose(self, joint_indices: list[int] | None = None) -> None:
        if joint_indices is None:
            joint_indices = self._resolve_joint_indices()
        default_qpos = self.get_default_qpos()
        self.robot_entity.set_dofs_position(default_qpos, joint_indices)
        self.robot_entity.control_joint_positions(default_qpos, joint_indices)

    def open_gripper(self, width: float | None = None) -> None:
        max_opening = 2.0 * self.gripper_open_width
        opening_width = max_opening if width is None else float(width)
        finger_qpos = self._opening_width_to_finger_qpos(opening_width)
        self.release_grasp_force()
        self.robot_entity.control_joint_positions(
            np.array([finger_qpos, finger_qpos], dtype=np.float32),
            self.fingers_dof,
        )

    def close_gripper(self, width: float | None = None) -> None:
        opening_width = 0.0 if width is None else float(width)
        finger_qpos = self._opening_width_to_finger_qpos(opening_width)
        self.robot_entity.control_joint_positions(
            np.array([finger_qpos, finger_qpos], dtype=np.float32),
            self.fingers_dof,
        )

    def apply_grasp_force(self, grasp_force: Any | None = None) -> None:
        force = (
            self.grasp_force
            if grasp_force is None
            else np.asarray(grasp_force, dtype=np.float32)
        )
        try:
            self.robot_entity.control_joint_forces(force, self.fingers_dof)
        except NotImplementedError:
            warnings.warn(
                "Newton Franka does not support gripper force control; using position hold only.",
                UserWarning,
                stacklevel=2,
            )

    def release_grasp_force(self) -> None:
        try:
            self.robot_entity.control_joint_forces(
                np.zeros(2, dtype=np.float32),
                self.fingers_dof,
            )
        except NotImplementedError:
            pass

    def _resolve_joint_indices(self) -> list[int]:
        if self._joint_indices_cache is not None:
            return list(self._joint_indices_cache)
        joint_indices = self.robot_entity.get_joint_indices(list(self.joint_names))
        if not joint_indices:
            joint_indices = list(range(len(self.joint_kp)))
        self._joint_indices_cache = list(joint_indices)
        return joint_indices

    def _resolve_motion_joint_indices(self) -> list[int]:
        if self._motion_joint_indices_cache is None:
            self._motion_joint_indices_cache = [
                joint_idx
                for joint_idx in self._resolve_joint_indices()
                if joint_idx not in self.fingers_dof
            ]
        return list(self._motion_joint_indices_cache)

    def control_motion_qpos(self, target_qpos: Any) -> None:
        qpos = to_numpy(target_qpos).reshape(-1)
        motion_joint_indices = self._resolve_motion_joint_indices()
        if qpos.shape[0] < len(motion_joint_indices):
            raise ValueError(
                "Target qpos does not contain enough motion joint values for Franka."
            )
        self.robot_entity.control_joint_positions(
            qpos[motion_joint_indices],
            motion_joint_indices,
        )

    def get_motion_joint_indices(self) -> list[int] | None:
        return self._resolve_motion_joint_indices()

    def resolve_joint_index(self, joint_name: str) -> int:
        joint_indices = self.robot_entity.get_joint_indices([joint_name])
        if joint_indices:
            return int(joint_indices[0])
        try:
            return int(self.joint_names.index(joint_name))
        except ValueError as exc:
            raise ValueError(f"Unknown joint name {joint_name!r}.") from exc

    def plan_to_pose(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        open_width: float,
        attached_entity: Any | None = None,
        num_waypoints: int = 120,
    ) -> list[np.ndarray]:
        current_pos, _ = self.get_ee_pose()
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(-1)
        target_quat = np.asarray(target_quat, dtype=np.float64).reshape(-1)
        current_qpos = self.get_current_qpos()
        if current_qpos.size == 0:
            raise RuntimeError("Robot does not expose current joint positions.")

        travel_dist = np.linalg.norm(target_pos - current_pos)
        step_count = max(2, min(num_waypoints, int(np.ceil(travel_dist / 0.01)) + 1))
        path: list[np.ndarray] = []
        q_seed = current_qpos.copy()
        for alpha in np.linspace(0.0, 1.0, step_count + 1)[1:]:
            waypoint_pos = current_pos + alpha * (target_pos - current_pos)
            q_seed = self._solve_ik(
                target_pos=waypoint_pos,
                target_quat=target_quat,
                init_qpos=q_seed,
            )
            path.append(q_seed.copy())
        return path

    def _solve_ik(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        init_qpos: Any | None = None,
        pos_tol: float | None = None,
        rot_tol: float | None = None,
    ) -> np.ndarray:
        _ = (pos_tol, rot_tol)
        result = self.robot_entity.inverse_kinematics(
            list(np.asarray(target_pos, dtype=np.float64).reshape(-1)),
            self.get_ee_link_name(),
            list(np.asarray(target_quat, dtype=np.float64).reshape(-1)),
            init_qpos=init_qpos,
            max_iterations=24,
            ik_iterations=24,
        )
        qpos = result[0] if isinstance(result, tuple) else result
        return np.asarray(qpos, dtype=np.float64).reshape(-1)

    def solve_ik_to_pose(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        init_qpos: Any | None = None,
        pos_tol: float | None = None,
        rot_tol: float | None = None,
    ) -> np.ndarray:
        return self._solve_ik(
            target_pos=target_pos,
            target_quat=target_quat,
            init_qpos=init_qpos,
            pos_tol=pos_tol,
            rot_tol=rot_tol,
        )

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
        current_pos, _ = self.get_ee_pose()
        current_qpos = self.get_current_qpos()
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(-1)
        target_quat = np.asarray(target_quat, dtype=np.float64).reshape(-1)
        if current_qpos.size == 0:
            raise RuntimeError("Robot does not expose current joint positions.")

        travel_dist = np.linalg.norm(target_pos - current_pos)
        num_steps = max(2, int(np.ceil(travel_dist / step_size)))
        qpos_goal = current_qpos.copy()
        path: list[np.ndarray] = []
        for alpha in np.linspace(0.0, 1.0, num_steps + 1)[1:]:
            waypoint_pos = current_pos + alpha * (target_pos - current_pos)
            qpos_goal = self._solve_ik(
                target_pos=waypoint_pos,
                target_quat=target_quat,
                init_qpos=qpos_goal,
                pos_tol=pos_tol,
                rot_tol=rot_tol,
            )
            path.append(qpos_goal.copy())
        return path
