from __future__ import annotations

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


class NewtonFrankaAdapter(RobotAdapter):
    """Newton Panda MJCF / FR3 URDF control using authored hand frames.

    Joint vectors returned by IK and feedback use entity-local DOF order. Robot
    defaults use the declared seven arm joints followed by the two fingers.
    Joint names are resolved after build, without an index-based fallback.
    """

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
    PANDA_JOINT_NAMES = GenesisFrankaAdapter.DEFAULT_JOINT_NAMES
    EE_CANDIDATES = ("hand", "fr3_hand")

    def __init__(
        self,
        robot_entity: Any,
        *,
        ee_link_name: str | None = None,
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
        super().__init__(robot_entity)
        self.ee_link_name = ee_link_name
        self.fingers_dof = list(fingers_dof) if fingers_dof is not None else [7, 8]
        self._explicit_fingers_dof = fingers_dof is not None
        self._explicit_joint_names = joint_names is not None
        self.joint_names = tuple(joint_names) if joint_names is not None else self.JOINT_NAMES
        if len(self.joint_names) != 9 or len(set(self.joint_names)) != 9:
            raise ValueError("Franka requires seven arm joint names followed by two finger names")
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
        for label in ("joint_kp", "joint_kv", "force_lower", "force_upper", "default_qpos"):
            values = np.asarray(getattr(self, label), dtype=np.float64).reshape(-1)
            if values.shape != (9,) or not np.isfinite(values).all():
                raise ValueError(f"{label} must contain nine finite values")
            setattr(self, label, values)

    def get_ee_link_name(self) -> str:
        candidates = (self.ee_link_name,) if self.ee_link_name else self.EE_CANDIDATES
        for name in candidates:
            if self.robot_entity.get_link(name) is not None:
                return name
        raise ValueError(f"Franka hand link not found; expected one of {candidates}")

    def get_hand_to_grasp_center_local(self) -> np.ndarray:
        return self.hand_to_grasp_center_local.copy()

    def get_default_open_width(self) -> float:
        return 2.0 * self.gripper_open_width

    def get_gripper_opening(self) -> float:
        return float(self.get_current_qpos()[self.fingers_dof].sum())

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
        self.robot_entity.zero_all_dofs_velocity()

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
        self.robot_entity.control_joint_forces(force, self.fingers_dof)

    def release_grasp_force(self) -> None:
        # A position command clears feed-forward force and restores the configured
        # drive. Sending zero force alone would leave the fingers in force mode.
        self.robot_entity.control_joint_positions(
            self.get_current_qpos()[self.fingers_dof], self.fingers_dof
        )

    def _resolve_joint_indices(self) -> list[int]:
        if self._joint_indices_cache is not None:
            return list(self._joint_indices_cache)
        candidates = (
            (self.joint_names,) if self._explicit_joint_names
            else (self.JOINT_NAMES, self.PANDA_JOINT_NAMES)
        )
        for names in candidates:
            resolved = [self.robot_entity.get_joint_indices([name]) for name in names]
            if any(len(indices) != 1 for indices in resolved):
                continue
            joint_indices = [int(indices[0]) for indices in resolved]
            if len(set(joint_indices)) != 9:
                continue
            if self._explicit_fingers_dof and self.fingers_dof != joint_indices[-2:]:
                raise ValueError("fingers_dof does not match the declared finger joint names")
            self.joint_names = tuple(names)
            self.fingers_dof = joint_indices[-2:]
            self._joint_indices_cache = joint_indices
            return list(joint_indices)
        raise ValueError(
            "Franka requires all nine named joints after scene build; "
            f"requested {candidates}, available {self.robot_entity.get_joint_names()}"
        )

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
        if qpos.shape[0] == len(motion_joint_indices):
            arm_qpos = qpos
        elif qpos.shape[0] == self.get_current_qpos().size:
            arm_qpos = qpos[motion_joint_indices]
        else:
            raise ValueError(
                "Target qpos must contain seven arm values or the full entity DOF vector"
            )
        self.robot_entity.control_joint_positions(
            arm_qpos,
            motion_joint_indices,
        )

    def get_motion_joint_indices(self) -> list[int] | None:
        return self._resolve_motion_joint_indices()

    def resolve_joint_index(self, joint_name: str) -> int:
        joint_indices = self.robot_entity.get_joint_indices([joint_name])
        if len(joint_indices) == 1:
            return int(joint_indices[0])
        raise ValueError(f"Unknown joint name {joint_name!r}.")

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
            dofs_idx_local=self._resolve_motion_joint_indices(),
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
        max_samples: int | None = None,
    ) -> np.ndarray:
        if max_samples not in (None, 1):
            raise ValueError("Newton Franka IK uses one deterministic initial configuration")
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
