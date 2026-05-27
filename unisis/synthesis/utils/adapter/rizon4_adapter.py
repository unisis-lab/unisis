from __future__ import annotations

from typing import Any

import numpy as np

from .genesis_adapter import GenesisAdapter


class GenesisRizon4Adapter(GenesisAdapter):
    """Genesis Rizon4 adapter with a Flexiv GN01 gripper."""

    GN01_WIDTH_TO_KNUCKLE = 9.404
    GN01_KNUCKLE_OFFSET = -0.155

    DEFAULT_JOINT_NAMES = (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
        "finger_width_joint",
        "left_outer_knuckle_joint",
        "left_inner_knuckle_joint",
        "left_inner_finger_joint",
        "right_outer_knuckle_joint",
        "right_inner_knuckle_joint",
        "right_inner_finger_joint",
    )
    DEFAULT_EE_LINK_NAME = "link7"
    DEFAULT_FINGERS_DOF = None
    FINGER_WIDTH_JOINT_NAME = "finger_width_joint"
    KNUCKLE_JOINT_NAMES = (
        "left_outer_knuckle_joint",
        "left_inner_knuckle_joint",
        "left_inner_finger_joint",
        "right_outer_knuckle_joint",
        "right_inner_knuckle_joint",
        "right_inner_finger_joint",
    )
    FINGER_JOINT_NAMES = (FINGER_WIDTH_JOINT_NAME,)
    # URDF finger_tip is merged into finger_mount by Genesis fixed-link collapsing.
    FINGER_TIP_LINK_NAMES = ("left_finger_mount", "right_finger_mount")
    # Genesis geom sol_params on finger pads only (timeconst, dampratio, dmin, dmax, width, mid, power).
    # Stiffer than (0.02, 4.0) to limit pad penetration; dampratio=1.0, high dmin/dmax for normal stiffness.
    DEFAULT_FINGER_TIP_SOL_PARAMS = (0.01, 1.0, 0.99, 0.999, 0.001, 0.5, 2.0)
    DEFAULT_FINGER_WIDTH_KP = 3200.0
    DEFAULT_FINGER_WIDTH_KV = 350.0
    # URDF effort is 80; allow higher simulated torque so PD is not saturated during fast close.
    DEFAULT_FINGER_WIDTH_FORCE_MAX = 300.0
    # Passive damping for mimic knuckles (``set_dofs_damping``; effective in FORCE mode).
    DEFAULT_KNUCKLE_DAMPING = 1
    DEFAULT_HAND_TO_GRASP_CENTER_LOCAL = (0.0, 0.0, 0.27)
    DEFAULT_GRIPPER_OPEN_WIDTH = 0.1
    DEFAULT_GRASP_FORCE = (-150.0,)

    DEFAULT_QPOS = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.1,
        0.7854,
        0.7854,
        -0.7854,
        0.7854,
        0.7854,
        -0.7854,
    )
    DEFAULT_JOINT_KP = (
        4500,
        4500,
        3500,
        3500,
        2000,
        2000,
        2000,
        DEFAULT_FINGER_WIDTH_KP,
        25,
        25,
        25,
        25,
        25,
        25,
    )
    DEFAULT_KNUCKLE_KV = 10.0
    DEFAULT_JOINT_KV = (
        450,
        450,
        350,
        350,
        200,
        200,
        200,
        DEFAULT_FINGER_WIDTH_KV,
        DEFAULT_KNUCKLE_KV,
        DEFAULT_KNUCKLE_KV,
        DEFAULT_KNUCKLE_KV,
        DEFAULT_KNUCKLE_KV,
        DEFAULT_KNUCKLE_KV,
        DEFAULT_KNUCKLE_KV,
    )
    DEFAULT_FORCE_LOWER = (
        -60,
        -60,
        -32,
        -32,
        -20,
        -20,
        -20,
        -DEFAULT_FINGER_WIDTH_FORCE_MAX,
        -5,
        -5,
        -5,
        -5,
        -5,
        -5,
    )
    DEFAULT_FORCE_UPPER = (
        60,
        60,
        32,
        32,
        20,
        20,
        20,
        DEFAULT_FINGER_WIDTH_FORCE_MAX,
        5,
        5,
        5,
        5,
        5,
        5,
    )

    def __init__(
        self,
        robot_entity: Any,
        *,
        finger_tip_sol_params: Any | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(robot_entity, **kwargs)
        if finger_tip_sol_params is None:
            self.finger_tip_sol_params = np.asarray(
                self.DEFAULT_FINGER_TIP_SOL_PARAMS, dtype=np.float32
            )
        else:
            self.finger_tip_sol_params = np.asarray(
                finger_tip_sol_params, dtype=np.float32
            ).reshape(7)
        self._grasp_width_target: float | None = None

    def get_default_open_width(self) -> float:
        return self.gripper_open_width

    @classmethod
    def knuckle_qpos_from_width(cls, width: float) -> np.ndarray:
        """Mimic-consistent knuckle angles for a ``finger_width_joint`` value."""
        knuckle = (
            cls.GN01_WIDTH_TO_KNUCKLE
            * float(np.clip(width, 0.0, cls.DEFAULT_GRIPPER_OPEN_WIDTH))
            + cls.GN01_KNUCKLE_OFFSET
        )
        return np.array(
            [
                knuckle,
                knuckle,
                -knuckle,
                knuckle,
                knuckle,
                -knuckle,
            ],
            dtype=np.float32,
        )

    def _require_fingers_dof(self) -> list[int]:
        if self.fingers_dof is not None:
            return list(self.fingers_dof)

        backend_robot = self.get_backend_robot()
        if hasattr(backend_robot, "get_joint"):
            self.fingers_dof = [
                self._resolve_single_joint_index(joint_name)
                for joint_name in self.FINGER_JOINT_NAMES
            ]
        else:
            self.fingers_dof = [7]
        return list(self.fingers_dof)

    def _knuckle_dof_indices(self) -> list[int]:
        backend_robot = self.get_backend_robot()
        if hasattr(backend_robot, "get_joint"):
            return [
                self._resolve_single_joint_index(joint_name)
                for joint_name in self.KNUCKLE_JOINT_NAMES
            ]
        return list(range(8, 14))

    def configure_robot(self) -> None:
        joint_indices = self._resolve_joint_indices()
        backend_robot = self.get_backend_robot()

        if hasattr(backend_robot, "set_dofs_kp"):
            backend_robot.set_dofs_kp(self.joint_kp, dofs_idx_local=joint_indices)

        if hasattr(backend_robot, "set_dofs_kv"):
            backend_robot.set_dofs_kv(self.joint_kv, dofs_idx_local=joint_indices)

        if hasattr(backend_robot, "set_dofs_force_range"):
            backend_robot.set_dofs_force_range(
                self.force_lower,
                self.force_upper,
                dofs_idx_local=joint_indices,
            )
        self.reset_to_default_pose(joint_indices=joint_indices)
        self._configure_knuckle_passive_dynamics(backend_robot)
        self._configure_finger_tip_contact(backend_robot)
        self._configure_finger_width_actuation(backend_robot)

    def _configure_knuckle_passive_dynamics(self, backend_robot: Any) -> None:
        knuckle_dof_indices = self._knuckle_dof_indices()
        n_knuckles = len(knuckle_dof_indices)
        if n_knuckles == 0:
            return
        damping = np.full(n_knuckles, self.DEFAULT_KNUCKLE_DAMPING, dtype=np.float32)
        if hasattr(backend_robot, "set_dofs_damping"):
            backend_robot.set_dofs_damping(damping, knuckle_dof_indices)
        backend_robot.control_dofs_force(
            np.zeros(n_knuckles, dtype=np.float32),
            knuckle_dof_indices,
        )

    def _configure_finger_width_actuation(self, backend_robot: Any) -> None:
        fingers_dof = self._require_fingers_dof()
        width_idx = self.joint_names.index(self.FINGER_WIDTH_JOINT_NAME)
        backend_robot.set_dofs_kp(
            np.array([self.joint_kp[width_idx]], dtype=np.float32),
            fingers_dof,
        )
        backend_robot.set_dofs_kv(
            np.array([self.joint_kv[width_idx]], dtype=np.float32),
            fingers_dof,
        )
        force_max = float(self.force_upper[width_idx])
        backend_robot.set_dofs_force_range(
            np.array([-force_max], dtype=np.float32),
            np.array([force_max], dtype=np.float32),
            fingers_dof,
        )

    def _configure_finger_tip_contact(self, backend_robot: Any) -> None:
        if not hasattr(backend_robot, "get_link"):
            return
        params = self.finger_tip_sol_params
        available_links = {link.name for link in backend_robot.links}
        for link_name in self.FINGER_TIP_LINK_NAMES:
            if link_name not in available_links:
                continue
            link = backend_robot.get_link(link_name)
            for geom in link.geoms:
                geom.set_sol_params(params)

    def reset_to_default_pose(self, joint_indices: list[int] | None = None) -> None:
        default_qpos = self.get_default_qpos()
        if joint_indices is None:
            joint_indices = self._resolve_joint_indices()

        self.robot_entity.set_dofs_position(default_qpos, joint_indices)

        motion_indices = set(self._resolve_motion_joint_indices())
        finger_indices = set(self._require_fingers_dof())
        control_indices: list[int] = []
        control_qpos: list[float] = []
        for joint_idx, joint_value in zip(joint_indices, default_qpos, strict=True):
            if joint_idx in motion_indices or joint_idx in finger_indices:
                control_indices.append(joint_idx)
                control_qpos.append(float(joint_value))

        self.robot_entity.control_joint_positions(control_qpos, control_indices)

    def _resolve_motion_joint_indices(self) -> list[int]:
        if self._motion_joint_indices_cache is None:
            gripper_dof = set(self._require_fingers_dof()) | set(
                self._knuckle_dof_indices()
            )
            self._motion_joint_indices_cache = [
                joint_idx
                for joint_idx in self._resolve_joint_indices()
                if joint_idx not in gripper_dof
            ]
        return list(self._motion_joint_indices_cache)

    def open_gripper(self, width: float | None = None) -> None:
        target_width = self.gripper_open_width if width is None else float(width)
        target_width = float(np.clip(target_width, 0.0, self.gripper_open_width))
        self.release_grasp_force()
        self.get_backend_robot().control_dofs_position(
            np.array([target_width], dtype=np.float32),
            self._require_fingers_dof(),
        )

    def close_gripper(self, width: float | None = None) -> None:
        if width is None:
            width = 0.0
        target_width = float(np.clip(width, 0.0, self.gripper_open_width))
        self._grasp_width_target = target_width
        self.release_grasp_force()
        self.get_backend_robot().control_dofs_position(
            np.array([target_width], dtype=np.float32),
            self._require_fingers_dof(),
        )

    def apply_grasp_force(self, grasp_force: Any | None = None) -> None:
        """Sustained torque on ``finger_width_joint`` only (Genesis FORCE control mode)."""
        fingers_dof = self._require_fingers_dof()
        default_force = self.grasp_force
        if default_force is None and grasp_force is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not define a default grasp force."
            )
        force = (
            default_force
            if grasp_force is None
            else np.asarray(grasp_force, dtype=np.float32)
        )
        self.get_backend_robot().control_dofs_force(force, fingers_dof)

    def release_grasp_force(self) -> None:
        fingers_dof = self._require_fingers_dof()
        self.get_backend_robot().control_dofs_force(
            np.zeros(len(fingers_dof), dtype=np.float32),
            fingers_dof,
        )
