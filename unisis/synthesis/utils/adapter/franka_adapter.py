from typing import Any

import numpy as np

from ..grasp.geometry import to_numpy
from .base_adapter import RobotAdapter


class FrankaAdapter(RobotAdapter):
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

    def __init__(
        self,
        robot_entity: Any,
        *,
        ee_link_name: str = "hand",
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
        self.fingers_dof = fingers_dof or [7, 8]
        self.joint_names = tuple(joint_names or self.DEFAULT_JOINT_NAMES)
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
                [0, 0, 0, 0, 0, 0, 0, self.gripper_open_width, self.gripper_open_width],
                dtype=np.float32,
            )
        )
        self._joint_indices_cache: list[int] | None = None
        self._motion_joint_indices_cache: list[int] | None = None

    def get_ee_link_name(self) -> str:
        return self.ee_link_name

    def get_hand_to_grasp_center_local(self) -> np.ndarray:
        return self.hand_to_grasp_center_local.copy()

    def get_default_open_width(self) -> float:
        return self.gripper_open_width

    def get_default_qpos(self) -> np.ndarray:
        return self.default_qpos.copy()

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

    def reset_to_default_pose(self, joint_indices: list[int] | None = None) -> None:
        default_qpos = self.get_default_qpos()
        if joint_indices is None:
            joint_indices = self._resolve_joint_indices()
        self.robot_entity.set_dofs_position(default_qpos, joint_indices)
        self.robot_entity.control_joint_positions(default_qpos, joint_indices)
        return

    def open_gripper(self, width: float | None = None) -> None:
        target_width = self.gripper_open_width if width is None else float(width)
        self.get_backend_robot().control_dofs_position(
            np.array([target_width, target_width], dtype=np.float32),
            self.fingers_dof,
        )

    def close_gripper(self) -> None:
        self.get_backend_robot().control_dofs_position(
            np.array([0.0, 0.0], dtype=np.float32),
            self.fingers_dof,
        )

    def apply_grasp_force(self, grasp_force: Any | None = None) -> None:
        force = (
            self.grasp_force
            if grasp_force is None
            else np.asarray(grasp_force, dtype=np.float32)
        )
        self.get_backend_robot().control_dofs_force(
            force,
            self.fingers_dof,
        )

    def _resolve_joint_indices(self) -> list[int]:
        if self._joint_indices_cache is not None:
            return list(self._joint_indices_cache)

        backend_robot = self.get_backend_robot()
        if not hasattr(backend_robot, "get_joint"):
            joint_indices = list(range(len(self.joint_kp)))
            self._joint_indices_cache = list(joint_indices)
            return joint_indices

        joint_indices: list[int] = []
        for joint_name in self.joint_names:
            joint = backend_robot.get_joint(joint_name)
            if joint is None:
                raise ValueError(f"Franka joint '{joint_name}' not found.")

            dofs_idx_local = getattr(joint, "dofs_idx_local", None)
            if dofs_idx_local:
                joint_indices.append(int(dofs_idx_local[0]))
                continue

            dof_idx_local = getattr(joint, "dof_idx_local", None)
            if dof_idx_local is not None:
                joint_indices.append(int(dof_idx_local))
                continue

            raise ValueError(
                f"Franka joint '{joint_name}' does not expose a local DOF index."
            )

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

        self.get_backend_robot().control_dofs_position(
            qpos[motion_joint_indices],
            motion_joint_indices,
        )

    def plan_to_pose(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        open_width: float,
        attached_entity: Any | None = None,
        num_waypoints: int = 120,
    ) -> list[np.ndarray]:
        robot = self.get_backend_robot()
        ee_link = self.get_ee_link()
        qpos_goal = robot.inverse_kinematics(
            link=ee_link,
            pos=np.asarray(target_pos, dtype=np.float64),
            quat=np.asarray(target_quat, dtype=np.float64),
        )
        qpos_goal = to_numpy(qpos_goal).reshape(-1)
        qpos_goal[-2:] = open_width
        # TODO: Revisit smoothed planning fallback.
        # Genesis may leave internal planner state corrupted after a
        # `smooth_path=True` failure, so a subsequent `smooth_path=False`
        # fallback can produce sudden jumps. For now we skip smoothing and use
        # the unsmoothed planner path as a stable debugging baseline.
        #
        # try:
        #     path, is_valid = robot.plan_path(
        #         qpos_goal=qpos_goal,
        #         num_waypoints=num_waypoints,
        #         smooth_path=True,
        #         return_valid_mask=True,
        #         ee_link_name=self.get_ee_link_name()
        #         if attached_entity is not None
        #         else None,
        #         with_entity=attached_entity,
        #     )
        # except Exception:
        #     pass

        path, is_valid = robot.plan_path(
            qpos_goal=qpos_goal,
            num_waypoints=num_waypoints,
            smooth_path=False,
            return_valid_mask=True,
            ee_link_name=self.get_ee_link_name()
            if attached_entity is not None
            else None,
            with_entity=attached_entity,
        )
        valid = bool(to_numpy(is_valid).reshape(-1)[0])
        if not valid:
            # TODO: OMPL planning can still fail for some contact/insertion targets
            # even when IK returns a nominal qpos_goal. Revisit planner settings or
            # add a more robust fallback strategy for assembly-style motions.
            print("Genesis motion planner returned no valid path (smooth_path=False).")

        waypoints = [to_numpy(waypoint).reshape(-1) for waypoint in path]
        waypoints.append(qpos_goal)
        return waypoints

    def cartesian_push_to_pose(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        open_width: float,
        step_size: float = 0.004,
        settle_steps: int = 6,
    ) -> list[np.ndarray]:
        robot = self.get_backend_robot()
        ee_link = self.get_ee_link()
        current_pos = to_numpy(ee_link.get_pos()).reshape(-1)
        current_qpos = to_numpy(robot.get_qpos()).copy().reshape(-1)
        target_pos = np.asarray(target_pos, dtype=np.float64)
        target_quat = np.asarray(target_quat, dtype=np.float64)

        travel_dist = np.linalg.norm(target_pos - current_pos)
        num_steps = max(2, int(np.ceil(travel_dist / step_size)))
        qpos_goal = current_qpos.copy()
        path: list[np.ndarray] = []

        for alpha in np.linspace(0.0, 1.0, num_steps + 1)[1:]:
            waypoint_pos = current_pos + alpha * (target_pos - current_pos)
            qpos_goal = robot.inverse_kinematics(
                link=ee_link,
                pos=waypoint_pos,
                quat=target_quat,
                init_qpos=qpos_goal,
                max_samples=6,
                max_solver_iters=24,
                damping=0.02,
                max_step_size=0.15,
            )
            qpos_goal = to_numpy(qpos_goal).reshape(-1)
            qpos_goal[-2:] = open_width
            for _ in range(settle_steps):
                path.append(qpos_goal.copy())

        return path
