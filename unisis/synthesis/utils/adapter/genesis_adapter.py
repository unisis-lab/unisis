from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..debug.attached_plan import (
    attached_plan_debug_enabled,
    replay_attached_plan_contacts,
)
from ..engines.grasp.geometry import to_numpy
from .base_adapter import RobotAdapter


class _PlanningAttachedEntityProxy:
    """Present a multi-link rigid body as single-link for Genesis ``plan_path``.

    Genesis currently requires ``len(with_entity.links) == 1`` while LIBERO MJCF
    props often expose a freejoint root plus a child collision link. The planner
    only needs the entity geom span and one reference link pose.
    """

    __slots__ = ("geom_start", "geom_end", "_links", "links")

    def __init__(self, entity: Any) -> None:
        links = list(getattr(entity, "links", ()) or ())
        if not links:
            raise ValueError("Attached entity has no links for motion planning.")
        base_idx = int(getattr(entity, "base_link_idx", 0))
        if base_idx < 0 or base_idx >= len(links):
            base_idx = 0
        self.geom_start = int(entity.geom_start)
        self.geom_end = int(entity.geom_end)
        base_link = links[base_idx]
        self._links = [base_link]
        self.links = self._links


class GenesisAdapter(RobotAdapter):
    """Shared Genesis robot adapter for IK-driven manipulation."""

    DEFAULT_JOINT_NAMES: tuple[str, ...] = ()
    DEFAULT_EE_LINK_NAME = ""
    DEFAULT_FINGERS_DOF: tuple[int, ...] | None = None
    DEFAULT_HAND_TO_GRASP_CENTER_LOCAL: tuple[float, float, float] | None = None
    DEFAULT_GRIPPER_OPEN_WIDTH = 0.04
    DEFAULT_JOINT_KP: tuple[float, ...] = ()
    DEFAULT_JOINT_KV: tuple[float, ...] = ()
    DEFAULT_FORCE_LOWER: tuple[float, ...] = ()
    DEFAULT_FORCE_UPPER: tuple[float, ...] = ()
    DEFAULT_GRASP_FORCE: tuple[float, ...] | None = None
    DEFAULT_QPOS: tuple[float, ...] | None = None

    def __init__(
        self,
        robot_entity: Any,
        *,
        ee_link_name: str | None = None,
        fingers_dof: list[int] | tuple[int, ...] | None = None,
        hand_to_grasp_center_local: Any | None = None,
        gripper_open_width: float | None = None,
        joint_kp: Any | None = None,
        joint_kv: Any | None = None,
        force_lower: Any | None = None,
        force_upper: Any | None = None,
        grasp_force: Any | None = None,
        default_qpos: Any | None = None,
        joint_names: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        super().__init__(robot_entity)
        self.ee_link_name = ee_link_name or self.DEFAULT_EE_LINK_NAME
        if not self.ee_link_name:
            raise ValueError(f"{self.__class__.__name__} requires ee_link_name.")

        if fingers_dof is None:
            self.fingers_dof = (
                None
                if self.DEFAULT_FINGERS_DOF is None
                else list(self.DEFAULT_FINGERS_DOF)
            )
        else:
            self.fingers_dof = list(fingers_dof)
        self.joint_names = tuple(joint_names or self.DEFAULT_JOINT_NAMES)
        self.gripper_open_width = float(
            self.DEFAULT_GRIPPER_OPEN_WIDTH
            if gripper_open_width is None
            else gripper_open_width
        )

        grasp_center = (
            hand_to_grasp_center_local
            if hand_to_grasp_center_local is not None
            else self.DEFAULT_HAND_TO_GRASP_CENTER_LOCAL
        )
        self.hand_to_grasp_center_local = (
            None if grasp_center is None else np.asarray(grasp_center, dtype=np.float64)
        )

        self.joint_kp = self._array_or_default(
            joint_kp,
            self.DEFAULT_JOINT_KP,
            dtype=np.float32,
        )
        self.joint_kv = self._array_or_default(
            joint_kv,
            self.DEFAULT_JOINT_KV,
            dtype=np.float32,
        )
        self.force_lower = self._array_or_default(
            force_lower,
            self.DEFAULT_FORCE_LOWER,
            dtype=np.float32,
        )
        self.force_upper = self._array_or_default(
            force_upper,
            self.DEFAULT_FORCE_UPPER,
            dtype=np.float32,
        )
        self.grasp_force = (
            None
            if grasp_force is None and self.DEFAULT_GRASP_FORCE is None
            else self._array_or_default(
                grasp_force,
                self.DEFAULT_GRASP_FORCE or (),
                dtype=np.float32,
            )
        )
        self.default_qpos = self._default_qpos(default_qpos)
        self._joint_indices_cache: list[int] | None = None
        self._motion_joint_indices_cache: list[int] | None = None
        self._gripper_weld_bindings: dict[int, tuple[int, int]] = {}
        # Genesis plan_path tuning; override after env.load_scene_from_yaml() if needed.
        self.plan_path_max_retry = 5
        self.plan_path_max_retry_with_attached = 20
        self.plan_path_max_nodes = 2000
        self.plan_path_max_nodes_with_attached = 10000
        self._capture_backend_state: Callable[[], Any] | None = None
        self._restore_backend_state: Callable[[Any], None] | None = None

    def set_backend_state_manager(
        self,
        capture: Callable[[], Any],
        restore: Callable[[Any], None],
    ) -> None:
        """Bind whole-scene state capture/restore for planner failure recovery."""
        self._capture_backend_state = capture
        self._restore_backend_state = restore

    @staticmethod
    def _array_or_default(
        value: Any | None,
        default: tuple[float, ...],
        *,
        dtype: Any,
    ) -> np.ndarray:
        return np.asarray(default if value is None else value, dtype=dtype)

    def _default_qpos(self, default_qpos: Any | None) -> np.ndarray:
        if default_qpos is not None:
            return np.asarray(default_qpos, dtype=np.float32)
        if self.DEFAULT_QPOS is not None:
            return np.asarray(self.DEFAULT_QPOS, dtype=np.float32)

        qpos = np.zeros(len(self.joint_names), dtype=np.float32)
        if self.fingers_dof is not None:
            for finger_idx in self.fingers_dof:
                if finger_idx < qpos.shape[0]:
                    qpos[finger_idx] = self.gripper_open_width
        return qpos

    def get_ee_link_name(self) -> str:
        return self.ee_link_name

    def get_ee_link(self) -> Any:
        return self.get_backend_robot().get_link(self.get_ee_link_name())

    def get_ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        if hasattr(self.robot_entity, "get_link_pose"):
            pos, quat = self.robot_entity.get_link_pose(self.get_ee_link_name())
            return (
                to_numpy(pos).reshape(-1),
                to_numpy(quat).reshape(-1),
            )
        ee_link = self.get_ee_link()
        if ee_link is None:
            raise ValueError(f"Link '{self.get_ee_link_name()}' not found")
        if isinstance(ee_link, dict):
            return (
                to_numpy(ee_link.get("position")).reshape(-1),
                to_numpy(ee_link.get("rotation")).reshape(-1),
            )
        return (
            to_numpy(ee_link.get_pos()).reshape(-1),
            to_numpy(ee_link.get_quat()).reshape(-1),
        )

    def get_current_qpos(self) -> np.ndarray:
        return to_numpy(self.get_backend_robot().get_qpos()).reshape(-1)

    def get_hand_to_grasp_center_local(self) -> np.ndarray:
        if self.hand_to_grasp_center_local is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not define a grasp center offset."
            )
        return self.hand_to_grasp_center_local.copy()

    def get_default_open_width(self) -> float:
        if self.fingers_dof is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not define gripper joints."
            )
        return self.get_max_opening_width()

    def get_max_opening_width(self) -> float:
        """Maximum total fingertip opening span supported by this gripper (m)."""
        return 2.0 * self.gripper_open_width

    def opening_width_to_finger_qpos(self, opening_width: float) -> float:
        """Map total opening span to per-finger prismatic joint qpos."""
        opening_width = float(np.clip(opening_width, 0.0, self.get_max_opening_width()))
        return opening_width / 2.0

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
        backend_robot = self.get_backend_robot()
        self.robot_entity.set_dofs_position(default_qpos, joint_indices)
        self.robot_entity.control_joint_positions(default_qpos, joint_indices)
        if hasattr(self.robot_entity, "zero_all_dofs_velocity"):
            self.robot_entity.zero_all_dofs_velocity()
        else:
            zero_vel = np.zeros(len(default_qpos), dtype=np.float32)
            if hasattr(backend_robot, "set_dofs_velocity"):
                backend_robot.set_dofs_velocity(
                    zero_vel,
                    dofs_idx_local=joint_indices,
                )
        if hasattr(backend_robot, "control_dofs_velocity"):
            backend_robot.control_dofs_velocity(
                np.zeros(len(joint_indices), dtype=np.float32),
                dofs_idx_local=joint_indices,
            )

    def open_gripper(self, width: float | None = None) -> None:
        opening_width = self.get_max_opening_width() if width is None else float(width)
        finger_qpos = self.opening_width_to_finger_qpos(opening_width)
        fingers_dof = self._require_fingers_dof()
        self.release_grasp_force()
        target_pos = np.full(len(fingers_dof), finger_qpos, dtype=np.float32)
        self._control_finger_positions(target_pos, fingers_dof)

    def close_gripper(self, width: float | None = None) -> None:
        opening_width = 0.0 if width is None else float(width)
        finger_qpos = self.opening_width_to_finger_qpos(opening_width)
        fingers_dof = self._require_fingers_dof()
        target_pos = np.full(len(fingers_dof), finger_qpos, dtype=np.float32)
        self._control_finger_positions(target_pos, fingers_dof)

    def _control_finger_positions(
        self, target_pos: Any, fingers_dof: list[int]
    ) -> None:
        backend = self.get_backend_robot()
        if hasattr(backend, "control_dofs_position"):
            backend.control_dofs_position(target_pos, fingers_dof)
            return
        # Newton Unisis entity: position targets via joint indices, not Genesis DOF API.
        self.robot_entity.control_joint_positions(
            np.asarray(target_pos, dtype=float).tolist(),
            joint_indices=list(fingers_dof),
        )

    def apply_grasp_force(self, grasp_force: Any | None = None) -> None:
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
        self._control_finger_forces(force, fingers_dof)

    def release_grasp_force(self) -> None:
        fingers_dof = self._require_fingers_dof()
        self._control_finger_forces(
            np.zeros(len(fingers_dof), dtype=np.float32),
            fingers_dof,
        )

    def _control_finger_forces(self, force: Any, fingers_dof: list[int]) -> None:
        backend = self.get_backend_robot()
        if hasattr(backend, "control_dofs_force"):
            backend.control_dofs_force(force, fingers_dof)
            return
        # Newton has no Genesis DOF force API. Zero release must not switch joints
        # into limp FORCE mode — teleop fingers stay on position targets.
        fv = np.asarray(force, dtype=float).reshape(-1)
        if not np.any(np.abs(fv) > 1e-9):
            return
        if hasattr(self.robot_entity, "control_joint_forces"):
            try:
                self.robot_entity.control_joint_forces(
                    fv.tolist(),
                    joint_indices=list(fingers_dof),
                )
            except Exception:
                pass

    def bind_object_to_gripper(self, object_entity: Any) -> None:
        """Weld the object's base link to the end-effector after the scene is built."""
        object_link_idx = int(object_entity.base_link_idx)
        if object_link_idx in self._gripper_weld_bindings:
            return

        parent_link_idx = int(self.get_ee_link().idx)
        self.get_backend_robot()._solver.add_weld_constraint(
            object_link_idx,
            parent_link_idx,
        )
        self._gripper_weld_bindings[object_link_idx] = (
            object_link_idx,
            parent_link_idx,
        )

    def unbind_object_from_gripper(self, object_entity: Any) -> None:
        """Remove a weld constraint previously created by bind_object_to_gripper."""
        object_link_idx = int(object_entity.base_link_idx)
        binding = self._gripper_weld_bindings.pop(object_link_idx, None)
        if binding is None:
            return

        self.get_backend_robot()._solver.delete_weld_constraint(*binding)

    def _require_fingers_dof(self) -> list[int]:
        if self.fingers_dof is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support gripper control."
            )
        return list(self.fingers_dof)

    def _resolve_single_joint_index(self, joint_name: str) -> int:
        backend_robot = self.get_backend_robot()
        # Unisis MuJoCo / Newton entities resolve by joint name → joint id.
        if hasattr(backend_robot, "get_joint_indices") and hasattr(
            backend_robot, "_bind_mujoco"
        ):
            idxs = backend_robot.get_joint_indices([joint_name])
            if idxs:
                return int(idxs[0])
            raise ValueError(f"MuJoCo joint '{joint_name}' not found.")
        if hasattr(backend_robot, "get_joint_indices") and not hasattr(
            backend_robot, "get_joint"
        ):
            idxs = backend_robot.get_joint_indices([joint_name])
            if idxs:
                return int(idxs[0])
            raise ValueError(f"Joint '{joint_name}' not found.")
        if not hasattr(backend_robot, "get_joint"):
            try:
                return self.joint_names.index(joint_name)
            except ValueError as exc:
                raise ValueError(f"Genesis joint '{joint_name}' not found.") from exc

        joint = backend_robot.get_joint(joint_name)
        if joint is None:
            # Fall back for Unisis entities whose get_joint returns dicts without DOF attrs.
            if hasattr(self.robot_entity, "get_joint_indices"):
                idxs = self.robot_entity.get_joint_indices([joint_name])
                if idxs:
                    return int(idxs[0])
            raise ValueError(f"Genesis joint '{joint_name}' not found.")

        dofs_idx_local = getattr(joint, "dofs_idx_local", None)
        if dofs_idx_local:
            return int(dofs_idx_local[0])

        dof_idx_local = getattr(joint, "dof_idx_local", None)
        if dof_idx_local is not None:
            return int(dof_idx_local)

        if hasattr(self.robot_entity, "get_joint_indices"):
            idxs = self.robot_entity.get_joint_indices([joint_name])
            if idxs:
                return int(idxs[0])

        raise ValueError(
            f"Genesis joint '{joint_name}' does not expose a local DOF index."
        )

    def _resolve_joint_indices(self) -> list[int]:
        if self._joint_indices_cache is not None:
            return list(self._joint_indices_cache)

        backend_robot = self.get_backend_robot()
        if not hasattr(backend_robot, "get_joint"):
            joint_indices = list(range(len(self.joint_kp)))
            self._joint_indices_cache = list(joint_indices)
            return joint_indices

        joint_indices = [
            self._resolve_single_joint_index(joint_name)
            for joint_name in self.joint_names
        ]
        self._joint_indices_cache = list(joint_indices)
        return joint_indices

    def _resolve_motion_joint_indices(self) -> list[int]:
        if self._motion_joint_indices_cache is None:
            fingers_dof = set(self.fingers_dof or ())
            self._motion_joint_indices_cache = [
                joint_idx
                for joint_idx in self._resolve_joint_indices()
                if joint_idx not in fingers_dof
            ]
        return list(self._motion_joint_indices_cache)

    def control_motion_qpos(self, target_qpos: Any) -> None:
        qpos = to_numpy(target_qpos).reshape(-1)
        motion_joint_indices = self._resolve_motion_joint_indices()
        if qpos.shape[0] < len(motion_joint_indices):
            raise ValueError(
                f"Target qpos does not contain enough motion joint values for {self.__class__.__name__}."
            )

        self.get_backend_robot().control_dofs_position(
            qpos[motion_joint_indices],
            motion_joint_indices,
        )

    def control_motion_qpos_qvel(self, target_qpos: Any, target_qvel: Any) -> None:
        qpos = to_numpy(target_qpos).reshape(-1)
        qvel = to_numpy(target_qvel).reshape(-1)
        motion_joint_indices = self._resolve_motion_joint_indices()
        if qpos.shape[0] < len(motion_joint_indices):
            raise ValueError(
                f"Target qpos does not contain enough motion joint values for {self.__class__.__name__}."
            )
        if qvel.shape[0] < len(motion_joint_indices):
            raise ValueError(
                f"Target qvel does not contain enough motion joint values for {self.__class__.__name__}."
            )

        backend_robot = self.get_backend_robot()
        if not hasattr(backend_robot, "control_dofs_position_velocity"):
            raise NotImplementedError(
                "Backend robot does not support control_dofs_position_velocity."
            )
        backend_robot.control_dofs_position_velocity(
            qpos[motion_joint_indices],
            qvel[motion_joint_indices],
            motion_joint_indices,
        )

    def get_motion_joint_indices(self) -> list[int] | None:
        return self._resolve_motion_joint_indices()

    def resolve_joint_index(self, joint_name: str) -> int:
        return self._resolve_single_joint_index(joint_name)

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
        robot = self.get_backend_robot()
        ee_link = self.get_ee_link()
        ik_kwargs: dict[str, Any] = {}
        if init_qpos is not None:
            ik_kwargs["init_qpos"] = to_numpy(init_qpos).reshape(-1)
        if pos_tol is not None:
            ik_kwargs["pos_tol"] = float(pos_tol)
        if rot_tol is not None:
            ik_kwargs["rot_tol"] = float(rot_tol)
        if max_samples is not None:
            ik_kwargs["max_samples"] = int(max_samples)
        motion_joint_indices = self._resolve_motion_joint_indices()
        if motion_joint_indices:
            ik_kwargs["dofs_idx_local"] = motion_joint_indices
        qpos_goal = robot.inverse_kinematics(
            link=ee_link,
            pos=np.asarray(target_pos, dtype=np.float64),
            quat=np.asarray(target_quat, dtype=np.float64),
            max_solver_iters=24,
            **ik_kwargs,
        )
        return to_numpy(qpos_goal).reshape(-1)

    @staticmethod
    def _resolve_planning_attached_entity(attached_entity: Any | None) -> Any | None:
        if attached_entity is None:
            return None
        link_count = len(getattr(attached_entity, "links", ()) or ())
        if link_count <= 1:
            return attached_entity
        return _PlanningAttachedEntityProxy(attached_entity)

    @staticmethod
    def _snapshot_attached_entity_pose(
        attached_entity: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        pos = to_numpy(attached_entity.get_pos()).reshape(-1).astype(np.float64).copy()
        quat = (
            to_numpy(attached_entity.get_quat()).reshape(-1).astype(np.float64).copy()
        )
        return pos, quat

    @staticmethod
    def _restore_attached_entity_pose(
        attached_entity: Any,
        snapshot: tuple[np.ndarray, np.ndarray],
    ) -> None:
        pos, quat = snapshot
        attached_entity.set_pos(pos, zero_velocity=True)
        attached_entity.set_quat(quat, zero_velocity=True)

    def _capture_planning_state(self) -> Any | None:
        if self._capture_backend_state is None:
            return None
        try:
            return self._capture_backend_state()
        except Exception as exc:
            print(
                "[GenesisAdapter.plan_to_pose] Failed to capture planning state: "
                f"{type(exc).__name__}: {exc}"
            )
            return None

    def _restore_planning_state(self, state: Any | None) -> None:
        if state is None or self._restore_backend_state is None:
            return
        try:
            self._restore_backend_state(state)
        except Exception as exc:
            print(
                "[GenesisAdapter.plan_to_pose] Failed to restore planning state: "
                f"{type(exc).__name__}: {exc}"
            )

    def _ik_interpolation_plan(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        num_waypoints: int = 120,
        init_qpos: Any | None = None,
    ) -> list[np.ndarray]:
        current_pos, _ = self.get_ee_pose()
        target_pos_arr = np.asarray(target_pos, dtype=np.float64).reshape(-1)
        target_quat_arr = np.asarray(target_quat, dtype=np.float64).reshape(-1)
        q_seed = (
            to_numpy(init_qpos).reshape(-1).copy()
            if init_qpos is not None
            else self.get_current_qpos()
        )
        if q_seed.size == 0:
            return []

        travel_dist = float(np.linalg.norm(target_pos_arr - current_pos))
        step_count = max(2, min(num_waypoints, int(np.ceil(travel_dist / 0.01)) + 1))
        path: list[np.ndarray] = []
        for alpha in np.linspace(0.0, 1.0, step_count + 1)[1:]:
            waypoint_pos = current_pos + alpha * (target_pos_arr - current_pos)
            q_seed = self.solve_ik_to_pose(
                target_pos=waypoint_pos,
                target_quat=target_quat_arr,
                init_qpos=q_seed,
            )
            path.append(q_seed.copy())
        return path

    def _run_genesis_plan_path(
        self,
        robot: Any,
        *,
        qpos_goal: Any,
        num_waypoints: int,
        planner_max_nodes: int,
        planner_max_retry: int,
        planning_entity: Any | None,
        smooth_path: bool,
    ) -> tuple[Any, Any]:
        return robot.plan_path(
            qpos_goal=qpos_goal,
            num_waypoints=num_waypoints,
            max_nodes=planner_max_nodes,
            max_retry=planner_max_retry,
            smooth_path=smooth_path,
            return_valid_mask=True,
            ee_link_name=self.get_ee_link_name()
            if planning_entity is not None
            else None,
            with_entity=planning_entity,
        )

    def _plan_to_pose_ik_fallback(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        num_waypoints: int,
        reason: str,
    ) -> list[np.ndarray]:
        print(
            f"[GenesisAdapter.plan_to_pose] {reason} Falling back to IK interpolation."
        )
        return self._ik_interpolation_plan(
            target_pos=target_pos,
            target_quat=target_quat,
            num_waypoints=num_waypoints,
            init_qpos=self.get_current_qpos(),
        )

    def _plan_to_pose_invalid_path_fallback(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        num_waypoints: int,
        planner_max_nodes: int,
        planner_max_retry: int,
        attached_entity: Any | None,
    ) -> list[np.ndarray]:
        target_pos_arr = np.asarray(target_pos, dtype=np.float64).reshape(-1)
        target_quat_arr = np.asarray(target_quat, dtype=np.float64).reshape(-1)
        current_ee_pos, current_ee_quat = self.get_ee_pose()
        attached_name = (
            None
            if attached_entity is None
            else getattr(
                attached_entity,
                "name",
                getattr(attached_entity, "uid", type(attached_entity).__name__),
            )
        )
        message = (
            "Genesis motion planner returned no valid path. "
            f"target_pos={np.array2string(target_pos_arr, precision=4, suppress_small=True)} "
            f"target_quat={np.array2string(target_quat_arr, precision=4, suppress_small=True)} "
            f"current_ee_pos={np.array2string(current_ee_pos, precision=4, suppress_small=True)} "
            f"current_ee_quat={np.array2string(current_ee_quat, precision=4, suppress_small=True)} "
            f"num_waypoints={num_waypoints} attached_entity={attached_name} "
            f"max_nodes={planner_max_nodes} max_retry={planner_max_retry}"
        )
        return self._plan_to_pose_ik_fallback(
            target_pos=target_pos,
            target_quat=target_quat,
            num_waypoints=num_waypoints,
            reason=message,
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
        planning_entity = self._resolve_planning_attached_entity(attached_entity)
        attached_pose_snapshot = (
            self._snapshot_attached_entity_pose(attached_entity)
            if attached_entity is not None
            else None
        )
        planning_state = self._capture_planning_state()
        try:
            qpos_goal = self.solve_ik_to_pose(
                target_pos=target_pos,
                target_quat=target_quat,
                init_qpos=self.get_current_qpos(),
            )

            planner_max_nodes = (
                self.plan_path_max_nodes_with_attached
                if planning_entity is not None
                else self.plan_path_max_nodes
            )
            planner_max_retry = (
                self.plan_path_max_retry_with_attached
                if planning_entity is not None
                else self.plan_path_max_retry
            )
            try:
                path, is_valid = self._run_genesis_plan_path(
                    robot,
                    qpos_goal=qpos_goal,
                    num_waypoints=num_waypoints,
                    planner_max_nodes=planner_max_nodes,
                    planner_max_retry=planner_max_retry,
                    planning_entity=planning_entity,
                    smooth_path=True,
                )
            except Exception as exc:
                print(
                    "[GenesisAdapter.plan_to_pose] Genesis motion planner raised "
                    f"{type(exc).__name__}: {exc} with smooth_path=True. "
                    "Retrying with smooth_path=False."
                )
                self._restore_planning_state(planning_state)
                try:
                    path, is_valid = self._run_genesis_plan_path(
                        robot,
                        qpos_goal=qpos_goal,
                        num_waypoints=num_waypoints,
                        planner_max_nodes=planner_max_nodes,
                        planner_max_retry=planner_max_retry,
                        planning_entity=planning_entity,
                        smooth_path=False,
                    )
                except Exception as retry_exc:
                    self._restore_planning_state(planning_state)
                    return self._plan_to_pose_ik_fallback(
                        target_pos=target_pos,
                        target_quat=target_quat,
                        num_waypoints=num_waypoints,
                        reason=(
                            "Genesis motion planner raised "
                            f"{type(retry_exc).__name__}: {retry_exc} "
                            "with smooth_path=False."
                        ),
                    )

            valid = bool(to_numpy(is_valid).reshape(-1)[0])
            if not valid:
                self._restore_planning_state(planning_state)
                return self._plan_to_pose_invalid_path_fallback(
                    target_pos=target_pos,
                    target_quat=target_quat,
                    num_waypoints=num_waypoints,
                    planner_max_nodes=planner_max_nodes,
                    planner_max_retry=planner_max_retry,
                    attached_entity=attached_entity,
                )

            waypoints = [to_numpy(waypoint).reshape(-1) for waypoint in path]
            if (
                attached_plan_debug_enabled()
                and attached_entity is not None
                and planning_entity is not None
            ):
                replay_attached_plan_contacts(
                    robot_adapter=self,
                    path=waypoints,
                    attached_entity=attached_entity,
                    planning_entity=planning_entity,
                )
            # waypoints.append(qpos_goal)
            return waypoints
        finally:
            if attached_pose_snapshot is not None:
                self._restore_attached_entity_pose(
                    attached_entity,
                    attached_pose_snapshot,
                )

    def cartesian_push_to_pose(
        self,
        *,
        target_pos: Any,
        target_quat: Any,
        open_width: float,
        step_size: float = 0.01,
        pos_tol: float | None = None,
        rot_tol: float | None = None,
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
            qpos_goal = self.solve_ik_to_pose(
                target_pos=waypoint_pos,
                target_quat=target_quat,
                init_qpos=qpos_goal,
                pos_tol=pos_tol,
                rot_tol=rot_tol,
                max_samples=1,
            )
            path.append(qpos_goal.copy())
        return path
