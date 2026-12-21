"""ReplayEnv for playing back recorded 7D end-effector delta actions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from unisis.synthesis.env.base_env import BaseEnvConfig, UnisisBaseEnv
from unisis.synthesis.env.base_env_recording import (
    _axis_angle_to_rotmat,
    _get_default_open_width,
    _get_gripper_opening,
    _normalize_quat_wxyz,
    _quat_to_rotmat_wxyz,
    _rotmat_to_quat_wxyz,
    _to_numpy_action,
)


class ReplayEnv(UnisisBaseEnv):
    """Replay recorded 7D end-effector delta actions in a synthesis BaseEnv."""

    def __init__(
        self,
        config: BaseEnvConfig | None = None,
        *,
        scene_yaml_path: str | Path | None = None,
        libero_y_flip: bool = False,
        gripper_force_threshold: float = 0.012,
        hold_grasp_force: bool = True,
    ) -> None:
        super().__init__(config)
        self.scene_yaml_path = (
            Path(scene_yaml_path).resolve() if scene_yaml_path is not None else None
        )
        self.action_substeps = 1
        self.libero_y_flip = bool(libero_y_flip)
        if gripper_force_threshold < 0.0:
            raise ValueError("gripper_force_threshold must be non-negative.")
        self.gripper_force_threshold = float(gripper_force_threshold)
        self.hold_grasp_force = bool(hold_grasp_force)
        self._action_reference_ee_pos: np.ndarray | None = None
        self._action_reference_ee_quat: np.ndarray | None = None
        self._action_reference_gripper_opening: float | None = None

    def sync_action_state(self) -> None:
        adapter = self.require_robot_adapter()
        ee_pos, ee_quat = adapter.get_ee_pose()
        self._action_reference_ee_pos = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        self._action_reference_ee_quat = _normalize_quat_wxyz(ee_quat)
        self._action_reference_gripper_opening = _get_gripper_opening(adapter)

    def align_to_first_recorded_frame(self) -> None:
        """Match the recorder's first frame, which is captured after one sim step."""
        self.step()
        self.sync_action_state()

    def configure_action_frequency(self, *, replay_hz: float) -> None:
        dt = self.get_sim_dt_seconds()
        if dt <= 0.0:
            raise RuntimeError("Simulation dt must be positive.")
        if replay_hz <= 0.0:
            raise RuntimeError("Replay Hz must be positive.")
        self.action_substeps = max(1, int(round(1.0 / (float(replay_hz) * dt))))

    def step_action(
        self, action: Any, *, sync_reference: bool = False
    ) -> dict[str, Any]:
        """Execute one recorded action: [dx, dy, dz, d_rx, d_ry, d_rz, gripper]."""
        action_np = _to_numpy_action(action)
        if action_np.size < 6:
            raise ValueError(
                "Recorded action must have at least 6 values: "
                "[dx, dy, dz, d_rx, d_ry, d_rz]."
            )
        if sync_reference or (
            self._action_reference_ee_pos is None
            or self._action_reference_ee_quat is None
        ):
            self.sync_action_state()

        adapter = self.require_robot_adapter()
        delta_position = action_np[:3].astype(np.float64).copy()
        delta_axis_angle = action_np[3:6].astype(np.float64).copy()
        if self.libero_y_flip:
            delta_position[1] = -delta_position[1]
            delta_axis_angle[1] = -delta_axis_angle[1]

        current_pos = np.asarray(
            self._action_reference_ee_pos, dtype=np.float64
        ).reshape(3)
        current_quat = _normalize_quat_wxyz(self._action_reference_ee_quat)
        target_pos = current_pos + delta_position * 1
        target_rot = _axis_angle_to_rotmat(delta_axis_angle) @ _quat_to_rotmat_wxyz(
            current_quat
        )
        target_quat = _rotmat_to_quat_wxyz(target_rot)

        # IK + position control can accumulate drift relative to the original rollout.
        target_qpos = adapter.solve_ik_to_pose(
            target_pos=target_pos,
            target_quat=target_quat,
            init_qpos=adapter.get_current_qpos(),
        )
        adapter.control_motion_qpos(target_qpos)

        if action_np.size >= 7:
            max_opening = _get_default_open_width(adapter)
            gripper_action = float(action_np[6])
            target_opening = 0.0 if gripper_action > 0.0 else max_opening
            self._control_gripper(
                adapter,
                target_opening,
                gripper_action=gripper_action,
            )
            self._action_reference_gripper_opening = target_opening

        self._action_reference_ee_pos = target_pos
        self._action_reference_ee_quat = target_quat
        for _ in range(self.action_substeps):
            self._before_action_substep(adapter)
            self.step()

        actual_ee_pos, actual_ee_quat = adapter.get_ee_pose()
        return {
            "target_ee_pos": target_pos.copy(),
            "target_ee_quat": target_quat.copy(),
            "actual_ee_pos": np.asarray(actual_ee_pos, dtype=np.float64).reshape(3),
            "actual_ee_quat": _normalize_quat_wxyz(actual_ee_quat),
            "target_gripper_opening": float(
                self._action_reference_gripper_opening or 0.0
            ),
            "actual_gripper_opening": _get_gripper_opening(adapter),
        }

    def _before_action_substep(self, adapter: Any) -> None:
        """Optional controller update immediately before each action physics step."""

    def _control_gripper(
        self,
        adapter: Any,
        target_opening: float,
        *,
        gripper_action: float = -1.0,
    ) -> None:
        if gripper_action > 0.0 or target_opening <= self.gripper_force_threshold:
            adapter.close_gripper()
            if self.hold_grasp_force and hasattr(adapter, "apply_grasp_force"):
                adapter.apply_grasp_force()
            return
        adapter.open_gripper(target_opening)
