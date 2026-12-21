"""Cartesian translation, local-Z rotation, and gripper commands for teleop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

GripperCommand = Literal["keep", "open", "close"]


@dataclass(frozen=True, slots=True)
class TeleopAction:
    """World translation (m), gripper state, and EE-local Z rotation (rad)."""

    delta_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gripper: GripperCommand = "keep"
    delta_yaw_rad: float = 0.0


@dataclass(frozen=True, slots=True)
class TeleopResult:
    translation_applied: bool
    target_xyz: tuple[float, float, float]
    reason: str | None = None
    rotation_applied: bool = True


class TeleopController:
    """Track an EE target and send small IK and gripper commands to an adapter."""

    def __init__(
        self,
        adapter: Any,
        *,
        max_translation_step_m: float = 0.01,
        max_target_lag_m: float = 0.05,
        max_joint_step_rad: float = 0.5,
        max_rotation_step_rad: float = 0.05,
        max_rotation_lag_rad: float = 0.25,
    ) -> None:
        self.adapter = adapter
        self.max_translation_step_m = float(max_translation_step_m)
        self.max_target_lag_m = float(max_target_lag_m)
        self.max_joint_step_rad = float(max_joint_step_rad)
        self.max_rotation_step_rad = float(max_rotation_step_rad)
        self.max_rotation_lag_rad = float(max_rotation_lag_rad)
        limits = (
            self.max_translation_step_m,
            self.max_target_lag_m,
            self.max_joint_step_rad,
            self.max_rotation_step_rad,
            self.max_rotation_lag_rad,
        )
        if not all(np.isfinite(limit) and limit > 0 for limit in limits):
            raise ValueError("Teleop control limits must be finite and positive.")

        position, orientation = adapter.get_ee_pose()
        self.target_pos = np.asarray(position, dtype=np.float64).reshape(3).copy()
        self.target_quat = np.asarray(orientation, dtype=np.float64).reshape(4).copy()
        adapter.open_gripper()

    def apply(self, action: TeleopAction) -> TeleopResult:
        """Submit one command; the caller advances simulation after this returns."""
        delta = np.asarray(action.delta_xyz, dtype=np.float64)
        if delta.shape != (3,) or not np.all(np.isfinite(delta)):
            raise ValueError("delta_xyz must contain three finite meter values.")
        if np.linalg.norm(delta) > self.max_translation_step_m + 1e-12:
            raise ValueError(
                f"Translation exceeds {self.max_translation_step_m:g} m per update."
            )
        if action.gripper not in ("keep", "open", "close"):
            raise ValueError(f"Unsupported gripper command: {action.gripper!r}")
        yaw = float(action.delta_yaw_rad)
        if not np.isfinite(yaw):
            raise ValueError("delta_yaw_rad must be a finite radian value.")
        if abs(yaw) > self.max_rotation_step_rad + 1e-12:
            raise ValueError(
                f"Rotation exceeds {self.max_rotation_step_rad:g} rad per update."
            )

        translation_applied = True
        rotation_applied = True
        reason = None
        if np.any(delta) or yaw:
            current_pos, current_quat = self.adapter.get_ee_pose()
            current_pos = np.asarray(current_pos, dtype=np.float64).reshape(3)
            if np.linalg.norm(self.target_pos - current_pos) > self.max_target_lag_m:
                self.target_pos = current_pos.copy()
            if yaw:
                current_quat = np.asarray(current_quat, dtype=np.float64).reshape(4)
                current_quat = current_quat / np.linalg.norm(current_quat)
                target_quat = self.target_quat / np.linalg.norm(self.target_quat)
                rotation_lag = 2.0 * np.arccos(
                    np.clip(abs(np.dot(target_quat, current_quat)), 0.0, 1.0)
                )
                if rotation_lag > self.max_rotation_lag_rad:
                    self.target_quat = current_quat.copy()
            candidate = self.target_pos + delta
            candidate_quat = self.target_quat.copy()
            if yaw:
                # Right-multiply wxyz by the local-Z incremental quaternion.
                w, x, y, z = self.target_quat
                cosine, sine = np.cos(yaw / 2.0), np.sin(yaw / 2.0)
                candidate_quat = np.array(
                    (
                        w * cosine - z * sine,
                        x * cosine + y * sine,
                        y * cosine - x * sine,
                        z * cosine + w * sine,
                    ),
                    dtype=np.float64,
                )
                candidate_quat /= np.linalg.norm(candidate_quat)
            try:
                current_qpos = np.asarray(
                    self.adapter.get_current_qpos(), dtype=np.float64
                ).reshape(-1)
                target_qpos = np.asarray(
                    self.adapter.solve_ik_to_pose(
                        target_pos=candidate,
                        target_quat=candidate_quat,
                        init_qpos=current_qpos,
                    ),
                    dtype=np.float64,
                ).reshape(-1)
                if target_qpos.shape != current_qpos.shape or not np.all(
                    np.isfinite(target_qpos)
                ):
                    raise ValueError("IK returned an invalid joint target")
                motion_indices = self.adapter.get_motion_joint_indices()
                if motion_indices is None:
                    motion_indices = list(range(target_qpos.size))
                joint_step = np.max(
                    np.abs(target_qpos[motion_indices] - current_qpos[motion_indices])
                )
                if joint_step > self.max_joint_step_rad:
                    raise ValueError(
                        f"IK joint step {joint_step:.3f} rad exceeds limit"
                    )
                self.adapter.control_motion_qpos(target_qpos)
                self.target_pos = candidate
                self.target_quat = candidate_quat
            except (RuntimeError, ValueError, NotImplementedError) as exc:
                translation_applied = not np.any(delta)
                rotation_applied = not bool(yaw)
                reason = str(exc)

        if action.gripper == "open":
            self.adapter.open_gripper()
        elif action.gripper == "close":
            self.adapter.close_gripper()

        return TeleopResult(
            translation_applied=translation_applied,
            target_xyz=tuple(float(value) for value in self.target_pos),
            reason=reason,
            rotation_applied=rotation_applied,
        )
