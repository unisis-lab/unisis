"""Fixed Cartesian translation and gripper commands for manual control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

GripperCommand = Literal["keep", "open", "close"]


@dataclass(frozen=True, slots=True)
class TeleopAction:
    """One control update: world-frame translation in meters and gripper state."""

    delta_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gripper: GripperCommand = "keep"


@dataclass(frozen=True, slots=True)
class TeleopResult:
    translation_applied: bool
    target_xyz: tuple[float, float, float]
    reason: str | None = None


class TeleopController:
    """Track an EE target and send small IK and gripper commands to an adapter."""

    def __init__(
        self,
        adapter: Any,
        *,
        max_translation_step_m: float = 0.01,
        max_target_lag_m: float = 0.05,
        max_joint_step_rad: float = 0.5,
    ) -> None:
        self.adapter = adapter
        self.max_translation_step_m = float(max_translation_step_m)
        self.max_target_lag_m = float(max_target_lag_m)
        self.max_joint_step_rad = float(max_joint_step_rad)
        limits = (
            self.max_translation_step_m,
            self.max_target_lag_m,
            self.max_joint_step_rad,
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

        translation_applied = True
        reason = None
        if np.any(delta):
            current_pos, _ = self.adapter.get_ee_pose()
            current_pos = np.asarray(current_pos, dtype=np.float64).reshape(3)
            if np.linalg.norm(self.target_pos - current_pos) > self.max_target_lag_m:
                self.target_pos = current_pos.copy()
            candidate = self.target_pos + delta
            try:
                current_qpos = np.asarray(
                    self.adapter.get_current_qpos(), dtype=np.float64
                ).reshape(-1)
                target_qpos = np.asarray(
                    self.adapter.solve_ik_to_pose(
                        target_pos=candidate,
                        target_quat=self.target_quat,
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
            except (RuntimeError, ValueError, NotImplementedError) as exc:
                translation_applied = False
                reason = str(exc)

        if action.gripper == "open":
            self.adapter.open_gripper()
        elif action.gripper == "close":
            self.adapter.close_gripper()

        return TeleopResult(
            translation_applied=translation_applied,
            target_xyz=tuple(float(value) for value in self.target_pos),
            reason=reason,
        )
