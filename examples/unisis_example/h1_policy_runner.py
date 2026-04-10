"""
H1 policy loading and single-step execution: unitree_rl_gym pretrained .pt (LSTM), use Unisis entity to read state/control.
Observation 41 dimensions, action 10 dimensions (10 leg joints), command [vx, vy, yaw_rate] controls stand/walk.
"""

import os
import time
from typing import Any, List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:
    torch = None

# Consistent with unitree_rl_gym legged_gym/envs/h1 / h1_config
OBS_SCALE_ANG_VEL = 0.25
OBS_SCALE_DOF_POS = 1.0
OBS_SCALE_DOF_VEL = 0.05
CMD_SCALE = np.array(
    [2.0, 2.0, 0.25], dtype=np.float32
)  # lin_vel_x, lin_vel_y, ang_vel_yaw
ACTION_SCALE = 0.25  # h1_config control.action_scale
PHASE_PERIOD = 0.8  # h1_env
# Control period: consistent with demo SIM_DT=0.02 (50Hz, same as G1/unitree deploy control_dt)
CONTROL_DT = 0.02

# 10 joints controlled by policy (consistent with h1_config default_joint_angles order)
H1_POLICY_JOINT_ORDER = [
    "left_hip_yaw_joint",
    "left_hip_roll_joint",
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_joint",
    "right_hip_yaw_joint",
    "right_hip_roll_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
    "right_ankle_joint",
]
DEFAULT_H1_LEG_10 = np.array(
    [
        0.0,
        0.0,
        -0.1,
        0.3,
        -0.2,
        0.0,
        0.0,
        -0.1,
        0.3,
        -0.2,
    ],
    dtype=np.float32,
)


def _to_f32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).flatten()


def get_policy_joint_order(joint_names: List[str]) -> np.ndarray:
    """URDF joint order -> policy 10-dim index. policy_order[urdf_idx] = policy dimension, -1 means not in policy."""
    out = np.full(len(joint_names), -1, dtype=np.int32)
    policy_lower = [s.lower().replace("_joint", "") for s in H1_POLICY_JOINT_ORDER]
    for g, name in enumerate(joint_names):
        n = (name or "").replace("_joint", "").replace("-", "_").strip().lower()
        for p, pl in enumerate(policy_lower):
            if n == pl or pl in n:
                out[g] = p
                break
    return out


class H1PolicyRunner:
    """Load unitree_rl_gym H1 pretrained .pt; run_step(sim, entity, cmd_vx, cmd_vy, cmd_yaw) uses Unisis to read state and control."""

    def __init__(self, policy_path: str, default_height: float = 1.0):
        if not os.path.isfile(policy_path):
            raise FileNotFoundError(f"H1 policy not found: {policy_path}")
        self._policy_path = policy_path
        self._default_height = default_height
        self._policy = None
        self._hidden = None
        self._policy_order: np.ndarray = np.array([], dtype=np.int32)
        self._motors_dof_idx: List[int] = []
        self._n_motors: int = 0
        self._last_actions = np.zeros(10, dtype=np.float32)
        self._step_count = 0
        self._debug_frames_remaining = 0
        self._debug_label = "policy"
        self._load_policy()

    def set_debug(self, frames: int, label: str = "policy") -> None:
        self._debug_frames_remaining = max(0, int(frames))
        self._debug_label = str(label or "policy")

    @staticmethod
    def _fmt(arr: np.ndarray, precision: int = 4) -> str:
        return np.array2string(
            np.asarray(arr, dtype=np.float32),
            precision=precision,
            suppress_small=False,
            separator=", ",
            max_line_width=1000,
        )

    def _load_policy(self) -> None:
        if torch is None:
            raise ImportError("H1 policy requires PyTorch: pip install torch")
        # unitree_rl_gym exports TorchScript (zip), must use jit.load; deploy_mujoco also uses jit.load
        try:
            self._policy = torch.jit.load(self._policy_path, map_location="cpu")
            if not callable(self._policy):
                raise RuntimeError("jit.load did not return callable")
        except Exception:
            ckpt = torch.load(self._policy_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                if "actor" in ckpt:
                    self._policy = ckpt["actor"]
                elif "model_state_dict" in ckpt:
                    self._policy = self._build_actor_from_state_dict(
                        ckpt["model_state_dict"]
                    )
                else:
                    self._policy = self._build_actor_from_state_dict(ckpt)
            else:
                self._policy = ckpt
            if not callable(getattr(self._policy, "forward", None)) and not callable(
                self._policy
            ):
                self._policy = self._build_fallback_actor()
        if getattr(self._policy, "eval", None):
            self._policy.eval()
        if getattr(self._policy, "reset_memory", None):
            try:
                self._policy.reset_memory()
            except Exception:
                pass

    def reset(self) -> None:
        """
        Reset policy state for a new episode. Call this on scene reset (e.g. from
        a callback registered via sim.register_reset_callback) so LSTM hidden
        state, last_actions, and step count do not carry over and cause
        inconsistent control right after reset.
        """
        if getattr(self._policy, "reset_memory", None):
            try:
                self._policy.reset_memory()
            except Exception:
                pass
        self._hidden = None
        self._last_actions.fill(0.0)
        self._step_count = 0

    def _build_actor_from_state_dict(self, state_dict: dict) -> Optional[Any]:
        """Try to build minimal actor based on state_dict keys; return None on failure."""
        try:
            from torch import nn

            num_in = 41
            num_out = 10
            # Common: mlp or lstm + mlp
            if any("lstm" in k.lower() for k in state_dict):

                class TinyLSTM(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.lstm = nn.LSTM(41, 64, 1, batch_first=True)
                        self.mlp = nn.Sequential(
                            nn.Linear(64, 32),
                            nn.ELU(),
                            nn.Linear(32, 10),
                        )
                        self._hidden = None

                    def forward(self, x):
                        if x.dim() == 2:
                            x = x.unsqueeze(1)
                        out, self._hidden = self.lstm(x, self._hidden)
                        return self.mlp(out[:, -1])

                    def reset_memory(self):
                        self._hidden = None

                m = TinyLSTM()
                # Only load matching ones
                m.load_state_dict(state_dict, strict=False)
                return m
            return None
        except Exception:
            return None

    def _build_fallback_actor(self) -> Any:
        """Placeholder actor without LSTM, outputs constant zero (standing)."""
        from torch import nn

        class StandOnly(nn.Module):
            def forward(self, x):
                return torch.zeros(x.shape[0], 10, device=x.device, dtype=x.dtype)

        return StandOnly()

    def get_env_cfg(self) -> dict:
        return {
            "base_init_pos": [0.0, 0.0, self._default_height],
            "joint_names": list(H1_POLICY_JOINT_ORDER),
        }

    def setup_entity(self, entity: Any) -> Tuple[List[int], List[str], int]:
        """Map entity joints to policy 10 dimensions; _motors_dof_idx is DOF index, policy order. Returns (motors_dof_idx, joint_names, n_motors)."""
        names = entity.get_joint_names()
        self._policy_order = get_policy_joint_order(names)
        # Collect joint names in policy dimension 0..9 order (existing in URDF)
        policy_ordered_names: List[str] = []
        for p in range(10):
            for g, name in enumerate(names):
                if int(self._policy_order[g]) == p:
                    policy_ordered_names.append(name)
                    break
        self._motors_dof_idx = (
            entity.get_joint_indices(policy_ordered_names)
            if policy_ordered_names
            else []
        )
        self._n_motors = len(self._motors_dof_idx)
        return self._motors_dof_idx, names, self._n_motors

    def _get_state_for_policy(
        self, entity: Any
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Read base angular velocity (body frame), gravity (body frame), 10-dim joint positions and velocities (policy order)."""
        if len(self._motors_dof_idx) < 10:
            dof_pos_10 = np.array(DEFAULT_H1_LEG_10, dtype=np.float32)
            dof_vel_10 = np.zeros(10, dtype=np.float32)
        else:
            dof_pos_10 = _to_f32(entity.get_dof_positions(self._motors_dof_idx))[:10]
            dof_vel_10 = _to_f32(entity.get_dof_velocities(self._motors_dof_idx))[:10]
        dof_pos_10 = np.resize(dof_pos_10, 10).astype(np.float32)
        dof_vel_10 = np.resize(dof_vel_10, 10).astype(np.float32)

        # Genesis throws error for non-existent link, use try to get base link; prioritize pelvis (H1 root link)
        base_link = None
        for candidate in ("pelvis", "torso_link", "torso"):
            try:
                if entity.get_link(candidate) is not None:
                    base_link = candidate
                    break
            except Exception:
                continue
        if base_link is None:
            try:
                names = entity.get_link_names()
                if names:
                    base_link = names[0]
            except Exception:
                pass
        if base_link is None:
            gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
            ang_vel = np.zeros(3, dtype=np.float32)
        else:
            try:
                quat = _to_f32(entity.get_link_orientation_quat(base_link))
                if quat.size >= 4:
                    from scipy.spatial.transform import Rotation as R

                    w, x, y, z = quat[0], quat[1], quat[2], quat[3]
                    gravity = (
                        R.from_quat([x, y, z, w])
                        .inv()
                        .apply([0.0, 0.0, -1.0])
                        .astype(np.float32)
                    )
                else:
                    gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                ang_vel = _to_f32(entity.get_link_angular_velocity(base_link))[:3]
            except Exception:
                gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                ang_vel = np.zeros(3, dtype=np.float32)
        return dof_pos_10, dof_vel_10, gravity, ang_vel

    @staticmethod
    def _build_obs_41(
        base_ang_vel: np.ndarray,
        projected_gravity: np.ndarray,
        commands: np.ndarray,
        dof_pos_10: np.ndarray,
        dof_vel_10: np.ndarray,
        last_actions: np.ndarray,
        phase: float,
    ) -> np.ndarray:
        """Assemble 41-dim observation (consistent with h1_env.compute_observations)."""
        cmd_scaled = (commands[:3] * CMD_SCALE).astype(np.float32)
        ang_vel_scaled = (base_ang_vel * OBS_SCALE_ANG_VEL).astype(np.float32)
        dof_pos_rel = ((dof_pos_10 - DEFAULT_H1_LEG_10) * OBS_SCALE_DOF_POS).astype(
            np.float32
        )
        dof_vel_scaled = (dof_vel_10 * OBS_SCALE_DOF_VEL).astype(np.float32)
        sin_phase = np.array([np.sin(2 * np.pi * phase)], dtype=np.float32)
        cos_phase = np.array([np.cos(2 * np.pi * phase)], dtype=np.float32)
        obs = np.concatenate(
            [
                ang_vel_scaled[:3],
                projected_gravity[:3],
                cmd_scaled[:3],
                dof_pos_rel,
                dof_vel_scaled,
                last_actions,
                sin_phase,
                cos_phase,
            ]
        )
        return np.resize(obs, 41).astype(np.float32)

    def run_step(
        self,
        sim: Any,
        entity: Any,
        cmd_vx: float = 0.0,
        cmd_vy: float = 0.0,
        cmd_yaw: float = 0.0,
    ) -> None:
        """Single step: read state → 41-dim obs → policy inference → 10-dim action to target angle → control."""
        if self._n_motors == 0 or len(self._motors_dof_idx) == 0:
            raise RuntimeError("H1PolicyRunner: call setup_entity(entity) first")

        dof_pos_10, dof_vel_10, gravity, ang_vel = self._get_state_for_policy(entity)
        commands = np.array([cmd_vx, cmd_vy, cmd_yaw], dtype=np.float32)
        phase = (self._step_count * CONTROL_DT) % PHASE_PERIOD / PHASE_PERIOD
        self._step_count += 1

        obs = self._build_obs_41(
            ang_vel,
            gravity,
            commands,
            dof_pos_10,
            dof_vel_10,
            self._last_actions,
            phase,
        )
        obs_t = torch.from_numpy(obs).float().unsqueeze(0)

        with torch.no_grad():
            out = self._policy(obs_t)
        # TorchScript / nn.Module may return tensor or tuple
        action = out[0] if isinstance(out, (tuple, list)) else out
        action = action.cpu().numpy().flatten()[:10]
        self._last_actions[:] = action

        target_10 = DEFAULT_H1_LEG_10 + action * ACTION_SCALE
        n = min(10, len(self._motors_dof_idx))
        if n == 0:
            return
        target_ordered = np.asarray(target_10[:n], dtype=np.float64)
        midx = self._motors_dof_idx[:n]
        if self._debug_frames_remaining > 0:
            print(
                f"[H1PolicyDebug][{self._debug_label}] step={self._step_count - 1} "
                f"cmd={self._fmt(commands[:3], precision=3)} "
                f"phase={phase:.4f}"
            )
            print(
                f"[H1PolicyDebug][{self._debug_label}] gravity={self._fmt(gravity)} "
                f"ang_vel={self._fmt(ang_vel)}"
            )
            print(
                f"[H1PolicyDebug][{self._debug_label}] dof_pos={self._fmt(dof_pos_10)}"
            )
            print(
                f"[H1PolicyDebug][{self._debug_label}] dof_vel={self._fmt(dof_vel_10)}"
            )
            print(
                f"[H1PolicyDebug][{self._debug_label}] action={self._fmt(action)}"
            )
            print(
                f"[H1PolicyDebug][{self._debug_label}] target={self._fmt(target_ordered)} "
                f"midx={midx}"
            )
            self._debug_frames_remaining -= 1
        # Only send PD targets, don't set_dofs_position every step, otherwise teleportation every frame creates artifacts and prone to fall backwards
        entity.control_joint_positions(target_ordered, midx)
