"""
Go2 walking policy loader and single-step runner. Uses Unisis entity API for state/control.
"""

import os
import pickle
from typing import Any, List

import torch

try:
    from rsl_rl.runners import OnPolicyRunner
except ImportError as e:
    raise ImportError(
        "Go2 walking policy requires rsl-rl-lib. Install with uv: "
        "uv sync --extra go2   (or: uv sync --extra train)"
    ) from e


def _to_obs_tensor(x: Any, device: torch.device) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=torch.float32, device=device)
    else:
        x = x.to(device).float()
    return x.unsqueeze(0) if x.dim() == 1 else x


def _inv_quat(q: torch.Tensor) -> torch.Tensor:
    """Conjugate/inverse of unit quaternion in (w, x, y, z) layout."""
    out = q.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def _transform_by_quat(v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector(s) v by unit quaternion(s) q in (w, x, y, z) layout."""
    q_w = q[..., 0:1]
    q_vec = q[..., 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a + b + c


class Go2PolicyRunner:
    """Load cfgs.pkl + model_*.pt; run_step(sim, entity, joint_names, commands) uses Unisis entity API."""

    def __init__(self, log_dir: str, ckpt: int, device: torch.device):
        self._device = device
        self._log_dir = log_dir
        cfgs_path = os.path.join(log_dir, "cfgs.pkl")
        if not os.path.isfile(cfgs_path):
            raise FileNotFoundError(
                f"Config not found: {cfgs_path}. Put cfgs.pkl and model_{{ckpt}}.pt in the directory or set --log-dir."
            )
        with open(cfgs_path, "rb") as f:
            env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)
        reward_cfg["reward_scales"] = {}
        env_cfg["base_init_quat"] = [1.0, 0.0, 0.0, -1.0]
        dtype = torch.float32

        class _EnvWrapper:
            def __init__(inner_self):
                inner_self.num_obs = obs_cfg["num_obs"]
                inner_self.num_actions = env_cfg["num_actions"]
                inner_self.num_envs = 1

            def get_observations(inner_self):
                obs = torch.zeros(
                    (inner_self.num_envs, inner_self.num_obs),
                    dtype=dtype,
                    device=device,
                )
                return obs, {"observations": {"critic": obs}}

            def get_privileged_observations(inner_self):
                return None

            def reset(inner_self):
                return inner_self.get_observations()

        env = _EnvWrapper()
        runner = OnPolicyRunner(env, train_cfg, log_dir, device=device)
        resume_path = os.path.join(log_dir, f"model_{ckpt}.pt")
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"Model not found: {resume_path}")
        runner.load(resume_path)
        self._policy = runner.get_inference_policy(device=device)
        self._env_cfg = env_cfg
        self._obs_scales = {
            "ang_vel": obs_cfg["obs_scales"]["ang_vel"],
            "dof_pos": obs_cfg["obs_scales"]["dof_pos"],
            "dof_vel": obs_cfg["obs_scales"]["dof_vel"],
        }
        lin_vel_scale = obs_cfg["obs_scales"]["lin_vel"]
        ang_vel_scale = obs_cfg["obs_scales"]["ang_vel"]
        self._commands_scale = torch.tensor(
            [lin_vel_scale, lin_vel_scale, ang_vel_scale], dtype=dtype, device=device
        )
        self._default_dof_pos = torch.tensor(
            [env_cfg["default_joint_angles"][n] for n in env_cfg["joint_names"]],
            dtype=dtype,
            device=device,
        )
        self._last_actions = torch.zeros(
            (1, env_cfg["num_actions"]), dtype=dtype, device=device
        )
        self._action_scale = float(env_cfg.get("action_scale", 0.5))
        self._clip_actions = float(env_cfg.get("clip_actions", 100.0))
        self._joint_names = list(env_cfg["joint_names"])
        self._simulate_action_latency = bool(
            env_cfg.get("simulate_action_latency", True)
        )
        self._global_gravity = torch.tensor(
            [0.0, 0.0, -1.0], dtype=torch.float32, device=device
        )

    def reset(self) -> None:
        """
        Reset policy state for a new episode. Call on scene reset (e.g. via
        sim.register_reset_callback) so last_actions do not carry over.
        """
        self._last_actions.zero_()

    def get_env_cfg(self) -> dict:
        return self._env_cfg

    def get_joint_names(self) -> List[str]:
        return self._joint_names

    def get_default_dof_pos(self) -> torch.Tensor:
        return self._default_dof_pos

    def get_last_actions(self) -> torch.Tensor:
        return self._last_actions

    def run_step(
        self,
        sim: Any,
        entity: Any,
        joint_names: List[str],
        commands: torch.Tensor,
    ) -> None:
        """One step: optional latency, read state via entity, build obs, policy, update last_actions, apply control via entity."""
        motors_dof_idx = entity.get_joint_indices(joint_names)
        motors_tensor = torch.tensor(
            motors_dof_idx, dtype=torch.long, device=self._device
        )
        actions_dof_idx = torch.argsort(motors_tensor)
        sorted_indices = sorted(motors_dof_idx)

        if self._simulate_action_latency:
            exec_actions = self._last_actions.clone()
            target_dof_pos = exec_actions * self._action_scale + self._default_dof_pos
            target_ordered = target_dof_pos[:, actions_dof_idx]
            entity.control_joint_positions(
                target_ordered[0].cpu().numpy().tolist(), sorted_indices
            )
            sim.step()

        base_quat = _to_obs_tensor(entity.get_orientation_quat(), self._device)
        base_ang_world = _to_obs_tensor(
            entity.get_angular_velocity_world(), self._device
        )
        dof_pos = _to_obs_tensor(entity.get_dof_positions(motors_dof_idx), self._device)
        dof_vel = _to_obs_tensor(
            entity.get_dof_velocities(motors_dof_idx), self._device
        )

        inv_base_quat = _inv_quat(base_quat)
        base_ang_vel = _transform_by_quat(base_ang_world, inv_base_quat)
        base_ang_vel = _to_obs_tensor(base_ang_vel, self._device)
        gravity_batch = self._global_gravity.unsqueeze(0).expand(1, 3)
        projected_gravity = _transform_by_quat(gravity_batch, inv_base_quat)
        projected_gravity = _to_obs_tensor(projected_gravity, self._device)
        scaled_cmd = (commands * self._commands_scale).to(self._device)
        if scaled_cmd.dim() == 1:
            scaled_cmd = scaled_cmd.unsqueeze(0)

        obs_buf = torch.cat(
            [
                base_ang_vel * self._obs_scales["ang_vel"],
                projected_gravity,
                scaled_cmd,
                (dof_pos - self._default_dof_pos) * self._obs_scales["dof_pos"],
                dof_vel * self._obs_scales["dof_vel"],
                self._last_actions,
            ],
            dim=-1,
        )
        raw_actions = self._policy(obs_buf)
        clipped = torch.clip(raw_actions, -self._clip_actions, self._clip_actions)
        self._last_actions.copy_(clipped)

        if not self._simulate_action_latency:
            target_dof_pos = clipped * self._action_scale + self._default_dof_pos
            target_ordered = target_dof_pos[:, actions_dof_idx]
            entity.control_joint_positions(
                target_ordered[0].cpu().numpy().tolist(), sorted_indices
            )
            sim.step()
