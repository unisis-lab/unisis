"""
Unitree Go2 quadruped robot example.
This script demonstrates how to control a Unitree Go2 robot using a trained RL policy.

Usage:
    uv run unisis eval examples/go2/walk.py --frames -1
"""

import os
import pickle
from importlib import metadata
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from unisis import Unisis

try:
    try:
        if metadata.version("rsl-rl"):
            raise ImportError
    except metadata.PackageNotFoundError:
        if metadata.version("rsl-rl-lib") != "2.2.4":
            raise ImportError
except (metadata.PackageNotFoundError, ImportError) as e:
    raise ImportError(
        "Please uninstall 'rsl_rl' and install 'rsl-rl-lib==2.2.4'."
    ) from e
import genesis as gs
from genesis.utils.geom import inv_quat, transform_by_quat
from rsl_rl.runners import OnPolicyRunner

# Policy variables (initialized in setup)
_policy: Optional[torch.nn.Module] = None
_obs_scales: Optional[torch.Tensor] = None
_commands_scale: Optional[torch.Tensor] = None
_default_dof_pos: Optional[torch.Tensor] = None
_env_cfg: Optional[Dict] = None
_inv_base_init_quat: Optional[torch.Tensor] = None
_global_gravity: Optional[torch.Tensor] = None
_last_actions: Optional[torch.Tensor] = None
_commands: Optional[torch.Tensor] = None
_robot_entity_id: Optional[str] = None
_action_scale: float = 1.0
_actions_dof_idx: Optional[torch.Tensor] = None


def _resolve_motors_dof_idx(backend: Any, joint_names: List[str]) -> List[int]:
    """
    兼容不同 Genesis/URDF 版本下 joint 的 DOF 索引字段差异。
    优先使用 `dofs_idx_local[0]`（本地 dof 索引），避免使用 `dof_start` 时出现越界。
    """

    motors: List[int] = []
    missing: List[str] = []

    for name in joint_names:
        j = backend.get_joint(name)
        if j is None:
            missing.append(name)
            continue
        if hasattr(j, "dofs_idx_local") and getattr(j, "dofs_idx_local"):
            motors.append(int(j.dofs_idx_local[0]))
        elif hasattr(j, "dof_start"):
            motors.append(int(j.dof_start))
        else:
            missing.append(name)

    if missing:
        raise ValueError(f"无法解析这些 joint 的 DOF 索引: {missing}")
    return motors


class Go2EnvWrapper:
    """Minimal wrapper for OnPolicyRunner to work with Unisis."""

    def __init__(self, env_cfg, obs_cfg, num_envs=1):
        self.num_obs = obs_cfg["num_obs"]
        self.num_actions = env_cfg["num_actions"]
        self.num_envs = num_envs

    def get_observations(self):
        import genesis as gs

        # Return dummy observation for runner initialization
        obs = torch.zeros(
            (self.num_envs, self.num_obs), dtype=gs.tc_float, device=gs.device
        )
        extras = {"observations": {"critic": obs}}
        return obs, extras

    def get_privileged_observations(self):
        return None

    def reset(self):
        return self.get_observations()


def get_go2_urdf_path() -> str:
    """Get the Unitree Go2 URDF path from genesis assets."""
    import genesis as gs

    go2_path = os.path.join(
        os.path.dirname(gs.__file__), "assets/urdf/go2/urdf/go2.urdf"
    )
    return go2_path


def setup(sim: Unisis) -> None:
    """
    Setup function - configure scene with Go2 robot and load RL policy.
    """
    global _policy, _obs_scales, _commands_scale, _default_dof_pos
    global _env_cfg, _inv_base_init_quat, _global_gravity, _last_actions
    global _commands, _robot_entity_id, _action_scale, _actions_dof_idx

    # Add ground plane
    sim.add_entity(
        {
            "type": "plane",
            "position": [0, 0, 0],
        }
    )

    # Add Go2 robot (using URDF) with default initial position
    go2_path = get_go2_urdf_path()
    robot = sim.add_entity(
        {
            "type": "urdf",
            "file": go2_path,
            "position": [0, 0, 0.4],
            "rotation": [1, 0, 0, 0],
        }
    )
    _robot_entity_id = robot.id

    print(f"[Script] Added entities: plane, Unitree Go2 robot (id={_robot_entity_id})")

    # If log dir not found, use fallback trot gait
    log_dir = "logs/go2-walking"
    if not os.path.exists(log_dir):
        print(
            f"\033[31m[Script] Warning: {log_dir} not found. Using fallback trot gait policy.\033[0m"
        )
        # Set minimal env_cfg for fallback (note: genesis URDF uses RL/RR instead of BL/BR)
        _env_cfg = {
            "base_init_pos": [0, 0, 0.4],
            "base_init_quat": [1, 0, 0, 0],
            "num_actions": 12,
            "default_joint_angles": {
                "FL_hip_joint": 0.0,
                "FL_thigh_joint": 0.8,
                "FL_calf_joint": -1.5,
                "FR_hip_joint": 0.0,
                "FR_thigh_joint": 0.8,
                "FR_calf_joint": -1.5,
                "RL_hip_joint": 0.0,
                "RL_thigh_joint": 0.8,
                "RL_calf_joint": -1.5,
                "RR_hip_joint": 0.0,
                "RR_thigh_joint": 0.8,
                "RR_calf_joint": -1.5,
            },
            "joint_names": [
                "FL_hip_joint",
                "FL_thigh_joint",
                "FL_calf_joint",
                "FR_hip_joint",
                "FR_thigh_joint",
                "FR_calf_joint",
                "RL_hip_joint",
                "RL_thigh_joint",
                "RL_calf_joint",
                "RR_hip_joint",
                "RR_thigh_joint",
                "RR_calf_joint",
            ],
        }
        _setup_fallback(_env_cfg)
        return

    # Load configurations
    with open(os.path.join(log_dir, "cfgs.pkl"), "rb") as f:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)
    reward_cfg["reward_scales"] = {}

    # Load runner and policy
    env = Go2EnvWrapper(env_cfg, obs_cfg, num_envs=1)
    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)
    resume_path = os.path.join(log_dir, "model_100.pt")
    if not os.path.exists(resume_path):
        print(
            f"\033[31m[Script] Warning: {resume_path} not found. Using fallback trot gait policy.\033[0m"
        )
        return

    runner.load(resume_path)
    _policy = runner.get_inference_policy(device=gs.device)

    # Store configuration for observation construction
    _env_cfg = env_cfg
    _obs_scales = {
        "ang_vel": obs_cfg["obs_scales"]["ang_vel"],
        "dof_pos": obs_cfg["obs_scales"]["dof_pos"],
        "dof_vel": obs_cfg["obs_scales"]["dof_vel"],
    }
    _action_scale = env_cfg["action_scale"]

    _commands_scale = torch.tensor(
        [
            obs_cfg["obs_scales"]["lin_vel"],
            obs_cfg["obs_scales"]["lin_vel"],
            obs_cfg["obs_scales"]["ang_vel"],
        ],
        dtype=gs.tc_float,
        device=gs.device,
    )

    # Default joint positions
    _default_dof_pos = torch.tensor(
        [env_cfg["default_joint_angles"][name] for name in env_cfg["joint_names"]],
        dtype=gs.tc_float,
        device=gs.device,
    )

    # Quaternions for observation construction
    init_base_pos = torch.tensor(
        env_cfg["base_init_pos"], dtype=gs.tc_float, device=gs.device
    )
    init_base_quat = torch.tensor(
        env_cfg["base_init_quat"], dtype=gs.tc_float, device=gs.device
    )
    _inv_base_init_quat = inv_quat(init_base_quat)
    _global_gravity = torch.tensor(
        [0.0, 0.0, -1.0], dtype=gs.tc_float, device=gs.device
    )

    # Action and command buffers
    _last_actions = torch.zeros(
        (1, env_cfg["num_actions"]), dtype=gs.tc_float, device=gs.device
    )
    _commands = torch.tensor(
        [[1.0, 0.0, 0.0]], dtype=gs.tc_float, device=gs.device
    )  # Forward command

    print(f"[Script] Loaded RL policy from {resume_path}")


def _setup_fallback(env_cfg: Dict) -> None:
    """Setup fallback configuration for trot gait when policy is not available."""
    global _env_cfg, _default_dof_pos, _last_actions, _commands
    global _inv_base_init_quat, _global_gravity, _actions_dof_idx

    _env_cfg = env_cfg

    # Default joint positions
    _default_dof_pos = torch.tensor(
        [env_cfg["default_joint_angles"][name] for name in env_cfg["joint_names"]],
        dtype=gs.tc_float,
        device=gs.device,
    )

    # Quaternions for observation construction
    init_base_pos = torch.tensor(
        env_cfg["base_init_pos"], dtype=gs.tc_float, device=gs.device
    )
    init_base_quat = torch.tensor(
        env_cfg["base_init_quat"], dtype=gs.tc_float, device=gs.device
    )
    _inv_base_init_quat = inv_quat(init_base_quat)
    _global_gravity = torch.tensor(
        [0.0, 0.0, -1.0], dtype=gs.tc_float, device=gs.device
    )

    # Action and command buffers
    _last_actions = torch.zeros(
        (1, env_cfg["num_actions"]), dtype=gs.tc_float, device=gs.device
    )
    _commands = torch.tensor(
        [[1.0, 0.0, 0.0]], dtype=gs.tc_float, device=gs.device
    )  # Forward command

    _actions_dof_idx = None


def _fallback_trot_gait(obs: Dict[str, Any]) -> List[float]:
    """Simple trot gait fallback when policy is not loaded."""
    frame_idx = obs.get("_frame_index", 0)
    t = frame_idx * 0.06
    freq = 2.0
    amplitude = 0.4

    phase_fl = t * freq
    phase_fr = t * freq + np.pi
    phase_bl = t * freq + np.pi
    phase_br = t * freq

    action = [
        0.1 * np.sin(phase_fl),
        amplitude * np.sin(phase_fl),
        max(0, 0.3 * np.sin(phase_fl)),
        -0.1 * np.sin(phase_fr),
        amplitude * np.sin(phase_fr),
        max(0, 0.3 * np.sin(phase_fr)),
        -0.1 * np.sin(phase_bl),
        amplitude * np.sin(phase_bl),
        max(0, 0.3 * np.sin(phase_bl)),
        0.1 * np.sin(phase_br),
        amplitude * np.sin(phase_br),
        max(0, 0.3 * np.sin(phase_br)),
    ]
    return action


def policy(sim: Unisis, obs: Dict[str, Any]) -> List[float]:
    """
    Policy function - control Go2 robot using RL policy or fallback trot gait.

    Args:
        sim: Unisis simulator instance
        obs: Observation dictionary containing entity states

    Returns:
        Action list (12 joint positions)
    """
    global _policy, _obs_scales, _commands_scale, _default_dof_pos
    global _env_cfg, _inv_base_init_quat, _global_gravity, _last_actions
    global _commands, _robot_entity_id, _action_scale, _actions_dof_idx

    # Use RL policy if loaded
    if _policy is not None and _env_cfg is not None and _robot_entity_id is not None:
        # Get robot backend entity
        backend = sim.get_scene_manager().get_backend_entity(_robot_entity_id)

        if backend is None:
            print(
                "[Policy] Warning: Backend entity not ready, using fallback trot gait"
            )
            return _fallback_trot_gait(obs)

        # Compute DOF indices and actions_dof_idx if not yet computed
        global _actions_dof_idx
        if _actions_dof_idx is None:
            motors_list = _resolve_motors_dof_idx(backend, _env_cfg["joint_names"])
            motors_dof_idx = torch.tensor(
                motors_list,
                dtype=gs.tc_int,
                device=gs.device,
            )
            _actions_dof_idx = torch.argsort(motors_dof_idx)

        # Get DOF indices for each joint name
        dof_indices = _resolve_motors_dof_idx(backend, _env_cfg["joint_names"])

        dof_pos = backend.get_dofs_position(dof_indices)
        dof_vel = backend.get_dofs_velocity(dof_indices)

        base_quat = backend.get_quat()

        # Compute observation components
        base_ang_vel = backend.get_ang()
        inv_base_quat = inv_quat(base_quat)
        projected_gravity = transform_by_quat(_global_gravity, inv_base_quat)

        # Construct observation tensor [base_ang_vel(3), projected_gravity(3), commands(3),
        #                              dof_pos(12), dof_vel(12), actions(12)]
        # Ensure all tensors have batch dimension (2D)
        if base_ang_vel.dim() == 1:
            base_ang_vel = base_ang_vel.unsqueeze(0)
        if projected_gravity.dim() == 1:
            projected_gravity = projected_gravity.unsqueeze(0)
        if dof_pos.dim() == 1:
            dof_pos = dof_pos.unsqueeze(0)
        if dof_vel.dim() == 1:
            dof_vel = dof_vel.unsqueeze(0)

        obs_buf = torch.cat(
            [
                base_ang_vel * _obs_scales["ang_vel"],
                projected_gravity,
                _commands * _commands_scale,
                (dof_pos - _default_dof_pos) * _obs_scales["dof_pos"],
                dof_vel * _obs_scales["dof_vel"],
                _last_actions,
            ],
            dim=-1,
        )

        # Get action from policy
        with torch.no_grad():
            raw_actions = _policy(obs_buf)

        # Clip and scale actions: target = clip(raw) * action_scale + default_dof_pos
        clipped_actions = torch.clip(
            raw_actions, -_env_cfg["clip_actions"], _env_cfg["clip_actions"]
        )
        target_dof_pos = clipped_actions * _action_scale + _default_dof_pos

        # Store for next observation (clipped, not scaled)
        _last_actions.copy_(clipped_actions)

        # Control robot joints with target positions (reorder by sorted DOF indices)
        # The go2_env.py does: target_dof_pos[:, self.actions_dof_idx] for slice(6, 18)
        target_ordered = target_dof_pos[:, _actions_dof_idx]
        backend.control_dofs_position(target_ordered, slice(6, 18))

        # Convert to list (for recording compatibility)
        action = target_dof_pos.cpu().numpy().tolist()[0]
        return action

    # Fallback: simple trot gait
    return _fallback_trot_gait(obs)


def reset(sim: Unisis) -> None:
    """Reset function - called at the start of each episode."""
    global _last_actions
    if _last_actions is not None:
        _last_actions.zero_()

    # Reset robot to default joint positions (scene is built, backend available)
    if (
        _robot_entity_id is not None
        and _default_dof_pos is not None
        and _env_cfg is not None
    ):
        backend = sim.get_scene_manager().get_backend_entity(_robot_entity_id)
        if backend is not None:
            default_joint_angles = [
                _env_cfg["default_joint_angles"][name]
                for name in _env_cfg["joint_names"]
            ]
            dof_indices = _resolve_motors_dof_idx(backend, _env_cfg["joint_names"])
            backend.set_dofs_position(default_joint_angles, dof_indices)

    print("[Script] Episode reset")


# Recording configuration
RECORD_CONFIG = {
    "language_instruction": "Trot forward with the quadruped robot",
}

# Camera configuration for multi-view recording
CAMERAS = [
    {
        "key": "observation.images",
        "pos": (0, -1.5, 0.4),  # Side view
        "lookat": (0, 0, 0.35),
        "res": (640, 480),
        "fov": 45,
    },
    {
        "key": "observation.images.top",
        "pos": (0, 0, 1.5),  # Top view
        "lookat": (0, 0, 0.35),
        "res": (640, 480),
        "fov": 50,
    },
    {
        "key": "observation.images.front",
        "pos": (0, -2, 0.5),  # Front view
        "lookat": (0, 0, 0.35),
        "res": (640, 480),
        "fov": 45,
    },
]


if __name__ == "__main__":
    print(
        "This script should be run with: uv run unisis eval examples/go2/go2_walk.py --frames -1"
    )
    print("Use --record flag to enable recording")
