"""Unitree Go2 Backflip demo.

Run: uv run python -m examples.robot.locomotion.go2_backflip
Pass --policy-path /path/to/single.pt (checkpoint is not bundled).
Use --experiment double for a double-backflip checkpoint.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch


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


def _active_device() -> torch.device:
    return torch.device("cpu")


def _active_float_dtype() -> torch.dtype:
    return torch.float32


def _active_int_dtype() -> torch.dtype:
    return torch.int64

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
)
from unisis.utils import resolve_asset_path_preset

# -----------------------------
# Scene configuration used by main()
# -----------------------------

DT: float = 0.02


def _get_cfgs(exp_name: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    env_cfg = {
        "num_actions": 12,
        # joint/link names
        "default_joint_angles": {  # [rad]
            "FL_hip_joint": 0.0,
            "FR_hip_joint": 0.0,
            "RL_hip_joint": 0.0,
            "RR_hip_joint": 0.0,
            "FL_thigh_joint": 0.8,
            "FR_thigh_joint": 0.8,
            "RL_thigh_joint": 1.0,
            "RR_thigh_joint": 1.0,
            "FL_calf_joint": -1.5,
            "FR_calf_joint": -1.5,
            "RL_calf_joint": -1.5,
            "RR_calf_joint": -1.5,
        },
        "joint_names": [
            "FR_hip_joint",
            "FR_thigh_joint",
            "FR_calf_joint",
            "FL_hip_joint",
            "FL_thigh_joint",
            "FL_calf_joint",
            "RR_hip_joint",
            "RR_thigh_joint",
            "RR_calf_joint",
            "RL_hip_joint",
            "RL_thigh_joint",
            "RL_calf_joint",
        ],
        # PD
        "kp": 70.0,
        "kd": 3.0,
        # base pose
        "base_init_pos": [0.0, 0.0, 0.35],
        # Match the initialization in `examples2/locomotion/go2_backflip.py` (identity = [0,0,0,1]).
        # Otherwise orientation, projected gravity, and observations become misaligned, causing the policy to fall.
        "base_init_quat": [0.0, 0.0, 0.0, 1.0],
        "action_scale": 0.5,
        "simulate_action_latency": True,
        "clip_actions": 100.0,
    }

    if exp_name == "single":
        env_cfg["episode_length_s"] = 2.0
    elif exp_name == "double":
        env_cfg["episode_length_s"] = 3.0
    else:
        raise ValueError(f"Unknown exp_name: {exp_name}")

    obs_cfg = {
        "num_obs": 60,
        "obs_scales": {
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
    }

    return env_cfg, obs_cfg


# -----------------------------
# Runtime state (initialized in setup / first policy call)
# -----------------------------

_robot_entity_id: Optional[str] = None
_policy: Optional[torch.jit.ScriptModule] = None

_env_cfg: Optional[Dict[str, Any]] = None
_obs_scales: Optional[Dict[str, float]] = None

_global_gravity: Optional[torch.Tensor] = None
_default_dof_pos: Optional[torch.Tensor] = None
_motors_dof_idx: Optional[List[int]] = None
_actions_dof_idx: Optional[torch.Tensor] = None
_init_dof_pos_qpos: Optional[torch.Tensor] = None

_actions: Optional[torch.Tensor] = None
_last_actions: Optional[torch.Tensor] = None
_step_count: int = 0
_max_episode_length: int = 1


def _resolve_motors_dof_idx(backend: Any, joint_names: List[str]) -> List[int]:
    """
    Genesis exposes joint DOF indices in several forms:
    - `dofs_idx_local`: preferred entity-local indices, suitable for set_dofs_* APIs.
    - `dof_start`: may be global or offset indices in some scenes/versions, causing out-of-bounds GPU errors.
    Resolve and check bounds here to prevent an AcceleratorError with "index out of bounds: 0..N".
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
        raise ValueError(f"Cannot resolve DOF indices for these joints: {missing}")

    # Get the DOF count when available to validate before entering torch/GPU code.
    n_dofs: Optional[int] = None
    for attr in ("n_dofs_local", "n_dofs"):
        if hasattr(backend, attr):
            try:
                n_dofs = int(getattr(backend, attr))
                break
            except Exception:
                pass
    if n_dofs is None and hasattr(backend, "get_dofs_position"):
        try:
            all_pos = backend.get_dofs_position()
            # torch.Tensor: shape (..., n_dofs) or (n_dofs,)
            if hasattr(all_pos, "shape"):
                n_dofs = int(all_pos.shape[-1])
            else:
                n_dofs = int(len(all_pos))
        except Exception:
            pass

    if n_dofs is not None:
        oob = [
            (name, idx)
            for name, idx in zip(joint_names, motors)
            if idx < 0 or idx >= n_dofs
        ]
        if oob:
            raise ValueError(
                f"Motor DOF indices out of bounds (n_dofs={n_dofs}): {oob}. "
                "This usually indicates the wrong joint index field or different index semantics in the URDF/Genesis version."
            )

    return motors


def setup(sim: Unisis, policy_path: Optional[Path], exp_name: str) -> None:
    """
    setup(): add scene entities and load the policy.
    main() creates and builds the scene; this function only calls add_entity.
    """
    global _robot_entity_id, _policy
    global _env_cfg, _obs_scales, _global_gravity, _default_dof_pos
    global _actions, _last_actions, _step_count, _max_episode_length

    env_cfg, obs_cfg = _get_cfgs(exp_name)

    # ground
    # Prefer the built-in static plane: it cannot fall under gravity and is safer than a URDF plane.
    sim.add_entity(
        {
            "id": "ground",
            "type": "plane",
            "position": [0.0, 0.0, 0.0],
        }
    )

    # robot
    robot = sim.add_entity(
        {
            "id": "go2",
            "type": "urdf",
            "file": resolve_asset_path_preset("go2"),
            "position": env_cfg["base_init_pos"],
            "rotation": env_cfg["base_init_quat"],
        }
    )
    _robot_entity_id = robot.id

    dev = _active_device()
    f_dtype = _active_float_dtype()
    # policy (TorchScript)
    if policy_path is not None and policy_path.is_file():
        _policy = torch.jit.load(policy_path, map_location=dev)
        _policy.to(device=dev)
        _policy.eval()
    else:
        _policy = None
        print(
            "[WARNING] No Go2 backflip checkpoint provided (--policy-path); running in standing-pose mode."
        )

    _env_cfg = env_cfg
    _obs_scales = obs_cfg["obs_scales"]

    _global_gravity = torch.tensor(
        [0.0, 0.0, -1.0], dtype=f_dtype, device=dev
    )
    _default_dof_pos = torch.tensor(
        [env_cfg["default_joint_angles"][name] for name in env_cfg["joint_names"]],
        dtype=f_dtype,
        device=dev,
    )

    _actions = torch.zeros(
        (1, env_cfg["num_actions"]), dtype=f_dtype, device=dev
    )
    _last_actions = torch.zeros_like(_actions)

    _step_count = 0
    _max_episode_length = int(round(env_cfg["episode_length_s"] / DT))
    if _max_episode_length <= 0:
        _max_episode_length = 1

    print(
        f"[Script] Go2 backflip setup complete: exp={exp_name}, policy={policy_path}, max_steps={_max_episode_length}"
    )


def reset(sim: Unisis) -> None:
    """reset(): reset the robot state at the start of each episode."""
    global _step_count, _actions, _last_actions
    global _motors_dof_idx, _actions_dof_idx, _init_dof_pos_qpos

    _step_count = 0
    if _actions is not None:
        _actions.zero_()
    if _last_actions is not None:
        _last_actions.zero_()

    if _robot_entity_id is None or _env_cfg is None or _default_dof_pos is None:
        return

    entity = sim.get_entity(_robot_entity_id)
    if entity is None:
        return

    dev = _active_device()
    i_dtype = _active_int_dtype()
    if _motors_dof_idx is None:
        _motors_dof_idx = entity.get_joint_indices(_env_cfg["joint_names"])
        motors_dof_idx_tensor = torch.tensor(
            _motors_dof_idx, dtype=i_dtype, device=dev
        )
        _actions_dof_idx = torch.argsort(motors_dof_idx_tensor)
        entity.set_joint_gains(
            [_env_cfg["kp"]] * _env_cfg["num_actions"],
            [_env_cfg["kd"]] * _env_cfg["num_actions"],
            _motors_dof_idx,
        )

    entity.set_dofs_position(
        _default_dof_pos.cpu().numpy().tolist(),
        _motors_dof_idx,
    )


def _as_batch(x: Any, dev: torch.device, f_dtype: torch.dtype) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        t = torch.tensor(x, dtype=f_dtype, device=dev)
    else:
        t = x.to(device=dev, dtype=f_dtype)
    if t.dim() == 1:
        return t.unsqueeze(0)
    return t


def policy(sim: Unisis, obs: Dict[str, Any]) -> List[float]:
    """
    policy(): ignore the generic `obs` state dict and read Go2 state through the Unisis entity.
    Build the 60-dimensional backflip observation and return target joint angles in radians.
    """
    global _step_count, _actions, _last_actions

    if (
        _robot_entity_id is None
        or _env_cfg is None
        or _obs_scales is None
        or _default_dof_pos is None
        or _global_gravity is None
    ):
        return []

    entity = sim.get_entity(_robot_entity_id)
    if entity is None:
        return []

    dev = _active_device()
    f_dtype = _active_float_dtype()
    i_dtype = _active_int_dtype()
    global _motors_dof_idx, _actions_dof_idx
    if _motors_dof_idx is None:
        _motors_dof_idx = entity.get_joint_indices(_env_cfg["joint_names"])
        motors_dof_idx_tensor = torch.tensor(
            _motors_dof_idx, dtype=i_dtype, device=dev
        )
        _actions_dof_idx = torch.argsort(motors_dof_idx_tensor)

    if _policy is None:
        entity.control_joint_positions(
            _default_dof_pos.cpu().numpy().tolist(),
            _motors_dof_idx,
        )
        _step_count += 1
        return []

    # read state via Unisis entity
    base_quat = _as_batch(entity.get_orientation_quat(), dev, f_dtype)
    inv_base_quat = _inv_quat(base_quat)
    base_ang_vel = _as_batch(
        _transform_by_quat(
            _as_batch(entity.get_angular_velocity_world(), dev, f_dtype),
            inv_base_quat,
        ),
        dev,
        f_dtype,
    )
    projected_gravity = _as_batch(
        _transform_by_quat(_global_gravity.unsqueeze(0), inv_base_quat),
        dev,
        f_dtype,
    )

    dof_pos = _as_batch(entity.get_dof_positions(_motors_dof_idx), dev, f_dtype)
    dof_vel = _as_batch(entity.get_dof_velocities(_motors_dof_idx), dev, f_dtype)

    if _actions is None or _last_actions is None:
        _actions = torch.zeros(
            (1, _env_cfg["num_actions"]), dtype=f_dtype, device=dev
        )
        _last_actions = torch.zeros_like(_actions)

    # phase features
    phase = (
        torch.pi
        * torch.tensor([_step_count], dtype=f_dtype, device=dev).unsqueeze(1)
        / float(max(1, _max_episode_length))
    )
    phase_feats = torch.cat(
        [
            torch.sin(phase),
            torch.cos(phase),
            torch.sin(phase / 2.0),
            torch.cos(phase / 2.0),
            torch.sin(phase / 4.0),
            torch.cos(phase / 4.0),
        ],
        dim=-1,
    )

    obs_buf = torch.cat(
        [
            base_ang_vel * float(_obs_scales["ang_vel"]),
            projected_gravity,
            (dof_pos - _default_dof_pos) * float(_obs_scales["dof_pos"]),
            dof_vel * float(_obs_scales["dof_vel"]),
            _actions,
            _last_actions,
            phase_feats,
        ],
        dim=-1,
    )

    with torch.no_grad():
        new_actions = _policy(obs_buf)
        new_actions = torch.clip(
            new_actions, -_env_cfg["clip_actions"], _env_cfg["clip_actions"]
        )

    if _env_cfg.get("simulate_action_latency", True):
        exec_actions = _actions
    else:
        exec_actions = new_actions

    target_dof_pos = exec_actions * float(_env_cfg["action_scale"]) + _default_dof_pos

    _last_actions.copy_(exec_actions)
    _actions.copy_(new_actions)
    _step_count += 1

    entity.control_joint_positions(
        target_dof_pos[0].cpu().numpy().tolist(),
        _motors_dof_idx,
    )
    return []


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a Go2 backflip TorchScript policy under Unisis"
    )
    parser.add_argument(
        "--policy-path",
        default=None,
        type=Path,
        help="Path to a single/double backflip .pt checkpoint (optional; stands if omitted)",
    )
    parser.add_argument("--experiment", choices=("single", "double"), default="single")
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument(
        "-b",
        "--backend",
        choices=("g", "n", "m"),
        default="g",
        metavar="g|n|m",
        help="Physics backend: g=Genesis (default), n=Newton, m=MuJoCo",
    )
    parser.add_argument("-c", "--cpu", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync",
    )
    args = parser.parse_args()
    if args.policy_path is not None and not args.policy_path.is_file():
        parser.error(f"Policy checkpoint not found: {args.policy_path}")
    if args.frames <= 0:
        parser.error("--frames must be positive")

    enable_unity = bool(args.client and not args.headless)
    backend_name = {"g": "genesis", "n": "newton", "m": "mujoco"}[args.backend]
    sim = Unisis(
        backend=backend_name,
        service=None if not enable_unity else None,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    try:
        setup(sim, args.policy_path, args.experiment)
        sim.create_scene(
            auto_build=False,
            show_viewer=not args.headless,
            enable_unity_sync=enable_unity,
            sim_options=SimOptionsConfig(dt=DT, substeps=2),
            rigid_options=RigidOptionsConfig(
                enable_self_collision=False, tolerance=1e-5, max_collision_pairs=20
            ),
            camera=CameraConfig(
                camera_pos=(2.0, 0.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
                max_FPS=int(1 / DT),
            ),
        )
        build_kw = {"n_envs": 1} if backend_name == "genesis" else {}
        sim.build_scene(**build_kw)
        reset(sim)
        with torch.no_grad():
            for _ in range(args.frames):
                policy(sim, {})
                sim.step()
                time.sleep(DT)
    finally:
        sim.close_scene()


if __name__ == "__main__":
    main()
