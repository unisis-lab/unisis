"""Unitree Go2 Backflip 示例（基于 `examples2/locomotion/go2_backflip.py`）。

Run: uv run python -m examples.robot.go2_backflip_g
Pass --policy-path /path/to/single.pt (checkpoint is not bundled).
Use --experiment double for a double-backflip checkpoint.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import genesis as gs
import torch
from genesis.utils.geom import inv_quat, transform_by_quat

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
        # 关键：对齐 `examples2/locomotion/go2_backflip.py` 的初始化（identity = [0,0,0,1]）
        # 否则会导致姿态/重力投影/观测分布错位，policy 直接跌倒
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
    Genesis 里 joint 的 DOF 索引有多种表示：
    - `dofs_idx_local`：推荐，本 entity 的本地 dof 索引（最稳定，适用于 set_dofs_* 等接口）
    - `dof_start`：在某些场景/版本里可能是全局/偏移后的索引，可能越界导致 GPU 侧直接报错
    这里统一解析并做越界检查，避免出现 “index out of bounds: 0..N” 的 AcceleratorError。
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

    # Best-effort 获取 DOF 数，用于提前校验（防止在 torch/GPU 侧崩溃）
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
                f"motor DOF 索引越界（n_dofs={n_dofs}）：{oob}。"
                "这通常表示用错了 joint 的索引字段，或 URDF/Genesis 版本导致索引含义变化。"
            )

    return motors


def setup(sim: Unisis, policy_path: Path, exp_name: str) -> None:
    """
    setup()：添加场景实体 + 加载策略。
    注意：scene 的创建/build 由 main() 负责；这里仅 add_entity。
    """
    global _robot_entity_id, _policy
    global _env_cfg, _obs_scales, _global_gravity, _default_dof_pos
    global _actions, _last_actions, _step_count, _max_episode_length

    env_cfg, obs_cfg = _get_cfgs(exp_name)

    # ground
    # 优先用内置 plane（静态地面，不会受重力“往下掉”）；比 URDF plane 更稳妥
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

    # policy（torchscript）
    _policy = torch.jit.load(policy_path)
    _policy.to(device=gs.device)
    _policy.eval()

    _env_cfg = env_cfg
    _obs_scales = obs_cfg["obs_scales"]

    _global_gravity = torch.tensor(
        [0.0, 0.0, -1.0], dtype=gs.tc_float, device=gs.device
    )
    _default_dof_pos = torch.tensor(
        [env_cfg["default_joint_angles"][name] for name in env_cfg["joint_names"]],
        dtype=gs.tc_float,
        device=gs.device,
    )

    _actions = torch.zeros(
        (1, env_cfg["num_actions"]), dtype=gs.tc_float, device=gs.device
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
    """reset()：每个 episode 开始时重置机器人状态。"""
    global _step_count, _actions, _last_actions
    global _motors_dof_idx, _actions_dof_idx, _init_dof_pos_qpos

    _step_count = 0
    if _actions is not None:
        _actions.zero_()
    if _last_actions is not None:
        _last_actions.zero_()

    if _robot_entity_id is None or _env_cfg is None or _default_dof_pos is None:
        return

    backend = sim.get_scene_manager().get_backend_entity(_robot_entity_id)
    if backend is None:
        return

    # lazily init motor indices / gains once we have backend
    if _motors_dof_idx is None:
        _motors_dof_idx = _resolve_motors_dof_idx(backend, _env_cfg["joint_names"])
        motors_dof_idx_tensor = torch.tensor(
            _motors_dof_idx, dtype=gs.tc_int, device=gs.device
        )
        _actions_dof_idx = torch.argsort(motors_dof_idx_tensor)

        # 设置 PD
        backend.set_dofs_kp([_env_cfg["kp"]] * _env_cfg["num_actions"], _motors_dof_idx)
        backend.set_dofs_kv([_env_cfg["kd"]] * _env_cfg["num_actions"], _motors_dof_idx)

        # 关键：reset 的 qpos 里 12 个 DOF 顺序，必须对齐 Genesis/URDF 内部 joints 顺序
        # 参照 `examples2/locomotion/go2_env.py`：init_dof_pos = [default_joint_angles[joint.name] for joint in robot.joints[1:]]
        dof_list = []
        for j in getattr(backend, "joints", [])[1:]:
            jn = getattr(j, "name", None)
            if jn is None:
                continue
            dof_list.append(float(_env_cfg["default_joint_angles"].get(jn, 0.0)))
        if len(dof_list) != _env_cfg["num_actions"]:
            # 如果 URDF joints 数量不等于 12，退化为按 joint_names 顺序
            dof_list = [
                float(_env_cfg["default_joint_angles"].get(name, 0.0))
                for name in _env_cfg["joint_names"]
            ]
        _init_dof_pos_qpos = torch.tensor(dof_list, dtype=gs.tc_float, device=gs.device)

    init_base_pos = torch.tensor(
        _env_cfg["base_init_pos"], dtype=gs.tc_float, device=gs.device
    )
    init_base_quat = torch.tensor(
        _env_cfg["base_init_quat"], dtype=gs.tc_float, device=gs.device
    )

    # 注意：qpos 里的 dof 顺序必须用 `_init_dof_pos_qpos`（URDF joints 顺序）
    init_dof = (
        _init_dof_pos_qpos if _init_dof_pos_qpos is not None else _default_dof_pos
    )
    init_qpos = torch.concatenate((init_base_pos, init_base_quat, init_dof))
    backend.set_qpos(init_qpos, zero_velocity=True, skip_forward=True)


def _as_batch(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 1:
        return x.unsqueeze(0)
    return x


def policy(sim: Unisis, obs: Dict[str, Any]) -> List[float]:
    """
    policy()：忽略 `obs`（它是通用 state dict），直接从 Genesis backend 读 Go2 状态，
    构造 60 维 backflip observation，输出目标关节角（rad）。
    """
    global _step_count, _actions, _last_actions

    if (
        _robot_entity_id is None
        or _policy is None
        or _env_cfg is None
        or _obs_scales is None
        or _default_dof_pos is None
        or _global_gravity is None
    ):
        return []

    backend = sim.get_scene_manager().get_backend_entity(_robot_entity_id)
    if backend is None:
        return []

    # Lazy init motor indices if reset() hasn't run yet (e.g., episode 0 before reset hook)
    global _motors_dof_idx, _actions_dof_idx
    if _motors_dof_idx is None:
        _motors_dof_idx = _resolve_motors_dof_idx(backend, _env_cfg["joint_names"])
        motors_dof_idx_tensor = torch.tensor(
            _motors_dof_idx, dtype=gs.tc_int, device=gs.device
        )
        _actions_dof_idx = torch.argsort(motors_dof_idx_tensor)

    # read state
    base_quat = _as_batch(backend.get_quat())
    inv_base_quat = inv_quat(base_quat)
    base_ang_vel = _as_batch(transform_by_quat(backend.get_ang(), inv_base_quat))
    projected_gravity = _as_batch(transform_by_quat(_global_gravity, inv_base_quat))

    dof_pos = _as_batch(backend.get_dofs_position(_motors_dof_idx))
    dof_vel = _as_batch(backend.get_dofs_velocity(_motors_dof_idx))

    if _actions is None or _last_actions is None:
        _actions = torch.zeros(
            (1, _env_cfg["num_actions"]), dtype=gs.tc_float, device=gs.device
        )
        _last_actions = torch.zeros_like(_actions)

    # phase features
    phase = (
        torch.pi
        * torch.tensor([_step_count], dtype=gs.tc_float, device=gs.device).unsqueeze(1)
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

    # emulate action latency if enabled
    #
    # 关键：对齐 `examples2/locomotion/go2_backflip.py` 的时序
    # - obs 里 `actions` = 上一步输入给 step 的 action（a_{t-1}）
    # - obs 里 `last_actions` = 上一步实际执行的 action（延迟时等于 a_{t-2}）
    # 因此在本 step 执行时：
    # - 若开启 latency，本步实际执行的应是“上一条命令” `_actions`（a_{t-1}），不是 `_last_actions`
    if _env_cfg.get("simulate_action_latency", True):
        exec_actions = _actions
    else:
        exec_actions = new_actions

    # normalized action -> target joint angle
    target_dof_pos = exec_actions * float(_env_cfg["action_scale"]) + _default_dof_pos

    # update history for next step
    # 下一步 obs 需要：
    # - actions = a_t（本步输入）
    # - last_actions = 本步实际执行（latency 时为 a_{t-1}）
    _last_actions.copy_(exec_actions)
    _actions.copy_(new_actions)
    _step_count += 1

    # 直接控制关节，返回空 action，避免示例循环再次应用动作。
    # 关键：严格对齐 `examples2/locomotion/go2_backflip.py` / `go2_env.py` 的控制接口
    # - 控制的 12 个 motor dofs 在 Genesis 里是 slice(6, 18)
    # - 需要按 dof_start 排序后的顺序写入
    if _actions_dof_idx is None:
        # 理论上不会发生，兜底
        backend.control_dofs_position(target_dof_pos, _motors_dof_idx)
    else:
        backend.control_dofs_position(target_dof_pos[:, _actions_dof_idx], slice(6, 18))
    return []


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a Go2 backflip TorchScript policy in Genesis"
    )
    parser.add_argument(
        "--policy-path",
        required=True,
        type=Path,
        help="Path to a single/double backflip .pt checkpoint",
    )
    parser.add_argument("--experiment", choices=("single", "double"), default="single")
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if not args.policy_path.is_file():
        parser.error(f"Policy checkpoint not found: {args.policy_path}")
    if args.frames <= 0:
        parser.error("--frames must be positive")

    sim = Unisis(backend="genesis", device=Device.CPU if args.cpu else Device.GPU)
    sim.initialize()
    try:
        setup(sim, args.policy_path, args.experiment)
        sim.create_scene(
            auto_build=False,
            show_viewer=not args.headless,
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
        sim.build_scene(n_envs=1)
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
