"""
G1 policy loading and single-step execution: GR00T WholeBodyControl ONNX, use Unisis entity API to read state/control.
"""

import os
from typing import Any, List, Tuple

import numpy as np

try:
    import onnxruntime as ort
except ImportError as e:
    raise ImportError(
        "G1 GR00T policy requires onnxruntime. Install: pip install onnxruntime"
    ) from e

from scipy.spatial.transform import Rotation as ScipyRotation


def _to_f32(x) -> np.ndarray:
    """Convert to (n,) float32, compatible with tensor/list."""
    return np.asarray(x, dtype=np.float32).flatten()


# ----- Policy: input 516 dimensions (6 frames×86 dimensions), output 15 dimensions (legs+waist increment) -----
OBS_FRAMES = 6
ACTION_SCALE = 0.25
ANG_VEL_SCALE = 0.5
DOF_VEL_SCALE = 0.05
CMD_SCALE = np.array(
    [2.0, 2.0, 0.25], dtype=np.float32
)  # Consistent with LeRobot gr00t_locomotion.py

# 29 joint order agreed by policy (may differ from URDF, needs mapping)
POLICY_JOINT_ORDER = [
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "waist_yaw",
    "waist_roll",
    "waist_pitch",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
]
DEFAULT_ANGLES_29 = np.array(
    [
        -0.1,
        0.0,
        0.0,
        0.3,
        -0.2,
        0.0,
        -0.1,
        0.0,
        0.0,
        0.3,
        -0.2,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    dtype=np.float32,
)
ARM_POSE_14 = np.array(
    [
        0.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
    ],
    dtype=np.float32,
)

# Leg PD: different for Walk and Stand
LEG_KP_WALK = 3000
LEG_KV_WALK = 120
LEG_KP_STAND = 3000
LEG_KV_STAND = 300


def get_policy_joint_order(joint_names: List[str]) -> np.ndarray:
    """URDF joint order may differ from policy 29-dim order, build index by joint name: policy_order[g] = which dimension in policy."""
    out = np.full(len(joint_names), -1, dtype=np.int32)
    policy_lower = [s.lower() for s in POLICY_JOINT_ORDER]
    for g, name in enumerate(joint_names):
        n = (name or "").replace("_joint", "").replace("-", "_").strip().lower()
        for p, pl in enumerate(policy_lower):
            if n == pl or pl in n:
                out[g] = p
                break
    return out


class G1PolicyRunner:
    """Load GR00T WholeBodyControl ONNX; run_step(sim, entity, commands) uses Unisis entity API."""

    def __init__(
        self,
        onnx_path: str,
        default_height: float = 0.8,
        link_name: str = "pelvis",
        providers: List[str] = None,
    ):
        if not os.path.isfile(onnx_path):
            raise FileNotFoundError(f"ONNX not found: {onnx_path}")
        self._onnx_path = onnx_path
        self._session = ort.InferenceSession(
            onnx_path,
            providers=providers or ["CPUExecutionProvider"],
        )
        self._default_height = default_height
        self._link_name = link_name
        self._env_cfg = {
            "base_init_pos": [0.0, 0.0, default_height],
            "base_init_quat": [1.0, 0.0, 0.0, 0.0],
            "joint_names": list(POLICY_JOINT_ORDER),
        }
        # Filled by setup_entity
        self._motors_dof_idx: List[int] = []
        self._joint_names: List[str] = []
        self._n_motors: int = 0
        self._policy_order: np.ndarray = np.array([], dtype=np.int32)
        # Step state
        self._obs_buffer: List[np.ndarray] = [
            np.zeros(86, dtype=np.float32) for _ in range(OBS_FRAMES)
        ]
        self._prev_action_15 = np.zeros(15, dtype=np.float32)
        self._last_target: np.ndarray = np.zeros(0, dtype=np.float64)
        self._use_walk = "Walk" in os.path.basename(onnx_path)

    def reset(self) -> None:
        """
        Reset policy state for a new episode. Call on scene reset (e.g. via
        sim.register_reset_callback) so obs history, prev action, and last
        target do not carry over and cause inconsistent control after reset.
        """
        self._obs_buffer = [
            np.zeros(86, dtype=np.float32) for _ in range(OBS_FRAMES)
        ]
        self._prev_action_15 = np.zeros(15, dtype=np.float32)
        if self._last_target is not None and len(self._last_target) > 0:
            self._last_target.fill(0.0)

    def get_env_cfg(self) -> dict:
        return self._env_cfg

    def get_joint_names(self) -> List[str]:
        """Return policy 29-dim joint names (POLICY_JOINT_ORDER). After setup_entity, entity mapped names are _joint_names."""
        return self._env_cfg["joint_names"]

    def get_default_dof_pos(self) -> np.ndarray:
        """Return 29-dim default joint angles, for initialization or reference."""
        return DEFAULT_ANGLES_29.copy()

    def setup_entity(self, entity: Any) -> Tuple[List[int], List[str], int]:
        """
        Take joints mappable to policy from entity, set PD and force limits.
        返回 (motors_dof_idx, joint_names, n_motors)。
        """
        joints = entity.get_joints()
        names_all = [j["name"] for j in joints if j.get("dof_index") is not None]
        if not names_all:
            return [], [], 0
        policy_order = get_policy_joint_order(names_all)
        names = [names_all[g] for g in range(len(names_all)) if policy_order[g] >= 0]
        n = len(names)
        if n == 0:
            return [], [], 0
        motors_dof_idx = entity.get_joint_indices(names)
        kp = np.ones(n) * 1000
        kv = np.ones(n) * 100
        if n >= 12:
            kp_leg = LEG_KP_WALK if self._use_walk else LEG_KP_STAND
            kv_leg = LEG_KV_WALK if self._use_walk else LEG_KV_STAND
            kp[:12], kv[:12] = kp_leg, kv_leg
        entity.set_joint_gains(kp, kv, motors_dof_idx)
        entity.set_joint_force_range(
            np.ones(n) * -100, np.ones(n) * 100, motors_dof_idx
        )
        self._motors_dof_idx = motors_dof_idx
        self._joint_names = names
        self._n_motors = n
        self._policy_order = get_policy_joint_order(names)
        self._last_target = np.zeros(n, dtype=np.float64)
        return motors_dof_idx, names, n

    def get_missing_policy_joint_names(self) -> List[str]:
        """Call after setup_entity: return policy joint names without corresponding entity joints."""
        if self._n_motors == 0:
            return list(POLICY_JOINT_ORDER)
        mapped = set(int(x) for x in self._policy_order)
        missing = set(range(29)) - mapped
        return [POLICY_JOINT_ORDER[i] for i in sorted(missing)]

    def _get_state_for_policy(
        self, entity: Any
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Read current state from simulation, convert to policy input: qpos/qvel(29-dim), gravity direction, angular velocity."""
        qpos_g = _to_f32(entity.get_dof_positions(self._motors_dof_idx))
        qvel_g = _to_f32(entity.get_dof_velocities(self._motors_dof_idx))
        qpos_g = np.resize(qpos_g, 29)
        qvel_g = np.resize(qvel_g, 29)
        qpos = np.zeros(29, dtype=np.float32)
        qvel = np.zeros(29, dtype=np.float32)
        for g in range(29):
            p = int(self._policy_order[g])
            if 0 <= p < 29:
                qpos[p], qvel[p] = qpos_g[g], qvel_g[g]

        quat = _to_f32(entity.get_link_orientation_quat(self._link_name))
        if quat.size >= 4:
            w, x, y, z = quat[0], quat[1], quat[2], quat[3]
            R = ScipyRotation.from_quat([x, y, z, w])
            gravity = R.inv().apply([0.0, 0.0, -1.0]).astype(np.float32)
        else:
            gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        ang_vel = entity.get_link_angular_velocity(self._link_name)
        ang_vel = np.asarray(ang_vel, dtype=np.float32).flatten()[:3] * ANG_VEL_SCALE
        ang_vel = np.resize(ang_vel, 3)
        return qpos, qvel, gravity, ang_vel

    @staticmethod
    def _build_obs_86(
        qpos: np.ndarray,
        qvel: np.ndarray,
        gravity: np.ndarray,
        ang_vel: np.ndarray,
        prev_action_15: np.ndarray,
        height_cmd: float,
        cmd_vx: float,
    ) -> np.ndarray:
        """Assemble single frame 86-dim observation."""
        cmd = (np.array([cmd_vx, 0.0, 0.0], dtype=np.float32) * CMD_SCALE).astype(
            np.float32
        )
        orient = np.zeros(3, dtype=np.float32)
        jpos_rel = (qpos - DEFAULT_ANGLES_29).astype(np.float32)
        jvel = (qvel * DOF_VEL_SCALE).astype(np.float32)
        obs = np.concatenate(
            [
                cmd,
                [np.float32(height_cmd)],
                orient,
                ang_vel,
                gravity,
                jpos_rel,
                jvel,
                prev_action_15,
            ]
        ).astype(np.float32)
        return np.resize(obs, 86) if obs.size != 86 else obs

    def run_step(
        self,
        sim: Any,
        entity: Any,
        height_cmd: float = None,
        cmd_vx: float = 0.0,
    ) -> None:
        """
        Single step: read state → assemble 6 frames 516-dim obs → ONNX inference → get 15-dim action convert to target angle → control.
        height_cmd defaults to default_height from initialization.
        """
        if self._n_motors == 0:
            raise RuntimeError("G1PolicyRunner: call setup_entity(entity) first")
        height_cmd = height_cmd if height_cmd is not None else self._default_height

        qpos, qvel, gravity, ang_vel = self._get_state_for_policy(entity)
        obs_86 = self._build_obs_86(
            qpos,
            qvel,
            gravity,
            ang_vel,
            self._prev_action_15,
            height_cmd=height_cmd,
            cmd_vx=cmd_vx,
        )
        self._obs_buffer.append(obs_86.copy())
        if len(self._obs_buffer) > OBS_FRAMES:
            self._obs_buffer.pop(0)
        obs_516 = np.concatenate(self._obs_buffer).astype(np.float32)
        obs_516 = np.resize(obs_516, 516)
        inp = obs_516.reshape(1, -1)
        name_in = self._session.get_inputs()[0].name
        action_15 = self._session.run(None, {name_in: inp})[0][0].astype(np.float32)
        self._prev_action_15[:] = action_15
        target_15 = DEFAULT_ANGLES_29[:15] + action_15 * ACTION_SCALE
        full_29 = np.concatenate([target_15, ARM_POSE_14]).astype(np.float64)
        target = np.zeros(self._n_motors, dtype=np.float64)
        for g in range(min(29, self._n_motors)):
            p = int(self._policy_order[g])
            if 0 <= p < 29:
                target[g] = full_29[p]
        self._last_target = target
        entity.control_joint_positions(target, self._motors_dof_idx)
