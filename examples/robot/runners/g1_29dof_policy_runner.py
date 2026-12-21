"""
G1 policy runner for Unisis: loads a ``unitree_g1`` YAML + TorchScript ``.pt`` (same layout as
``newton/examples/robot/example_robot_policy.py``). Used by ``g1_29dof_walk_gn.py``, which is pinned
to the **g1_23dof** bundle (``g1_minimal.usd``, ``g1_23dof.yaml``, ``mjw_g1_23DOF.pt``).
"""

from __future__ import annotations

import os
from typing import Any, List, Optional

import numpy as np
import torch
import yaml

try:
    import warp as wp
except ImportError:
    wp = None  # type: ignore

try:
    import newton
    from newton import JointTargetMode
except ImportError:
    newton = None  # type: ignore
    JointTargetMode = None  # type: ignore

# World-frame root height (m). Native ``example_robot_policy`` uses ~0.76; Unisis Genesis+USD benefits from a bit
# more clearance vs the ground plane — keep Newton ``setup_newton_initial`` and Genesis ``apply_genesis_initial_pose`` in sync.
G1_29DOF_ROOT_Z = 0.84


@torch.jit.script
def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Same as newton example_robot_policy."""
    q_w = q[..., 3]
    q_vec = q[..., :3]
    a = v * (2.0 * q_w**2 - 1.0).unsqueeze(-1)
    b = torch.cross(q_vec, v, dim=-1) * q_w.unsqueeze(-1) * 2.0
    if q_vec.dim() == 2:
        c = (
            q_vec
            * torch.bmm(q_vec.view(q.shape[0], 1, 3), v.view(q.shape[0], 3, 1)).squeeze(
                -1
            )
            * 2.0
        )
    else:
        c = q_vec * torch.einsum("...i,...i->...", q_vec, v).unsqueeze(-1) * 2.0
    return a - b + c


def _joint_coord_list(jq: Any) -> list:
    """Warp/NumPy/list joint arrays -> plain float list for torch (matches native indexing)."""
    if jq is None:
        return []
    if hasattr(jq, "numpy"):
        return jq.numpy().tolist()
    if isinstance(jq, np.ndarray):
        return jq.tolist()
    return list(jq)


def compute_obs(
    actions: torch.Tensor,
    state: Any,
    joint_pos_initial: torch.Tensor,
    device: str,
    indices: torch.Tensor,
    gravity_vec: torch.Tensor,
    command: torch.Tensor,
) -> torch.Tensor:
    """Aligned with newton.examples.robot.example_robot_policy.compute_obs.

    When ``state`` is a Newton ``State`` with Warp arrays, use the same indexing as upstream
    (``joint_q[3:7]``, etc.) via NumPy — avoids list round-trip differences.
    """
    jq_w = getattr(state, "joint_q", None)
    jqd_w = getattr(state, "joint_qd", None)
    if (
        jq_w is not None
        and hasattr(jq_w, "numpy")
        and jqd_w is not None
        and hasattr(jqd_w, "numpy")
    ):
        jqn = np.asarray(jq_w.numpy(), dtype=np.float64)
        jqdn = np.asarray(jqd_w.numpy(), dtype=np.float64)
        root_quat_w = torch.tensor(
            jqn[3:7], device=device, dtype=torch.float32
        ).unsqueeze(0)
        root_lin_vel_w = torch.tensor(
            jqdn[:3], device=device, dtype=torch.float32
        ).unsqueeze(0)
        root_ang_vel_w = torch.tensor(
            jqdn[3:6], device=device, dtype=torch.float32
        ).unsqueeze(0)
        joint_pos_current = torch.tensor(
            jqn[7:], device=device, dtype=torch.float32
        ).unsqueeze(0)
        joint_vel_current = torch.tensor(
            jqdn[6:], device=device, dtype=torch.float32
        ).unsqueeze(0)
    else:
        joint_q = _joint_coord_list(jq_w)
        joint_qd = _joint_coord_list(jqd_w)

        root_quat_w = torch.tensor(
            joint_q[3:7], device=device, dtype=torch.float32
        ).unsqueeze(0)
        root_lin_vel_w = torch.tensor(
            joint_qd[:3], device=device, dtype=torch.float32
        ).unsqueeze(0)
        root_ang_vel_w = torch.tensor(
            joint_qd[3:6], device=device, dtype=torch.float32
        ).unsqueeze(0)
        joint_pos_current = torch.tensor(
            joint_q[7:], device=device, dtype=torch.float32
        ).unsqueeze(0)
        joint_vel_current = torch.tensor(
            joint_qd[6:], device=device, dtype=torch.float32
        ).unsqueeze(0)

    vel_b = quat_rotate_inverse(root_quat_w, root_lin_vel_w)
    a_vel_b = quat_rotate_inverse(root_quat_w, root_ang_vel_w)
    grav = quat_rotate_inverse(root_quat_w, gravity_vec)
    joint_pos_rel = joint_pos_current - joint_pos_initial
    joint_vel_rel = joint_vel_current
    rearranged_joint_pos_rel = torch.index_select(joint_pos_rel, 1, indices)
    rearranged_joint_vel_rel = torch.index_select(joint_vel_rel, 1, indices)
    obs = torch.cat(
        [
            vel_b,
            a_vel_b,
            grav,
            command,
            rearranged_joint_pos_rel,
            rearranged_joint_vel_rel,
            actions,
        ],
        dim=1,
    )
    return obs


def _normalize_name(n: str) -> str:
    return (n or "").replace("_joint", "").replace("-", "_").strip().lower()


class G1IsaacPolicyRunner:
    """Loads ``yaml_path`` + ``policy_path`` (e.g. g1_23dof bundle); one RL step per call."""

    def __init__(
        self,
        asset_dir: str,
        policy_path: str,
        yaml_path: str,
        device: Optional[str] = None,
    ):
        self.asset_dir = os.path.abspath(asset_dir)
        self.policy_path = policy_path
        with open(yaml_path, encoding="utf-8") as f:
            self.config: dict = yaml.safe_load(f)
        self.num_dofs = int(self.config["num_dofs"])
        self.torch_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[G1 Isaac policy] Loading {policy_path} on {self.torch_device}")
        self.policy = torch.jit.load(policy_path, map_location=self.torch_device)
        self.physx_to_mjc_indices = torch.arange(
            self.num_dofs, device=self.torch_device, dtype=torch.long
        )
        self.mjc_to_physx_indices = torch.arange(
            self.num_dofs, device=self.torch_device, dtype=torch.long
        )
        # Match example_robot_policy.Example: unsqueeze(0) on 1d gravity vector.
        self.gravity_vec = torch.tensor(
            [0.0, 0.0, -1.0], device=self.torch_device, dtype=torch.float32
        ).unsqueeze(0)
        self.command = torch.zeros(
            (1, 3), device=self.torch_device, dtype=torch.float32
        )
        self.act: Optional[torch.Tensor] = None
        self.joint_pos_initial: Optional[torch.Tensor] = None
        self._genesis_joint_indices: Optional[List[int]] = None
        self._genesis_name_map: Optional[List[str]] = None
        self._last_obs: Optional[torch.Tensor] = None
        self._last_act: Optional[torch.Tensor] = None

    def reset_action_state(self) -> None:
        self.act = torch.zeros(
            1, self.num_dofs, device=self.torch_device, dtype=torch.float32
        )

    def set_command(self, fwd: float, lat: float, yaw: float) -> None:
        self.command[0, 0] = float(fwd)
        self.command[0, 1] = float(lat)
        self.command[0, 2] = float(yaw)

    def setup_newton_initial(self, scene: Any) -> None:
        """Apply yaml pose/gains to Newton model (after scene.build)."""
        if newton is None or JointTargetMode is None:
            raise RuntimeError("newton package required for Newton backend")
        m = scene.model
        jq = np.array(m.joint_q.numpy(), copy=True)
        n = self.num_dofs
        jq[:3] = [0.0, 0.0, G1_29DOF_ROOT_Z]
        jq[3:7] = [0.0, 0.0, 0.7071, 0.7071]
        jq[7 : 7 + n] = np.asarray(self.config["mjw_joint_pos"], dtype=np.float64)[:n]
        m.joint_q.assign(jq)
        jqd = np.array(m.joint_qd.numpy(), copy=True)
        jqd[:] = 0.0
        m.joint_qd.assign(jqd)

        ke = m.joint_target_ke.numpy()
        kd = m.joint_target_kd.numpy()
        arm = m.joint_armature.numpy()
        mode = m.joint_target_mode.numpy()
        for i in range(len(self.config["mjw_joint_stiffness"])):
            ke[i + 6] = float(self.config["mjw_joint_stiffness"][i])
            kd[i + 6] = float(self.config["mjw_joint_damping"][i])
            arm[i + 6] = float(self.config["mjw_joint_armature"][i])
            mode[i + 6] = int(JointTargetMode.POSITION)
        m.joint_target_ke.assign(ke)
        m.joint_target_kd.assign(kd)
        m.joint_armature.assign(arm)
        m.joint_target_mode.assign(mode)

        # Synchronize MuJoCo integration buffers after changing model.joint_q.
        scene.sync_state_from_model()
        # Rebuild MuJoCo solver after final joint_q (USD defaults at finalize vs yaml training pose).
        scene.notify_model_joints_finalized()
        # Match example_robot_policy.Example: FK from state buffers (state_0 only in __init__).
        st0 = scene.state_0
        newton.eval_fk(m, st0.joint_q, st0.joint_qd, st0)

        # Match native ``load_policy_and_setup_tensors(..., slice(7, None))``: full articulated tail.
        jq_live = _joint_coord_list(scene.state_0.joint_q)
        if len(jq_live) < 7 + n:
            raise RuntimeError(
                f"state_0.joint_q length {len(jq_live)} < 7+num_dofs ({7 + n}); yaml/model mismatch?"
            )
        tail = jq_live[7:]
        if len(tail) != n:
            raise RuntimeError(
                f"joint_q tail len {len(tail)} != yaml num_dofs {n}; policy/obs layout would diverge from native."
            )
        self.joint_pos_initial = (
            torch.tensor(tail, device=self.torch_device, dtype=torch.float32)
            .unsqueeze(0)
            .clone()
        )
        self.reset_action_state()
        # Native load_policy_and_setup_tensors does not copy joint_target_q; first Example.step() does.

    def log_newton_debug_line(self, scene: Any, policy_step_index: int) -> None:
        """One-line metrics after policy + physics (for side-by-side compare with official example)."""
        st = scene.state_0
        jq = np.asarray(st.joint_q.numpy(), dtype=np.float64)
        jqd = np.asarray(st.joint_qd.numpy(), dtype=np.float64)
        n = self.num_dofs
        tail = jq[7 : 7 + n]
        obs = self._last_obs
        act = self._last_act
        obs_n = float(torch.norm(obs).item()) if obs is not None else float("nan")
        act_m = (
            float(torch.max(torch.abs(act)).item()) if act is not None else float("nan")
        )
        print(
            f"[g1 Newton dbg] step={policy_step_index} root_z={jq[2]:.5f} "
            f"max|q_dof|={np.max(np.abs(tail)):.5f} max|qd|={np.max(np.abs(jqd)):.5f} "
            f"obs_L2={obs_n:.5f} max|act|={act_m:.5f} sim_t={getattr(scene, 'sim_time', 0.0):.5f}"
        )

    def apply_genesis_actuator_gains(self, entity: Any) -> None:
        """Set per-DOF kp/kd from yaml (same numbers as Newton joint_target_ke / joint_target_kd)."""
        idxs = self._genesis_joint_indices
        if not idxs:
            raise RuntimeError("build_genesis_dof_indices first")
        n = self.num_dofs
        kp = [float(x) for x in self.config["mjw_joint_stiffness"]][:n]
        kd = [float(x) for x in self.config["mjw_joint_damping"]][:n]
        if len(kp) != n or len(kd) != n or len(idxs) != n:
            raise RuntimeError(
                f"Genesis PD: yaml stiffness/damping or index count != num_dofs ({n})"
            )
        entity.set_joint_gains(kp, kd, idxs)

    def build_genesis_dof_indices(self, entity: Any) -> None:
        """Map yaml mjw_joint_names to entity motor DOF indices (same order as policy)."""
        yaml_names = list(self.config["mjw_joint_names"])
        be = getattr(entity, "_backend_entity", None)
        indices: List[int] = []
        if be is not None and hasattr(be, "joints"):
            for yn in yaml_names:
                y = _normalize_name(yn)
                found: Optional[int] = None
                for joint in be.joints:
                    if not hasattr(joint, "name"):
                        continue
                    jn = _normalize_name(joint.name)
                    if y == jn or (y in jn) or (jn in y):
                        if hasattr(joint, "dofs_idx_local") and joint.dofs_idx_local:
                            found = int(joint.dofs_idx_local[0])
                            break
                if found is None:
                    raise RuntimeError(
                        f"Genesis entity: no joint matching yaml name {yn!r}"
                    )
                indices.append(found)
        else:
            ent_names = list(entity.get_joint_names())
            for yn in yaml_names:
                y = _normalize_name(yn)
                y_alt = "waist_yaw" if y == "torso" else y
                found_idx: Optional[int] = None
                for jname in ent_names:
                    jn = _normalize_name(jname)
                    if (
                        y == jn
                        or y_alt == jn
                        or (y in jn)
                        or (jn in y)
                        or (y_alt in jn)
                    ):
                        resolved = entity.get_joint_indices([jname])
                        if resolved:
                            found_idx = int(resolved[0])
                            break
                if found_idx is None:
                    raise RuntimeError(
                        f"Entity: no joint matching yaml name {yn!r} (available: {ent_names[:10]})"
                    )
                indices.append(found_idx)
        self._genesis_joint_indices = indices
        self._genesis_name_map = yaml_names

    def apply_genesis_initial_pose(self, entity: Any) -> None:
        """Set root pose and joint angles from yaml (matches Newton Isaac init)."""
        idxs = self._genesis_joint_indices
        if not idxs:
            raise RuntimeError("build_genesis_dof_indices first")
        n = self.num_dofs
        q0 = np.asarray(self.config["mjw_joint_pos"], dtype=np.float64).flatten()[:n]
        # Root pose before joint targets: avoids inconsistent articulated state after build.
        entity.set_position([0.0, 0.0, G1_29DOF_ROOT_Z])
        # Newton joint_q[3:7] is xyzw; Unisis/Gensis use w,x,y,z
        entity.set_rotation([0.7071, 0.0, 0.0, 0.7071])
        entity.set_dofs_position(q0.tolist(), idxs)
        be = getattr(entity, "_backend_entity", None)
        if (
            be is not None
            and hasattr(be, "set_dofs_velocity")
            and hasattr(be, "n_dofs")
        ):
            nd = int(be.n_dofs)
            try:
                if nd >= 6:
                    be.set_dofs_velocity([0.0] * 6, dofs_idx_local=[0, 1, 2, 3, 4, 5])
                elif nd >= 3:
                    be.set_dofs_velocity([0.0] * 3, dofs_idx_local=[0, 1, 2])
            except Exception:
                pass
        entity.set_velocity([0.0, 0.0, 0.0])

    def capture_genesis_joint_pos_initial(self, entity: Any) -> None:
        idxs = self._genesis_joint_indices or []
        pos = np.asarray(entity.get_dof_positions(idxs), dtype=np.float64).flatten()
        self.joint_pos_initial = (
            torch.tensor(pos, device=self.torch_device, dtype=torch.float32)
            .unsqueeze(0)
            .clone()
        )
        self.reset_action_state()

    def _genesis_state_like_newton(self, entity: Any) -> Any:
        """Minimal object with joint_q / joint_qd arrays for compute_obs."""
        n = self.num_dofs
        be = entity._backend_entity
        # GenesisEntity exposes pose via .position / .rotation (w,x,y,z), not get_pos().
        if hasattr(entity, "update_from_backend"):
            entity.update_from_backend()
        jq = np.zeros(7 + n, dtype=np.float64)
        jqd = np.zeros(6 + n, dtype=np.float64)
        pos = np.asarray(entity.position, dtype=np.float64).flatten()[:3]
        quat_wxyz = np.asarray(entity.rotation, dtype=np.float64).flatten()[:4]
        jq[:3] = pos
        jq[3] = float(quat_wxyz[1])
        jq[4] = float(quat_wxyz[2])
        jq[5] = float(quat_wxyz[3])
        jq[6] = float(quat_wxyz[0])

        idxs = self._genesis_joint_indices or []
        if len(idxs) != n:
            raise RuntimeError("Genesis joint index map not initialized")
        qdof = np.asarray(entity.get_dof_positions(idxs), dtype=np.float64).flatten()
        for i in range(n):
            jq[7 + i] = qdof[i]

        if hasattr(be, "get_vel"):
            vel = be.get_vel()
            if hasattr(vel, "cpu"):
                vel = vel.cpu().numpy()
            vel = np.asarray(vel, dtype=np.float64).flatten()
            if len(vel) >= 6:
                jqd[:3] = vel[:3]
                jqd[3:6] = vel[3:6]
            elif len(vel) >= 3:
                jqd[:3] = vel[:3]
                if hasattr(be, "get_ang"):
                    ang = be.get_ang()
                    if hasattr(ang, "cpu"):
                        ang = ang.cpu().numpy()
                    ang = np.asarray(ang, dtype=np.float64).flatten()
                    if len(ang) >= 3:
                        jqd[3:6] = ang[:3]
        qd_dof = np.asarray(entity.get_dof_velocities(idxs), dtype=np.float64).flatten()
        for i in range(n):
            jqd[6 + i] = qd_dof[i]

        class _S:
            pass

        s = _S()
        s.joint_q = jq.tolist()
        s.joint_qd = jqd.tolist()
        return s

    def step_newton(self, scene: Any) -> None:
        if wp is None:
            raise RuntimeError("warp required for Newton policy step")
        st = scene.state_0
        obs = compute_obs(
            self.act,
            st,
            self.joint_pos_initial,
            self.torch_device,
            self.physx_to_mjc_indices,
            self.gravity_vec,
            self.command,
        )
        with torch.no_grad():
            self.act = self.policy(obs)
            self._last_obs = obs.detach()
            self._last_act = self.act.detach()
            rearranged = torch.index_select(self.act, 1, self.mjc_to_physx_indices)
            scale = float(self.config["action_scale"])
            a = self.joint_pos_initial + scale * rearranged
            z6 = torch.zeros(6, device=self.torch_device, dtype=torch.float32)
            a_full = torch.cat([z6, a.squeeze(0)], dim=0)
            a_wp = wp.from_torch(a_full, dtype=wp.float32, requires_grad=False)
            wp.copy(scene.control.joint_target_q, a_wp)

    def step_genesis(self, entity: Any) -> None:
        st = self._genesis_state_like_newton(entity)
        obs = compute_obs(
            self.act,
            st,
            self.joint_pos_initial,
            self.torch_device,
            self.physx_to_mjc_indices,
            self.gravity_vec,
            self.command,
        )
        with torch.no_grad():
            self.act = self.policy(obs)
            rearranged = torch.index_select(self.act, 1, self.mjc_to_physx_indices)
            scale = float(self.config["action_scale"])
            a = self.joint_pos_initial + scale * rearranged
            q = a.squeeze(0).cpu().numpy().astype(np.float64)
            idxs = self._genesis_joint_indices
            if not idxs or len(idxs) != len(q):
                raise RuntimeError("Invalid Genesis joint mapping")
            entity.control_joint_positions(q, idxs)
