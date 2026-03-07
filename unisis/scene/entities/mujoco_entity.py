"""
MuJoCo entity: bound to MjModel/MjData after scene build.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from unisis.scene.entities.base_entity import BaseEntity


class MuJoCoEntity(BaseEntity):
    """MuJoCo backend entity; bound to model/data after build."""

    def __init__(
        self,
        entity_id: str,
        entity_type: str,
        position: Optional[List[float]] = None,
        rotation: Optional[List[float]] = None,
        velocity: Optional[List[float]] = None,
        config: Optional[Dict[str, Any]] = None,
        backend_entity: Optional[Any] = None,
    ):
        super().__init__(
            entity_id=entity_id,
            entity_type=entity_type,
            position=position or [0, 0, 0],
            rotation=rotation or [1, 0, 0, 0],
            velocity=velocity or [0, 0, 0],
            config=config or {},
            backend_entity=backend_entity,
        )
        self._idx: Optional[int] = None
        self._model = None
        self._data = None
        self._actuator_indices: Optional[List[int]] = None
        self._qpos_slice: Optional[tuple] = None
        self._body_id: int = -1
        self._joint_kp: Optional[np.ndarray] = None
        self._joint_kv: Optional[np.ndarray] = None

    def _bind_mujoco(
        self,
        model: Any,
        data: Any,
        actuator_indices: Optional[List[int]] = None,
        qpos_slice: Optional[tuple] = None,
        body_id: int = -1,
    ) -> None:
        self._model = model
        self._data = data
        self._actuator_indices = actuator_indices or []
        self._qpos_slice = qpos_slice
        self._body_id = body_id

    def _set_idx(self, idx: int) -> None:
        self._idx = idx

    def get_backend_index(self) -> Optional[int]:
        return self._idx

    @property
    def idx(self) -> int:
        """Backend index for sync (entity_refs order)."""
        return self._idx if self._idx is not None else -1

    def _sync_position_to_backend(self, position: List[float]) -> None:
        if self._data is None or self._model is None:
            return
        if self._body_id >= 0:
            try:
                import mujoco

                body_id = self._body_id
                qpos_addr = self._model.body_jntadr[body_id]
                if qpos_addr >= 0:
                    nq = (
                        self._model.jnt_dofadr[qpos_addr + 1]
                        - self._model.jnt_dofadr[qpos_addr]
                        if qpos_addr + 1 < self._model.njnt
                        else self._model.nq - self._model.jnt_dofadr[qpos_addr]
                    )
                    dof = self._model.jnt_dofadr[qpos_addr]
                    self._data.qpos[dof : dof + 3] = position[:3]
            except Exception:
                pass
        elif self._qpos_slice is not None:
            s, e = self._qpos_slice
            if e > s and s + 3 <= self._data.qpos.size:
                self._data.qpos[s : s + 3] = position[:3]

    def _sync_rotation_to_backend(self, rotation: List[float]) -> None:
        if self._data is None or self._model is None:
            return
        if self._body_id >= 0:
            try:
                import mujoco

                body_id = self._body_id
                qpos_addr = self._model.body_jntadr[body_id]
                if qpos_addr >= 0:
                    dof = self._model.jnt_dofadr[qpos_addr]
                    nq = self._model.nq
                    if dof + 4 <= nq:
                        self._data.qpos[dof + 3 : dof + 7] = rotation[:4]
            except Exception:
                pass
        elif self._qpos_slice is not None:
            s, e = self._qpos_slice
            if e > s + 4 and s + 7 <= self._data.qpos.size:
                self._data.qpos[s + 3 : s + 7] = rotation[:4]

    def _sync_velocity_to_backend(self, velocity: List[float]) -> None:
        if self._data is None or self._model is None:
            return
        if self._body_id >= 0:
            try:
                body_id = self._body_id
                dof_addr = self._model.body_dofadr[body_id]
                ndof = self._model.body_dofnum[body_id]
                if ndof >= 3:
                    self._data.qvel[dof_addr : dof_addr + 3] = velocity[:3]
            except Exception:
                pass

    def update_from_backend(self) -> None:
        if self._data is None or self._model is None:
            return
        try:
            if self._body_id >= 0:
                body_id = self._body_id
                dof_addr = self._model.body_dofadr[body_id]
                qpos_addr = self._model.body_jntadr[body_id]
                if qpos_addr >= 0:
                    dof = self._model.jnt_dofadr[qpos_addr]
                    nq = (
                        self._model.jnt_dofadr[qpos_addr + 1] - dof
                        if qpos_addr + 1 < self._model.njnt
                        else self._model.nq - dof
                    )
                    if nq >= 3:
                        self._position = self._data.qpos[dof : dof + 3].tolist()
                    if nq >= 7:
                        self._rotation = self._data.qpos[dof + 3 : dof + 7].tolist()
            elif self._qpos_slice is not None:
                s, e = self._qpos_slice
                if e > s and s + 3 <= self._data.qpos.size:
                    self._position = self._data.qpos[s : s + 3].tolist()
                if e > s + 4 and s + 7 <= self._data.qpos.size:
                    self._rotation = self._data.qpos[s + 3 : s + 7].tolist()
        except Exception:
            pass

    def _get_links_impl(self) -> List[Dict[str, Any]]:
        return []

    def _get_joints_impl(self) -> List[Dict[str, Any]]:
        if self._model is None or self._actuator_indices is None:
            return []
        out = []
        for i, act_id in enumerate(self._actuator_indices):
            try:
                name = self._model.actuator(act_id).name
            except Exception:
                name = f"act_{act_id}"
            ctrl = self._data.ctrl
            qpos_val = (
                float(ctrl[act_id]) if ctrl is not None and act_id < len(ctrl) else 0.0
            )
            out.append({"name": name, "dof_index": act_id, "position": qpos_val})
        return out

    def _sync_links_to_backend(self) -> None:
        pass

    def _sync_joints_to_backend(self) -> None:
        pass

    def get_joint_count(self) -> int:
        if self._backend_entity is not None and hasattr(
            self._backend_entity, "get_joint_count"
        ):
            return self._backend_entity.get_joint_count()
        if self._actuator_indices is None:
            return 0
        return len(self._actuator_indices)

    def get_joint_indices(self, joint_names: Optional[List[str]] = None) -> List[int]:
        if self._actuator_indices is None:
            return []
        if joint_names is None:
            return list(self._actuator_indices)
        if len(joint_names) == len(self._actuator_indices):
            return list(self._actuator_indices)
        out = []
        for name in joint_names:
            for i, act_id in enumerate(self._actuator_indices):
                try:
                    aname = self._model.actuator(act_id).name
                except Exception:
                    aname = f"act_{i}"
                if aname == name:
                    out.append(act_id)
                    break
        return out if out else list(self._actuator_indices)

    def set_joint_gains(
        self,
        kp: Any,
        kv: Any,
        joint_indices_or_names: Optional[Any] = None,
    ) -> None:
        """存 kp/kv，control_joint_positions 时用 PD 算 ctrl（MuJoCo 里很多 actuator 是 motor，ctrl=力不是目标位置）。"""
        self._joint_kp = np.asarray(kp).flatten()
        self._joint_kv = np.asarray(kv).flatten()

    def set_joint_force_range(
        self,
        lower: Any,
        upper: Any,
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        pass

    def set_joint_positions(
        self,
        q: Any,
        joint_indices: Optional[List[int]] = None,
        joint_names: Optional[List[str]] = None,
    ) -> None:
        """用 MuJoCo 官方 API：mj_name2id(mjOBJ_JOINT, name) + jnt_qposadr 写 qpos，再 mj_forward。"""
        if self._data is None or self._model is None:
            return
        import mujoco

        q = np.asarray(q).flatten()
        model = self._model
        data = self._data
        nq, nv, njnt = model.nq, model.nv, model.njnt
        written = 0
        if joint_names:
            # Official method: query qpos address by joint name (mj_name2id + jnt_qposadr)
            for i, jname in enumerate(joint_names):
                if i >= len(q):
                    break
                jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                if jnt_id < 0 and not (jname.startswith("panda_") or "panda_" in jname):
                    jnt_id = mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_JOINT, "panda_" + jname
                    )
                if jnt_id < 0:
                    continue
                qpos_adr = int(model.jnt_qposadr[jnt_id])
                dof_adr = int(model.jnt_dofadr[jnt_id])
                if qpos_adr < nq:
                    data.qpos[qpos_adr] = float(q[i])
                    written += 1
                if dof_adr < nv:
                    ndof = (
                        int(model.jnt_dofadr[jnt_id + 1] - model.jnt_dofadr[jnt_id])
                        if (jnt_id + 1) < njnt
                        else max(1, nv - dof_adr)
                    )
                    for k in range(min(ndof, nv - dof_adr)):
                        data.qvel[dof_adr + k] = 0.0
            if not getattr(self, "_set_joint_positions_logged", False):
                self._set_joint_positions_logged = True
                print(
                    f"[MuJoCo] set_joint_positions: 按关节名写入 {written} 个关节 (nq={nq} nv={nv})"
                )
                if written == 0 and joint_names:
                    print(
                        "[MuJoCo] 未匹配到任何关节名，请检查 XML 中 joint name 是否与 JOINTS_NAME 一致（或带 panda_ 前缀）"
                    )
        else:
            # Guess by layout when no joint_names
            n_j = min(len(q), 9)
            if nq <= 9 and nv <= 9:
                for i in range(min(n_j, nq)):
                    data.qpos[i] = float(q[i])
                    written += 1
                for i in range(min(n_j, nv)):
                    data.qvel[i] = 0.0
            elif nq >= 16 and nv >= 15:
                for i in range(min(n_j, 9)):
                    data.qpos[7 + i] = float(q[i])
                    written += 1
                for i in range(min(n_j, 9)):
                    data.qvel[6 + i] = 0.0
        mujoco.mj_forward(model, data)

    def control_joint_positions(
        self, q: Any, joint_indices: Optional[List[int]] = None
    ) -> None:
        if self._data is None or self._model is None:
            return
        q = np.asarray(q).flatten()
        acts = joint_indices if joint_indices is not None else self._actuator_indices
        if not acts:
            return
        model = self._model
        data = self._data
        nq, nv, nu = model.nq, model.nv, model.nu
        kp = (
            self._joint_kp
            if self._joint_kp is not None and len(self._joint_kp) > 0
            else None
        )
        kv = (
            self._joint_kv
            if self._joint_kv is not None and len(self._joint_kv) > 0
            else None
        )
        for i, act_id in enumerate(acts):
            if i >= len(q) or act_id < 0 or act_id >= nu:
                continue
            target = float(q[i])
            # Most Franka MJCF use position type actuator: ctrl = target position(rad), model does PD internally. Handle as position first.
            use_position_ctrl = True
            try:
                act = model.actuator(act_id)
                fl = getattr(act, "forcelimited", 0)
                fr = getattr(act, "forcerange", None)
                if (
                    fl
                    and fr is not None
                    and len(fr) >= 2
                    and (float(fr[1]) - float(fr[0])) > 1e-6
                ):
                    use_position_ctrl = (
                        False  # Clear force range, use motor with PD output
                    )
            except Exception:
                pass
            if use_position_ctrl:
                data.ctrl[act_id] = target
                continue
            if kp is not None and kv is not None:
                try:
                    trnid = model.actuator_trnid
                    if trnid.ndim == 2:
                        c0, c1 = int(trnid[act_id, 0]), int(trnid[act_id, 1])
                        jnt_id = c1 if c1 >= 0 else c0
                    else:
                        c0 = int(trnid[act_id * 2])
                        c1 = int(trnid[act_id * 2 + 1])
                        jnt_id = c1 if c1 >= 0 else c0
                    if jnt_id < 0:
                        raise ValueError("no joint id")
                    qpos_adr = int(model.jnt_qposadr[jnt_id])
                    dof_adr = int(model.jnt_dofadr[jnt_id])
                    current = float(data.qpos[qpos_adr])
                    vel = float(data.qvel[dof_adr]) if dof_adr < nv else 0.0
                except Exception:
                    qpos_offset = 7 if nq > 9 else 0
                    qvel_offset = 6 if nv > 9 else 0
                    qi = qpos_offset + i
                    vi = qvel_offset + i
                    current = float(data.qpos[qi]) if qi < nq else 0.0
                    vel = float(data.qvel[vi]) if vi < nv else 0.0
                kpi = kp[i] if i < len(kp) else kp[0]
                kvi = kv[i] if i < len(kv) else kv[0]
                ctrl = kpi * (target - current) - kvi * vel
                try:
                    act = model.actuator(act_id)
                    fr = getattr(act, "forcerange", None)
                    fl = getattr(act, "forcelimited", 0)
                    if fl and fr is not None and len(fr) >= 2:
                        lo, hi = float(fr[0]), float(fr[1])
                        if hi > lo:
                            ctrl = np.clip(ctrl, lo, hi)
                        else:
                            ctrl = np.clip(ctrl, -150.0, 150.0)
                    else:
                        ctrl = np.clip(ctrl, -150.0, 150.0)
                except Exception:
                    ctrl = np.clip(ctrl, -150.0, 150.0)
                data.ctrl[act_id] = ctrl
            else:
                data.ctrl[act_id] = target

    def inverse_kinematics(
        self,
        target_pos: List[float],
        ee_link_name: str,
        target_quat: Optional[List[float]] = None,
        **kwargs: Any,
    ) -> tuple:
        raise NotImplementedError("MuJoCo IK not implemented in this backend")

    def get_link(self, link_name: str) -> Optional[Any]:
        return None

    def zero_all_dofs_velocity(self, **kwargs: Any) -> None:
        if self._data is None or self._model is None:
            return
        if self._body_id >= 0:
            body_id = self._body_id
            dof_addr = self._model.body_dofadr[body_id]
            ndof = self._model.body_dofnum[body_id]
            self._data.qvel[dof_addr : dof_addr + ndof] = 0
        elif self._qpos_slice is not None:
            s, e = self._qpos_slice
            nv = self._model.nv
            # qpos and qvel are different; we zero qvel for free joint
            if self._model.nq >= 7 and nv >= 6:
                self._data.qvel[:6] = 0
