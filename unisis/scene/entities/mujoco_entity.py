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
        self._mink_ik = None
        self._mink_configuration = None
        self._scene_ref = None  # optional scene wrapper for data adoption

    def _mj(self) -> "MuJoCoEntity":
        """Prefer the bound backend MuJoCoEntity when this instance is the Unisis wrapper."""
        if self._model is not None and self._data is not None:
            return self
        be = self._backend_entity
        if isinstance(be, MuJoCoEntity) and be._model is not None:
            return be
        return self

    def _bind_mujoco(
        self,
        model: Any,
        data: Any,
        actuator_indices: Optional[List[int]] = None,
        qpos_slice: Optional[tuple] = None,
        body_id: int = -1,
        mink_configuration: Any = None,
        scene_ref: Any = None,
    ) -> None:
        self._model = model
        self._data = data
        self._actuator_indices = actuator_indices or []
        self._qpos_slice = qpos_slice
        self._body_id = body_id
        self._mink_configuration = mink_configuration
        self._scene_ref = scene_ref
        if mink_configuration is not None and self._mink_ik is None:
            try:
                from unisis.engine.mujoco_ik import FrankaMinkIK

                self._mink_ik = FrankaMinkIK(
                    configuration=mink_configuration,
                    eef_frame="hand",
                )
            except Exception:
                self._mink_ik = None

    def _set_idx(self, idx: int) -> None:
        self._idx = idx

    def get_backend_index(self) -> Optional[int]:
        return self._idx

    @property
    def idx(self) -> int:
        """Backend index for sync (entity_refs order)."""
        return self._idx if self._idx is not None else -1

    def _ensure_mink_ik(self, ee_link_name: str = "hand") -> Any:
        if self._model is None or self._data is None:
            raise RuntimeError("MuJoCo entity is not bound to model/data")
        ee = str(ee_link_name or "hand")
        if self._mink_ik is not None:
            if getattr(self._mink_ik, "eef_frame", None) != ee:
                from unisis.engine.mujoco_ik import FrankaMinkIK

                self._mink_ik = FrankaMinkIK(
                    configuration=self._mink_ik.configuration,
                    eef_frame=ee,
                )
            return self._mink_ik
        from unisis.engine.mujoco_ik import FrankaMinkIK

        if self._mink_configuration is not None:
            self._mink_ik = FrankaMinkIK(
                configuration=self._mink_configuration,
                eef_frame=ee,
            )
        else:
            # Create Mink Configuration (owns new MjData) and adopt it as scene state.
            self._mink_ik = FrankaMinkIK(
                model=self._model,
                eef_frame=ee,
            )
            self._mink_ik.adopt_qpos(np.asarray(self._data.qpos, dtype=float).copy())
            self._data = self._mink_ik.data
            self._mink_configuration = self._mink_ik.configuration
            if self._scene_ref is not None:
                self._scene_ref.data = self._data
                self._scene_ref._mink_configuration = self._mink_configuration
        return self._mink_ik

    def _sync_position_to_backend(self, position: List[float]) -> None:
        if self._data is None or self._model is None:
            return
        if self._body_id >= 0:
            try:
                body_id = self._body_id
                qpos_addr = self._model.body_jntadr[body_id]
                if qpos_addr >= 0:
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
                else:
                    # Fixed body: use xpos / xquat.
                    self._position = self._data.xpos[body_id].tolist()
                    self._rotation = self._data.xquat[body_id].tolist()
            elif self._qpos_slice is not None:
                # Articulated robot root: prefer link0 / panda body pose if present.
                import mujoco

                for name in ("link0", "panda_link0", "base", "world"):
                    bid = mujoco.mj_name2id(
                        self._model, mujoco.mjtObj.mjOBJ_BODY, name
                    )
                    if bid >= 0:
                        self._position = self._data.xpos[bid].tolist()
                        self._rotation = self._data.xquat[bid].tolist()
                        break
        except Exception:
            pass

    def _get_links_impl(self) -> List[Dict[str, Any]]:
        ent = self._mj()
        if ent is not self:
            return ent._get_links_impl()
        if self._model is None or self._data is None:
            return []
        import mujoco

        out: List[Dict[str, Any]] = []
        for body_id in range(self._model.nbody):
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            if not name:
                continue
            out.append(
                {
                    "index_local": body_id,
                    "name": name,
                    "position": self._data.xpos[body_id].tolist(),
                    "rotation": self._data.xquat[body_id].tolist(),
                }
            )
        return out

    def _get_joints_impl(self) -> List[Dict[str, Any]]:
        if self._model is None or self._data is None:
            return []
        import mujoco

        out: List[Dict[str, Any]] = []
        for jnt_id in range(self._model.njnt):
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)
            if not name:
                name = f"joint_{jnt_id}"
            qadr = int(self._model.jnt_qposadr[jnt_id])
            out.append(
                {
                    "name": name,
                    "dof_index": jnt_id,
                    "position": float(self._data.qpos[qadr]),
                }
            )
        return out

    def _sync_links_to_backend(self) -> None:
        pass

    def _sync_joints_to_backend(self) -> None:
        pass

    def get_joint_count(self) -> int:
        if self._model is None:
            return 0
        return int(self._model.njnt)

    def _resolve_joint_id(self, name: str) -> int:
        ent = self._mj()
        if ent is not self:
            return ent._resolve_joint_id(name)
        import mujoco

        jnt_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jnt_id < 0 and not name.startswith("panda_"):
            jnt_id = mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_JOINT, "panda_" + name
            )
        return int(jnt_id)

    def get_joint_indices(self, joint_names: Optional[List[str]] = None) -> List[int]:
        """Return MuJoCo joint ids (not actuator ids) for named hinge/slide joints."""
        ent = self._mj()
        if ent is not self:
            return ent.get_joint_indices(joint_names)
        if self._model is None:
            return []
        if joint_names is None:
            return list(range(int(self._model.njnt)))
        out: List[int] = []
        for name in joint_names:
            jnt_id = self._resolve_joint_id(str(name))
            if jnt_id >= 0:
                out.append(jnt_id)
        return out

    def get_dof_positions(self, joint_indices: Optional[List[int]] = None) -> Any:
        ent = self._mj()
        if ent is not self:
            return ent.get_dof_positions(joint_indices)
        if self._data is None or self._model is None:
            return np.zeros(0, dtype=float)
        if joint_indices is None:
            return np.asarray(self._data.qpos, dtype=float).copy()
        vals = []
        for jnt_id in joint_indices:
            jnt_id = int(jnt_id)
            if jnt_id < 0 or jnt_id >= self._model.njnt:
                vals.append(0.0)
                continue
            qadr = int(self._model.jnt_qposadr[jnt_id])
            vals.append(float(self._data.qpos[qadr]))
        return np.asarray(vals, dtype=float)

    def get_dof_velocities(self, joint_indices: Optional[List[int]] = None) -> Any:
        ent = self._mj()
        if ent is not self:
            return ent.get_dof_velocities(joint_indices)
        if self._data is None or self._model is None:
            return np.zeros(0, dtype=float)
        if joint_indices is None:
            return np.asarray(self._data.qvel, dtype=float).copy()
        vals = []
        for jnt_id in joint_indices:
            jnt_id = int(jnt_id)
            if jnt_id < 0 or jnt_id >= self._model.njnt:
                vals.append(0.0)
                continue
            dadr = int(self._model.jnt_dofadr[jnt_id])
            vals.append(float(self._data.qvel[dadr]) if dadr < self._model.nv else 0.0)
        return np.asarray(vals, dtype=float)

    def set_dofs_position(
        self,
        position: Any,
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        ent = self._mj()
        if ent is not self:
            return ent.set_dofs_position(position, joint_indices)
        if self._data is None or self._model is None:
            return
        import mujoco

        q = np.asarray(position, dtype=float).reshape(-1)
        if joint_indices is None:
            n = min(len(q), int(self._model.nq))
            self._data.qpos[:n] = q[:n]
        else:
            for i, jnt_id in enumerate(joint_indices):
                if i >= len(q):
                    break
                jnt_id = int(jnt_id)
                if jnt_id < 0 or jnt_id >= self._model.njnt:
                    continue
                qadr = int(self._model.jnt_qposadr[jnt_id])
                self._data.qpos[qadr] = float(q[i])
                dadr = int(self._model.jnt_dofadr[jnt_id])
                if dadr < self._model.nv:
                    self._data.qvel[dadr] = 0.0
        mujoco.mj_forward(self._model, self._data)
        self._sync_actuators_from_qpos(joint_indices)

    def set_joint_gains(
        self,
        kp: Any,
        kv: Any,
        joint_indices_or_names: Optional[Any] = None,
    ) -> None:
        """Store kp/kv; used when actuators are force-driven motors."""
        ent = self._mj()
        if ent is not self:
            return ent.set_joint_gains(kp, kv, joint_indices_or_names)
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
        """Write qpos by joint name or joint id, then mj_forward."""
        if self._data is None or self._model is None:
            return
        import mujoco

        q = np.asarray(q).flatten()
        model = self._model
        data = self._data
        nq, nv, njnt = model.nq, model.nv, model.njnt
        written = 0
        if joint_names:
            for i, jname in enumerate(joint_names):
                if i >= len(q):
                    break
                jnt_id = self._resolve_joint_id(str(jname))
                if jnt_id < 0:
                    continue
                qpos_adr = int(model.jnt_qposadr[jnt_id])
                dof_adr = int(model.jnt_dofadr[jnt_id])
                if qpos_adr < nq:
                    data.qpos[qpos_adr] = float(q[i])
                    written += 1
                if dof_adr < nv:
                    data.qvel[dof_adr] = 0.0
            if not getattr(self, "_set_joint_positions_logged", False):
                self._set_joint_positions_logged = True
                print(
                    f"[MuJoCo] set_joint_positions: wrote {written} joints (nq={nq} nv={nv})"
                )
        elif joint_indices is not None:
            self.set_dofs_position(q, joint_indices)
            return
        else:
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

    def _actuator_for_joint(self, jnt_id: int) -> int:
        """Return actuator id that transmits to ``jnt_id``, or -1."""
        model = self._model
        if model is None:
            return -1
        for act_id in range(int(model.nu)):
            try:
                trnid = model.actuator_trnid
                if trnid.ndim == 2:
                    c0, c1 = int(trnid[act_id, 0]), int(trnid[act_id, 1])
                else:
                    c0 = int(trnid[act_id * 2])
                    c1 = int(trnid[act_id * 2 + 1])
                # joint transmission uses trntype; joint id is usually c0
                if c0 == jnt_id or c1 == jnt_id:
                    return act_id
            except Exception:
                continue
        return -1

    def _sync_actuators_from_qpos(
        self, joint_indices: Optional[List[int]] = None
    ) -> None:
        """Mirror joint targets into position actuators (and Panda gripper tendon)."""
        if self._data is None or self._model is None:
            return
        import mujoco

        model, data = self._model, self._data
        finger_vals: list[float] = []
        indices = (
            list(joint_indices)
            if joint_indices is not None
            else list(range(int(model.njnt)))
        )
        for jnt_id in indices:
            jnt_id = int(jnt_id)
            if jnt_id < 0 or jnt_id >= model.njnt:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id) or ""
            qadr = int(model.jnt_qposadr[jnt_id])
            target = float(data.qpos[qadr])
            if "finger" in name:
                finger_vals.append(target)
                continue
            act_id = self._actuator_for_joint(jnt_id)
            if act_id >= 0:
                data.ctrl[act_id] = target
        if finger_vals and model.nu >= 8:
            # Menagerie actuator8: ctrlrange 0..255 maps to open gripper.
            width = float(np.mean(finger_vals))
            data.ctrl[7] = float(np.clip(width / 0.04, 0.0, 1.0) * 255.0)

    def control_joint_positions(
        self, q: Any, joint_indices: Optional[List[int]] = None
    ) -> None:
        ent = self._mj()
        if ent is not self:
            return ent.control_joint_positions(q, joint_indices)
        if self._data is None or self._model is None:
            return
        q = np.asarray(q).flatten()
        # Prefer joint-id control (teleop / Franka). Fall back to actuator indices.
        if joint_indices is not None and len(joint_indices) > 0:
            max_idx = max(int(x) for x in joint_indices)
            if max_idx < int(self._model.njnt):
                import mujoco

                finger_targets: list[float] = []
                for i, jnt_id in enumerate(joint_indices):
                    if i >= len(q):
                        break
                    jnt_id = int(jnt_id)
                    if jnt_id < 0:
                        continue
                    name = (
                        mujoco.mj_id2name(
                            self._model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id
                        )
                        or ""
                    )
                    if "finger" in name:
                        finger_targets.append(float(q[i]))
                        continue
                    qadr = int(self._model.jnt_qposadr[jnt_id])
                    self._data.qpos[qadr] = float(q[i])
                    dadr = int(self._model.jnt_dofadr[jnt_id])
                    if dadr < self._model.nv:
                        self._data.qvel[dadr] = 0.0
                # Fingers: drive tendon actuator only (no qpos teleport → visible close).
                if finger_targets and self._model.nu >= 8:
                    width = float(np.mean(finger_targets))
                    self._data.ctrl[7] = float(np.clip(width / 0.04, 0.0, 1.0) * 255.0)
                elif not finger_targets:
                    self._sync_actuators_from_qpos(list(joint_indices))
                return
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
                    use_position_ctrl = False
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

    def control_joint_forces(
        self, f: Any, joint_indices: Optional[List[int]] = None
    ) -> None:
        """Best-effort force command; for Panda fingers, bias gripper actuator."""
        ent = self._mj()
        if ent is not self:
            return ent.control_joint_forces(f, joint_indices)
        if self._data is None or self._model is None:
            return
        forces = np.asarray(f, dtype=float).reshape(-1)
        if forces.size == 0:
            return
        # Closing force: drive tendon actuator toward closed (ctrl→0).
        if float(np.mean(forces)) < 0.0 and self._model.nu >= 8:
            self._data.ctrl[7] = 0.0

    def get_link_pose(self, link_id) -> tuple:
        ent = self._mj()
        if ent is not self:
            return ent.get_link_pose(link_id)
        if self._model is None or self._data is None:
            raise ValueError(f"Link {link_id!r} not found (unbound)")
        import mujoco

        if isinstance(link_id, int):
            body_id = int(link_id)
        else:
            body_id = mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_BODY, str(link_id)
            )
        if body_id < 0:
            raise ValueError(f"Link {link_id!r} not found")
        mujoco.mj_forward(self._model, self._data)
        return (
            np.asarray(self._data.xpos[body_id], dtype=float).copy(),
            np.asarray(self._data.xquat[body_id], dtype=float).copy(),
        )

    def inverse_kinematics(
        self,
        target_pos: List[float],
        ee_link_name: str,
        target_quat: Optional[List[float]] = None,
        **kwargs: Any,
    ) -> tuple:
        """Solve Mink IK for the bound MuJoCo model; writes into shared MjData."""
        ent = self._mj()
        if ent is not self:
            return ent.inverse_kinematics(target_pos, ee_link_name, target_quat, **kwargs)
        solver = self._ensure_mink_ik(str(ee_link_name or "hand"))
        init_qpos = kwargs.get("init_qpos")
        if init_qpos is not None:
            init = np.asarray(init_qpos, dtype=float).reshape(-1)
            if init.size == self._model.nq:
                seed = init
            else:
                seed = np.asarray(self._data.qpos, dtype=float).copy()
                # Seed named arm joints when a short motor vector is provided.
                n = min(init.size, 9, int(self._model.njnt))
                for i in range(n):
                    qadr = int(self._model.jnt_qposadr[i])
                    seed[qadr] = float(init[i])
        else:
            seed = np.asarray(self._data.qpos, dtype=float).copy()
        qpos, err, _converged = solver.solve_pose_wxyz(
            np.asarray(target_pos, dtype=float),
            None if target_quat is None else np.asarray(target_quat, dtype=float),
            init_qpos=seed,
        )
        # Keep entity/scene data identical to Mink configuration data.
        self._data = solver.data
        if self._scene_ref is not None:
            self._scene_ref.data = self._data
        # Sync position actuators so the next mj_step holds the IK solution.
        self._sync_actuators_from_qpos(list(range(min(9, int(self._model.njnt)))))
        q = np.asarray(qpos, dtype=float).copy()
        if kwargs.get("return_error"):
            return (q, np.asarray([err], dtype=float))
        return (q,)

    def get_link(self, link_name: str) -> Optional[Any]:
        ent = self._mj()
        if ent is not self:
            return ent.get_link(link_name)
        if self._model is None or self._data is None:
            return None
        import mujoco

        if isinstance(link_name, int):
            body_id = int(link_name)
        else:
            body_id = mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_BODY, str(link_name)
            )
        if body_id < 0:
            return None
        return {
            "index_local": body_id,
            "name": link_name,
            "position": self._data.xpos[body_id].tolist(),
            "rotation": self._data.xquat[body_id].tolist(),
        }

    def zero_all_dofs_velocity(self, **kwargs: Any) -> None:
        ent = self._mj()
        if ent is not self:
            return ent.zero_all_dofs_velocity(**kwargs)
        if self._data is None or self._model is None:
            return
        if self._body_id >= 0:
            body_id = self._body_id
            dof_addr = self._model.body_dofadr[body_id]
            ndof = self._model.body_dofnum[body_id]
            self._data.qvel[dof_addr : dof_addr + ndof] = 0
        elif self._qpos_slice is not None:
            # Zero articulated robot joint velocities; leave free-body DOFs alone.
            import mujoco

            for jnt_id in range(self._model.njnt):
                if self._model.jnt_type[jnt_id] == mujoco.mjtJoint.mjJNT_FREE:
                    continue
                dadr = int(self._model.jnt_dofadr[jnt_id])
                if self._model.jnt_type[jnt_id] == mujoco.mjtJoint.mjJNT_BALL:
                    self._data.qvel[dadr : dadr + 3] = 0.0
                else:
                    self._data.qvel[dadr] = 0.0
