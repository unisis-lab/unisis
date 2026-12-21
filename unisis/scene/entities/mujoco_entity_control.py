"""Control, gain/limit configuration, scoped link lookup, and Mink IK mixin for MuJoCoEntity."""

from typing import Any, List, Optional

import numpy as np


class _MuJoCoEntityControlMixin:
    """Joint/DOF actuation, passive/gain control, body pose queries, and IK."""

    def set_joint_gains(
        self,
        kp: Any,
        kv: Any,
        joint_indices_or_names: Optional[Any] = None,
    ) -> None:
        """Store kp/kv; used when actuators are force-driven motors or floating-base PD."""
        ent = self._mj()
        if ent is not self:
            return ent.set_joint_gains(kp, kv, joint_indices_or_names)
        kp_arr, ids = self._validate_joint_values(
            kp, joint_indices_or_names, broadcast=True
        )
        kv_arr, _ = self._validate_joint_values(kv, ids, broadcast=True)
        if np.any(kp_arr < 0) or np.any(kv_arr < 0):
            raise ValueError("gains must be nonnegative")
        acts = [self._actuator_for_joint(j) for j in ids]
        if any(a < 0 for a in acts):
            raise NotImplementedError("joint gains require direct joint actuators")
        for j, a, kp_i, kv_i in zip(ids, acts, kp_arr, kv_arr):
            self._joint_kp_map[j], self._joint_kv_map[j] = kp_i, kv_i
            if a in self._servo_parameters:
                gain, bias, limited = self._servo_parameters[a]
                gear2 = float(self._model.actuator_gear[a, 0]) ** 2
                gain[0], bias[1], bias[2] = kp_i / gear2, -kp_i / gear2, -kv_i / gear2
                if j not in self._force_targets:
                    self._model.actuator_gainprm[a] = gain
                    self._model.actuator_biasprm[a] = bias

    def _write_motor_force(self, j, tau):
        model, data = self._model, self._data
        a = self._actuator_for_joint(j)
        gain = float(model.actuator_gainprm[a, 0])
        gear = float(model.actuator_gear[a, 0])
        ctrl = tau / (gain * gear)
        if model.actuator_ctrllimited[a]:
            ctrl = np.clip(ctrl, *model.actuator_ctrlrange[a])
        data.ctrl[a] = ctrl

    def _apply_pd_torques(self) -> None:
        if self._model is None or self._data is None:
            return
        model, data = self._model, self._data
        for j, target in self._target_qpos.items():
            a = self._actuator_for_joint(j)
            if a in self._servo_parameters:
                gain, bias, _ = self._servo_parameters[a]
                data.ctrl[a] = (
                    target * model.actuator_gear[a, 0] * -bias[1] / gain[0]
                    if gain[0]
                    else 0.0
                )
            elif a < 0:
                if not self._control_joint_tendon(j):
                    raise NotImplementedError(
                        "position control requires a joint or fixed-tendon actuator"
                    )
            else:
                q, d = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
                tau = (
                    self._joint_kp_map[j] * (target - data.qpos[q])
                    - self._joint_kv_map[j] * data.qvel[d]
                )
                self._write_motor_force(j, tau)
        for j, tau in self._force_targets.items():
            self._write_motor_force(j, tau)

    def set_joint_force_range(self, lower, upper, joint_indices=None) -> None:
        ent = self._mj()
        if ent is not self:
            return ent.set_joint_force_range(lower, upper, joint_indices)
        lo, ids = self._validate_joint_values(lower, joint_indices, broadcast=True)
        hi, _ = self._validate_joint_values(upper, ids, broadcast=True)
        if np.any(lo > hi):
            raise ValueError("lower force limit exceeds upper limit")
        acts = [self._actuator_for_joint(j) for j in ids]
        if any(a < 0 for a in acts):
            raise NotImplementedError(
                "independent joint limits require direct joint actuators"
            )
        for a, low, high in zip(acts, lo, hi):
            gear = float(self._model.actuator_gear[a, 0])
            bounds = sorted([low / gear, high / gear])
            self._model.actuator_forcerange[a] = bounds
            self._model.actuator_forcelimited[a] = True

    def set_joint_positions(
        self,
        q: Any,
        joint_indices: Optional[List[int]] = None,
        joint_names: Optional[List[str]] = None,
    ) -> None:
        """Write qpos by joint name or joint id, then mj_forward."""
        ent = self._mj()
        if ent is not self:
            return ent.set_joint_positions(q, joint_indices, joint_names)
        if self._data is None or self._model is None:
            return

        indices = (
            self.get_joint_indices(joint_names)
            if joint_names is not None
            else joint_indices
        )
        self.set_dofs_position(q, indices)

    def _actuator_for_joint(self, jnt_id: int) -> int:
        """Return actuator id that transmits to ``jnt_id``, or -1."""
        model = self._model
        if model is None:
            return -1
        import mujoco

        matches = [
            a
            for a in range(model.nu)
            if int(model.actuator_trntype[a])
            in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT))
            and int(model.actuator_trnid[a, 0]) == jnt_id
        ]
        if len(matches) > 1:
            raise NotImplementedError(
                "multiple actuators on one joint require an explicit allocation policy"
            )
        return matches[0] if matches else -1

    def _control_joint_tendon(self, jnt_id: int) -> bool:
        """Map a fixed joint tendon's target length through its native servo gain."""
        import mujoco

        model = self._model
        for act_id in range(model.nu):
            if int(model.actuator_trntype[act_id]) != int(mujoco.mjtTrn.mjTRN_TENDON):
                continue
            tendon = int(model.actuator_trnid[act_id, 0])
            start = int(model.tendon_adr[tendon])
            wraps = range(start, start + int(model.tendon_num[tendon]))
            if not all(
                int(model.wrap_type[w]) == int(mujoco.mjtWrap.mjWRAP_JOINT)
                for w in wraps
            ):
                continue
            if jnt_id not in [int(model.wrap_objid[w]) for w in wraps]:
                continue
            gain = float(model.actuator_gainprm[act_id, 0])
            stiffness = -float(model.actuator_biasprm[act_id, 1])
            if gain == 0 or stiffness <= 0:
                continue
            length = sum(
                float(model.wrap_prm[w])
                * self._target_qpos.get(
                    int(model.wrap_objid[w]),
                    float(self._data.qpos[model.jnt_qposadr[model.wrap_objid[w]]]),
                )
                for w in wraps
            )
            ctrl = length * float(model.actuator_gear[act_id, 0]) * stiffness / gain
            if model.actuator_ctrllimited[act_id]:
                ctrl = np.clip(ctrl, *model.actuator_ctrlrange[act_id])
            self._data.ctrl[act_id] = ctrl
            return True
        return False

    def control_joint_positions(
        self, q: Any, joint_indices: Optional[List[int]] = None
    ) -> None:
        ent = self._mj()
        if ent is not self:
            return ent.control_joint_positions(q, joint_indices)
        if self._data is None or self._model is None:
            return
        q, ids = self._validate_joint_values(q, joint_indices)
        for j in ids:
            a = self._actuator_for_joint(j)
            if (
                a >= 0
                and a not in self._servo_parameters
                and j not in self._joint_kp_map
            ):
                raise ValueError("motor position control requires explicit joint gains")
            if a < 0 and not self._has_fixed_tendon(j):
                raise NotImplementedError("position control requires an actuator")
        for j in ids:
            a = self._actuator_for_joint(j)
            self._force_targets.pop(j, None)
            if a in self._servo_parameters:
                gain, bias, limited = self._servo_parameters[a]
                self._model.actuator_gainprm[a] = gain
                self._model.actuator_biasprm[a] = bias
                self._model.actuator_ctrllimited[a] = limited
        self._target_qpos.update(dict(zip(ids, q)))
        self._apply_pd_torques()

    def _has_fixed_tendon(self, joint):
        import mujoco

        model = self._model
        for a in range(model.nu):
            if (
                int(model.actuator_trntype[a]) != int(mujoco.mjtTrn.mjTRN_TENDON)
                or model.actuator_biasprm[a, 1] >= 0
            ):
                continue
            t = int(model.actuator_trnid[a, 0])
            wraps = range(
                int(model.tendon_adr[t]), int(model.tendon_adr[t] + model.tendon_num[t])
            )
            if all(
                int(model.wrap_type[w]) == int(mujoco.mjtWrap.mjWRAP_JOINT)
                for w in wraps
            ) and joint in [int(model.wrap_objid[w]) for w in wraps]:
                return True
        return False

    def control_joint_forces(self, f, joint_indices=None) -> None:
        ent = self._mj()
        if ent is not self:
            return ent.control_joint_forces(f, joint_indices)
        values, ids = self._validate_joint_values(f, joint_indices)
        acts = [self._actuator_for_joint(j) for j in ids]
        if any(a < 0 for a in acts):
            raise NotImplementedError(
                "independent joint force control requires direct joint actuators"
            )
        for _, a in zip(ids, acts):
            if (
                int(self._model.actuator_dyntype[a]) != 0
                or int(self._model.actuator_gaintype[a]) != 0
            ):
                raise NotImplementedError(
                    "force control requires a stateless linear actuator"
                )
            if a not in self._servo_parameters:
                if (
                    int(self._model.actuator_dyntype[a]) != 0
                    or np.any(self._model.actuator_biasprm[a] != 0)
                    or self._model.actuator_gainprm[a, 0] == 0
                ):
                    raise NotImplementedError(
                        "force control requires a stateless linear actuator"
                    )
            if self._model.actuator_gear[a, 0] == 0:
                raise ValueError("zero actuator gear")
        for j, a in zip(ids, acts):
            self._target_qpos.pop(j, None)
            if a in self._servo_parameters:
                self._model.actuator_gainprm[a] = 0
                self._model.actuator_gainprm[a, 0] = 1
                self._model.actuator_biasprm[a] = 0
                self._model.actuator_ctrllimited[a] = False
        self._force_targets.update(dict(zip(ids, values)))
        self._apply_pd_torques()

    def _resolve_scoped_body_id(self, link_id: Any) -> int:
        import mujoco

        if isinstance(link_id, int):
            return int(link_id)
        key = str(link_id)
        owned = list(self._body_ids or [])
        if not owned and self._body_id > 0:
            owned = [self._body_id]
        if owned:
            short = key.split("/")[-1]
            for bid in owned:
                bname = (
                    mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, bid)
                    or ""
                )
                if bname == key or bname.split("__")[-1] == key:
                    return int(bid)
            for bid in owned:
                bname = (
                    mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, bid)
                    or ""
                )
                if bname.split("/")[-1] == short or bname.split("__")[-1].split("/")[-1] == short:
                    return int(bid)
            return -1
        body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, key)
        if body_id >= 0:
            return int(body_id)
        short = key.split("/")[-1]
        for bid in range(int(self._model.nbody)):
            bname = (
                mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, bid)
                or ""
            )
            if bname == key or bname.split("/")[-1] == short:
                return int(bid)
        return -1

    def get_link_pose(self, link_id) -> tuple:
        ent = self._mj()
        if ent is not self:
            return ent.get_link_pose(link_id)
        if self._model is None or self._data is None:
            raise ValueError(f"Link {link_id!r} not found (unbound)")
        import mujoco

        body_id = self._resolve_scoped_body_id(link_id)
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
        """Solve Mink IK using scratch data without modifying simulation state."""
        ent = self._mj()
        if ent is not self:
            return ent.inverse_kinematics(
                target_pos, ee_link_name, target_quat, **kwargs
            )
        import mujoco

        solver = self._ensure_mink_ik(str(ee_link_name or "hand"))
        dofs_idx_local = kwargs.get("dofs_idx_local")
        qpos_before = np.asarray(self._data.qpos, dtype=float).copy()
        init_qpos = kwargs.get("init_qpos")
        if init_qpos is not None:
            init = np.asarray(init_qpos, dtype=float).reshape(-1)
            if init.size == self._model.nq:
                seed = init
            else:
                seed = qpos_before.copy()
                n = min(init.size, int(self._model.njnt))
                for i in range(n):
                    if self._model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
                        continue
                    qadr = int(self._model.jnt_qposadr[i])
                    seed[qadr] = float(init[i])
        else:
            seed = qpos_before.copy()
        qpos, err, _converged = solver.solve_pose_wxyz(
            np.asarray(target_pos, dtype=float),
            None if target_quat is None else np.asarray(target_quat, dtype=float),
            init_qpos=seed,
        )
        qpos = np.asarray(qpos, dtype=float).copy()
        if not np.isfinite(qpos).all():
            raise RuntimeError("MuJoCo IK returned non-finite positions")
        keep = (
            {int(x) for x in dofs_idx_local}
            if dofs_idx_local is not None
            else set(self._joint_ids)
        )
        for jnt_id in range(int(self._model.njnt)):
            if jnt_id in keep:
                continue
            qadr = int(self._model.jnt_qposadr[jnt_id])
            end = (
                int(self._model.jnt_qposadr[jnt_id + 1])
                if jnt_id + 1 < self._model.njnt
                else self._model.nq
            )
            qpos[qadr:end] = qpos_before[qadr:end]
        q_joints = np.array(
            [
                float(qpos[int(self._model.jnt_qposadr[j])])
                if self._model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
                else 0.0
                for j in range(int(self._model.njnt))
            ],
            dtype=float,
        )
        if kwargs.get("return_error"):
            return (q_joints, np.asarray([err], dtype=float))
        return (q_joints,)

    def get_link(self, link_name: str) -> Optional[Any]:
        ent = self._mj()
        if ent is not self:
            return ent.get_link(link_name)
        if self._model is None or self._data is None:
            return None
        body_id = self._resolve_scoped_body_id(link_name)
        if body_id < 0:
            return None
        return {
            "index_local": body_id,
            "name": link_name,
            "position": self._data.xpos[body_id].tolist(),
            "rotation": self._data.xquat[body_id].tolist(),
        }

    def get_link_names(self) -> List[str]:
        ent = self._mj()
        if ent is not self:
            return ent.get_link_names()
        return [str(L.get("name")) for L in self._get_links_impl() if L.get("name")]

    def get_joint_names(self) -> List[str]:
        ent = self._mj()
        if ent is not self:
            return ent.get_joint_names()
        if self._model is None:
            return []
        import mujoco

        out: List[str] = []
        for jnt_id in self.get_joint_indices():
            if self._model.jnt_type[jnt_id] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            name = (
                mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)
                or f"joint_{jnt_id}"
            )
            out.append(str(name))
        return out

    def get_pos(self) -> np.ndarray:
        ent = self._mj()
        if ent is not self:
            return ent.get_pos()
        if self._data is None or self._model is None:
            return np.asarray(self._position, dtype=np.float32)
        if self._body_id >= 0:
            return np.asarray(self._data.xpos[self._body_id], dtype=np.float32).copy()
        return np.asarray(self._position, dtype=np.float32)

    def get_quat(self) -> np.ndarray:
        ent = self._mj()
        if ent is not self:
            return ent.get_quat()
        if self._data is None or self._model is None:
            return np.asarray(self._rotation, dtype=np.float32)
        if self._body_id >= 0:
            return np.asarray(self._data.xquat[self._body_id], dtype=np.float32).copy()
        return np.asarray(self._rotation, dtype=np.float32)

    def _free_joint_dof_addr(self) -> int:
        if self._model is None:
            return -1
        import mujoco

        if self._body_id > 0:
            jnt = int(self._model.body_jntadr[self._body_id])
            if jnt >= 0 and int(self._model.jnt_type[jnt]) == int(
                mujoco.mjtJoint.mjJNT_FREE
            ):
                return int(self._model.jnt_dofadr[jnt])
        for jnt in self._joint_ids:
            if int(self._model.jnt_type[jnt]) == int(mujoco.mjtJoint.mjJNT_FREE):
                return int(self._model.jnt_dofadr[jnt])
        return -1

    def get_vel(self) -> np.ndarray:
        ent = self._mj()
        if ent is not self:
            return ent.get_vel()
        if self._data is not None and self._is_floating_base:
            d = ent._free_joint_dof_addr()
            if d >= 0 and d + 3 <= self._data.qvel.size:
                return np.asarray(self._data.qvel[d : d + 3], dtype=np.float32).copy()
        return np.zeros(3, dtype=np.float32)

    def get_ang(self) -> np.ndarray:
        ent = self._mj()
        if ent is not self:
            return ent.get_ang()
        if self._data is not None and self._is_floating_base:
            d = ent._free_joint_dof_addr()
            if d >= 0 and d + 6 <= self._data.qvel.size:
                return np.asarray(self._data.qvel[d + 3 : d + 6], dtype=np.float32).copy()
        return np.zeros(3, dtype=np.float32)

    def set_pos(self, pos: Any, **kwargs: Any) -> None:
        ent = self._mj()
        if ent is not self:
            return ent.set_pos(pos, **kwargs)
        p = np.asarray(pos, dtype=float).flatten()[:3]
        self._position = p.tolist()
        self._sync_position_to_backend(self._position)

    def set_quat(self, quat: Any, **kwargs: Any) -> None:
        ent = self._mj()
        if ent is not self:
            return ent.set_quat(quat, **kwargs)
        q = np.asarray(quat, dtype=float).flatten()[:4]
        self._rotation = q.tolist()
        self._sync_rotation_to_backend(self._rotation)

    def get_orientation_quat(self) -> Any:
        return self.get_quat()

    def get_angular_velocity_world(self) -> Any:
        return self.get_ang()

    def get_link_orientation_quat(self, link_name: str) -> Any:
        ent = self._mj()
        if ent is not self:
            return ent.get_link_orientation_quat(link_name)
        link = self.get_link(link_name)
        if link is None:
            return self.get_quat()
        return np.asarray(link["rotation"], dtype=np.float32)

    def get_link_angular_velocity(self, link_name: str) -> Any:
        ent = self._mj()
        if ent is not self:
            return ent.get_link_angular_velocity(link_name)
        if self._model is None or self._data is None:
            return np.zeros(3, dtype=np.float32)
        link = self.get_link(link_name)
        if link is None:
            return self.get_ang()
        bid = int(link.get("index_local", -1))
        if bid < 0 or bid >= self._model.nbody:
            return self.get_ang()
        return np.asarray(self._data.cvel[bid, :3], dtype=np.float32).copy()

    def get_dofs_position(self, dofs_idx_local: Optional[Any] = None) -> np.ndarray:
        return np.asarray(self.get_dof_positions(dofs_idx_local), dtype=np.float32)

    def get_dofs_velocity(self, dofs_idx_local: Optional[Any] = None) -> np.ndarray:
        return np.asarray(self.get_dof_velocities(dofs_idx_local), dtype=np.float32)

    def control_dofs_position(
        self, position: Any, dofs_idx_local: Optional[Any] = None
    ) -> None:
        if isinstance(dofs_idx_local, slice):
            idxs = self.get_joint_indices(None)[dofs_idx_local]
            self.control_joint_positions(position, idxs)
        else:
            self.control_joint_positions(position, dofs_idx_local)

    def control_dofs_force(
        self, force: Any, dofs_idx_local: Optional[Any] = None
    ) -> None:
        self.control_joint_forces(force, dofs_idx_local)

    def _configured_gains(self, indices, component):
        values = []
        mapping = self._joint_kp_map if component == 1 else self._joint_kv_map
        for j in indices:
            a = self._actuator_for_joint(j)
            default = (
                -self._servo_parameters[a][1][component]
                * self._model.actuator_gear[a, 0] ** 2
                if a in self._servo_parameters
                else 0.0
            )
            values.append(mapping.get(j, default))
        return values

    def set_dofs_kp(self, kp: Any, dofs_idx_local: Optional[Any] = None) -> None:
        ent = self._mj()
        ids = (
            ent.get_joint_indices() if dofs_idx_local is None else list(dofs_idx_local)
        )
        ent.set_joint_gains(kp, ent._configured_gains(ids, 2), ids)

    def set_dofs_kv(self, kv: Any, dofs_idx_local: Optional[Any] = None) -> None:
        ent = self._mj()
        ids = (
            ent.get_joint_indices() if dofs_idx_local is None else list(dofs_idx_local)
        )
        ent.set_joint_gains(ent._configured_gains(ids, 1), kv, ids)

    def zero_all_dofs_velocity(self, **kwargs: Any) -> None:
        ent = self._mj()
        if ent._model is None or ent._data is None:
            raise RuntimeError("entity is not bound")
        for j in ent.get_joint_indices():
            ent._data.qvel[ent._model.jnt_dofadr[j]] = 0.0
