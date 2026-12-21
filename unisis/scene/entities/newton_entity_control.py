"""DOF/joint control, Steel properties, and Newton IK mixin for NewtonEntity."""

from __future__ import annotations

import importlib
from typing import Any, List, Optional, Union

import numpy as np

try:
    import newton

    _NEWTON_JOINT_TARGET_POSITION = int(newton.JointTargetMode.POSITION)
    _NEWTON_JOINT_TARGET_FORCE = int(getattr(newton.JointTargetMode, "FORCE", 2))
except Exception:  # pragma: no cover
    newton = None  # type: ignore
    _NEWTON_JOINT_TARGET_POSITION = 1
    _NEWTON_JOINT_TARGET_FORCE = 2


def _newton_joint_label_matches(requested: str, model_label: str) -> bool:
    """
    Newton URDF import often prefixes labels (e.g. robot/joint1).
    Accept Unisis/URDF short names (joint1, panda_joint1) without changing call-site lists.
    """
    if not requested or not model_label:
        return False
    rq = str(requested)
    ml = str(model_label)
    if ml == rq:
        return True
    if ml.endswith("/" + rq):
        return True
    short = ml.split("/")[-1]
    if short == rq:
        return True
    if short.endswith("_" + rq):
        return True
    if rq.startswith("joint") and short.endswith("_" + rq):
        return True
    if rq.startswith("finger_joint") and short.endswith("_" + rq):
        return True
    return False


class _NewtonEntityControlMixin:
    """Joint/DOF state mutation, gains, force limits, passive properties, and Newton IK."""

    def set_dofs_position(
        self,
        position: Union[List[float], Any],
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        be = self._backend_entity
        if be is None or not self._backend_built() or not be._global_q_coord_indices:
            return

        pos, local = self._validate_motor_values(position, joint_indices)
        scene, model = be._scene, be._scene.model
        q = scene.state_0.joint_q.numpy().copy()
        qd = scene.state_0.joint_qd.numpy().copy()
        qi = [be._global_q_coord_indices[i] for i in local]
        di = [be._global_dof_indices[i] for i in local]
        q[qi], qd[di] = pos, 0.0
        # FK is a scratch query. Copy only descendants of the changed joints.
        starts = model.joint_q_start.numpy()
        parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
        affected = {
            int(children[j])
            for j in range(model.joint_count)
            if any(int(starts[j]) <= k < int(starts[j + 1]) for k in qi)
        }
        for _ in range(model.joint_count):
            grown = affected | {
                int(c) for p, c in zip(parents, children) if int(p) in affected
            }
            if grown == affected:
                break
            affected = grown
        self._write_state_subset(q, qd, qi, di, sorted(affected), write_pose=True)

    def _validate_motor_values(self, values, indices=None, *, broadcast=False):
        be = self._backend_entity
        ids = (
            list(range(len(be._global_dof_indices)))
            if indices is None
            else list(indices)
        )
        if ids and isinstance(ids[0], str):
            ids = self.get_joint_indices(ids)
        vals = np.asarray(values, dtype=float).reshape(-1)
        if broadcast and vals.size == 1:
            vals = np.repeat(vals, len(ids))
        if (
            len(vals) != len(ids)
            or not np.isfinite(vals).all()
            or len(set(ids)) != len(ids)
            or any(i < 0 or i >= len(be._global_dof_indices) for i in ids)
        ):
            raise ValueError(
                "finite joint values must match valid, unique entity DOF indices"
            )
        return vals, ids

    def _write_state_subset(self, q, qd, qi, di, bodies, *, write_pose):
        import newton
        import warp as wp

        scene = self._backend_entity._scene
        model = scene.model
        scratch = model.state()
        q_work = wp.array(q, dtype=wp.float32, device=model.device)
        qd_work = wp.array(qd, dtype=wp.float32, device=model.device)
        newton.eval_fk(model, q_work, qd_work, scratch)
        for owner in (model, scene.state_0, scene.state_1):
            if owner is None:
                continue
            for name, indices, value in (("joint_q", qi, q), ("joint_qd", di, qd)):
                arr = getattr(owner, name)
                old = arr.numpy()
                old[indices] = value[indices]
                arr.assign(old)
        for state in (scene.state_0, scene.state_1):
            if state is None:
                continue
            for name in ("body_q", "body_qd") if write_pose else ("body_qd",):
                arr = getattr(state, name)
                old = arr.numpy()
                old[bodies] = getattr(scratch, name).numpy()[bodies]
                arr.assign(old)
        scene.notify_state_changed()

    def set_joint_gains(
        self,
        kp: Union[float, List[float]],
        kv: Union[float, List[float]],
        joint_indices_or_names: Optional[Union[List[int], List[str]]] = None,
    ) -> None:
        be = self._backend_entity
        if be is None or not self._backend_built() or not be._global_dof_indices:
            return
        m = be._scene.model
        kp_arr, idxs = self._validate_motor_values(
            kp, joint_indices_or_names, broadcast=True
        )
        kv_arr, _ = self._validate_motor_values(kv, idxs, broadcast=True)
        if np.any(kp_arr < 0) or np.any(kv_arr < 0):
            raise ValueError("gains must be nonnegative")
        ke = m.joint_target_ke.numpy()
        kd = m.joint_target_kd.numpy()
        for i, li in enumerate(idxs):
            if li < 0 or li >= len(be._global_dof_indices):
                continue
            g = be._global_dof_indices[li]
            if g >= len(ke):
                continue
            ke_i = float(kp_arr[i] if i < len(kp_arr) else kp_arr[0])
            kd_i = float(kv_arr[i] if i < len(kv_arr) else kv_arr[0])
            self._position_gains[li] = (ke_i, kd_i)
            if li not in self._force_mode:
                ke[g] = ke_i
                kd[g] = kd_i
        m.joint_target_ke.assign(ke)
        m.joint_target_kd.assign(kd)
        self._notify_drive_changes()

    def _notify_drive_changes(self):
        import newton

        self._backend_entity._scene.solver.notify_model_changed(
            newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES
        )

    def _capture_control_modes(self) -> dict[str, Any]:
        """Capture transient modes without snapshotting mutable drive gains."""
        be = self._backend_entity
        modes = be._scene.model.joint_target_mode
        return {
            "force_dofs": frozenset(self._force_mode),
            "target_modes": (
                modes.numpy()[be._global_dof_indices].copy()
                if modes is not None else None
            ),
        }

    def _restore_control_modes(self, snapshot: dict[str, Any]) -> None:
        """Restore saved modes using the latest configured position gains.

        The scene restores target/force values before this call. A gain change
        after saving the baseline remains in effect, including changes made
        while a DOF temporarily has its position drive disabled for force mode.
        """
        be = self._backend_entity
        model, control = be._scene.model, be._scene.control
        saved_force = snapshot["force_dofs"]
        changed = self._force_mode.symmetric_difference(saved_force)
        notify = bool(changed)
        if changed:
            kp, kd = model.joint_target_ke.numpy(), model.joint_target_kd.numpy()
            for local in changed:
                global_dof = be._global_dof_indices[local]
                if local in saved_force:
                    self._position_gains[local] = (float(kp[global_dof]), float(kd[global_dof]))
                    kp[global_dof], kd[global_dof] = 0.0, 0.0
                else:
                    kp[global_dof], kd[global_dof] = self._position_gains[local]
            model.joint_target_ke.assign(kp)
            model.joint_target_kd.assign(kd)
        if snapshot["target_modes"] is not None and model.joint_target_mode is not None:
            modes = model.joint_target_mode.numpy()
            if not np.array_equal(modes[be._global_dof_indices], snapshot["target_modes"]):
                modes[be._global_dof_indices] = snapshot["target_modes"]
                model.joint_target_mode.assign(modes)
                notify = True
        if saved_force and self._joint_force_limits:
            # A tighter actuator bound configured after the baseline still
            # applies to its restored force command.
            forces = control.joint_f.numpy()
            for local in saved_force.intersection(self._joint_force_limits):
                global_dof = be._global_dof_indices[local]
                limit = self._joint_force_limits[local]
                forces[global_dof] = np.clip(forces[global_dof], -limit, limit)
            control.joint_f.assign(forces)
        self._force_mode.clear()
        self._force_mode.update(saved_force)
        if notify:
            self._notify_drive_changes()

    def zero_all_dofs_velocity(self, **kwargs: Any) -> None:
        be = self._backend_entity
        if be is None or not self._backend_built() or not be._global_dof_indices:
            return
        scene = be._scene
        q = scene.state_0.joint_q.numpy().copy()
        qd = scene.state_0.joint_qd.numpy().copy()
        di = be._global_dof_indices
        qd[di] = 0
        self._write_state_subset(
            q, qd, [], di, list(range(be.body_start, be.body_end)), write_pose=False
        )

    def control_joint_positions(
        self, q: Union[List[float], Any], joint_indices: Optional[List[int]] = None
    ) -> None:
        be = self._backend_entity
        if be is None or not self._backend_built() or not be._global_dof_indices:
            return
        qv, local = self._validate_motor_values(q, joint_indices)
        m = be._scene.model
        ctl = be._scene.control
        m_pos = m.joint_target_q.numpy()
        c_pos = ctl.joint_target_q.numpy()
        m_ke = m.joint_target_ke.numpy()
        m_kd = m.joint_target_kd.numpy()
        m_vel = m.joint_target_qd.numpy()
        c_vel = ctl.joint_target_qd.numpy() if ctl.joint_target_qd is not None else None
        has_mode = m.joint_target_mode is not None
        if has_mode:
            m_mode = m.joint_target_mode.numpy()
        else:
            m_mode = None
        forces = ctl.joint_f.numpy()
        mode_changed = False
        for i, li in enumerate(local):
            if i >= len(qv) or li < 0 or li >= len(be._global_dof_indices):
                continue
            g = be._global_dof_indices[li]
            # Position targets have coordinate layout; gains/velocities use DOFs.
            # A preceding free joint has 7 coordinates but only 6 velocity DOFs.
            p = be._global_target_q_indices[li]
            if p >= len(m_pos):
                continue
            tgt = float(qv[i])
            m_pos[p] = tgt
            c_pos[p] = tgt
            if li in self._force_mode:
                mode_changed = True
                m_ke[g], m_kd[g] = self._position_gains[li]
                self._force_mode.remove(li)
            forces[g] = 0.0
            if g < len(m_vel):
                m_vel[g] = 0.0
            if c_vel is not None and g < len(c_vel):
                c_vel[g] = 0.0
            if m_mode is not None and g < len(m_mode):
                m_mode[g] = _NEWTON_JOINT_TARGET_POSITION
        ctl.joint_f.assign(forces)
        m.joint_target_q.assign(m_pos)
        ctl.joint_target_q.assign(c_pos)
        m.joint_target_ke.assign(m_ke)
        m.joint_target_kd.assign(m_kd)
        m.joint_target_qd.assign(m_vel)
        if c_vel is not None and ctl.joint_target_qd is not None:
            ctl.joint_target_qd.assign(c_vel)
        if m_mode is not None:
            m.joint_target_mode.assign(m_mode)
        if mode_changed:
            self._notify_drive_changes()

    def control_joint_forces(
        self, f: Union[List[float], Any], joint_indices: Optional[List[int]] = None
    ) -> None:
        """
        Force/torque control for Newton backend.

        Write joint_f and disable the selected position drives until the next
        position command; preserve configured gains for that transition.
        """
        be = self._backend_entity
        if be is None or not self._backend_built() or not be._global_dof_indices:
            return
        values, ids = self._validate_motor_values(f, joint_indices)
        model, control = be._scene.model, be._scene.control
        forces = control.joint_f.numpy()
        kp, kd = model.joint_target_ke.numpy(), model.joint_target_kd.numpy()
        for i, value in zip(ids, values):
            g = be._global_dof_indices[i]
            if i in self._joint_force_limits:
                limit = self._joint_force_limits[i]
                value = float(np.clip(value, -limit, limit))
            if i not in self._force_mode:
                self._position_gains[i] = (float(kp[g]), float(kd[g]))
            self._force_mode.add(i)
            kp[g], kd[g], forces[g] = 0.0, 0.0, value
        model.joint_target_ke.assign(kp)
        model.joint_target_kd.assign(kd)
        control.joint_f.assign(forces)
        self._notify_drive_changes()

    def set_joint_force_range(self, lower, upper, joint_indices=None) -> None:
        """Bound actuator effort for Steel's impulse-clamped drive rows.

        Steel's augmented drives only limit their explicit component, so they
        cannot provide this contract. Passive and contact forces are separate
        from the actuator effort, as they are in the source robot model.
        """
        scene = self._require_steel_joint_properties()
        if scene.solver.drive_mode != "rows":
            raise NotImplementedError(
                "Newton joint force limits require Steel drive_mode='rows'; "
                "augmented drives do not bound their complete reaction"
            )
        lo, ids = self._validate_motor_values(lower, joint_indices, broadcast=True)
        hi, _ = self._validate_motor_values(upper, ids, broadcast=True)
        if np.any(hi <= 0) or not np.array_equal(lo, -hi):
            # Newton interprets zero/nonfinite effort limits as unlimited.
            raise ValueError("Steel requires positive, finite, symmetric force limits")
        be = self._backend_entity
        global_ids = [be._global_dof_indices[i] for i in ids]
        limits = scene.model.joint_effort_limit.numpy()
        limits[global_ids] = hi
        scene.model.joint_effort_limit.assign(limits)
        self._joint_force_limits.update(zip(ids, map(float, hi)))
        forces = scene.control.joint_f.numpy()
        forces[global_ids] = np.clip(forces[global_ids], lo, hi)
        scene.control.joint_f.assign(forces)
        self._notify_drive_changes()

    def _require_steel_joint_properties(self):
        be = self._backend_entity
        if be is None or not self._backend_built():
            raise RuntimeError("Build the Newton scene before configuring joint properties")
        scene = be._scene
        if not scene._use_steel_solver:
            raise NotImplementedError(
                "These Newton joint property guarantees require SolverSteel; "
                "XPBD does not enforce drive effort limits"
            )
        return scene

    def set_joint_passive_properties(
        self, *, damping=None, armature=None, frictionloss=None, joint_indices=None
    ) -> None:
        """Set Steel's passive DOF properties separately from actuator gains.

        Dry friction requires Steel's CUDA-only ``enable_joint_friction`` option.
        Passing zero on CPU is explicit omission, not an emulation of friction.
        """
        import newton

        scene = self._require_steel_joint_properties()
        updates = {}
        flags = 0
        for name, values in (
            ("joint_damping", damping),
            ("joint_armature", armature),
            ("joint_friction", frictionloss),
        ):
            if values is None:
                continue
            vals, ids = self._validate_motor_values(values, joint_indices, broadcast=True)
            if np.any(vals < 0):
                raise ValueError("Passive joint properties must be finite and nonnegative")
            if name == "joint_friction" and np.any(vals > 0):
                if not scene.model.device.is_cuda or not scene.solver.enable_joint_friction:
                    raise NotImplementedError(
                        "Steel dry joint friction requires CUDA and enable_joint_friction=True"
                    )
            updates[name] = (vals, ids)
            flags |= (
                newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
                if name == "joint_armature"
                else newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES
            )
        # Validate every requested property before mutating any model array.
        for name, (vals, ids) in updates.items():
            array = getattr(scene.model, name)
            data = array.numpy()
            data[[self._backend_entity._global_dof_indices[i] for i in ids]] = vals
            array.assign(data)
        if updates:
            scene.solver.notify_model_changed(flags)

    def _resolve_newton_ee_body_index(self, link_name: str) -> int:
        be = self._backend_entity
        if be is None or not self._backend_built():
            return -1
        if be._link_body_indices:
            for i, name in enumerate(be._link_names):
                if _newton_joint_label_matches(str(link_name), str(name)):
                    return be._link_body_indices[i]
        labels = [str(x) for x in be._scene.model.body_label]
        name = str(link_name)
        name_short = name.split("/")[-1]
        lo = name.lower()
        lo_short = name_short.lower()
        for bi in range(be.body_start, be.body_end):
            lab = labels[bi]
            if lab == name:
                return bi
            short = lab.split("/")[-1]
            if (
                short == name
                or short == name_short
                or lab.lower() == lo
                or short.lower() == lo
                or short.lower() == lo_short
            ):
                return bi
        for bi in range(be.body_start, be.body_end):
            if name in labels[bi] or name_short in labels[bi]:
                return bi
        return -1

    def _ensure_newton_ik_solver(
        self, ee_body: int, use_rot: bool, link_off_wp: Any, link_rot_wp: Any
    ) -> None:
        import newton.ik as ik
        import warp as wp

        be = self._backend_entity
        m = be._scene.model
        dev = m.device
        key = (
            id(m),
            int(ee_body),
            bool(use_rot),
            float(link_off_wp[0]),
            float(link_off_wp[1]),
            float(link_off_wp[2]),
            *tuple(link_rot_wp),
        )
        if self._ik_cache_key == key and self._ik_solver is not None:
            return
        pos_t = wp.array([wp.vec3(0.0, 0.0, 0.0)], dtype=wp.vec3, device=dev)
        rot_t = wp.array([wp.vec4(0.0, 0.0, 0.0, 1.0)], dtype=wp.vec4, device=dev)
        self._ik_pos_obj = ik.IKObjectivePosition(
            link_index=ee_body,
            link_offset=link_off_wp,
            target_positions=pos_t,
            weight=1.0,
        )
        objectives: List[Any] = [self._ik_pos_obj]
        if use_rot:
            self._ik_rot_obj = ik.IKObjectiveRotation(
                link_index=ee_body,
                link_offset_rotation=link_rot_wp,
                target_rotations=rot_t,
                weight=1.0,
            )
            objectives.append(self._ik_rot_obj)
        else:
            self._ik_rot_obj = None
        self._ik_lim_obj = ik.IKObjectiveJointLimit(
            joint_limit_lower=m.joint_limit_lower,
            joint_limit_upper=m.joint_limit_upper,
            weight=10.0,
        )
        objectives.append(self._ik_lim_obj)
        self._ik_solver = ik.IKSolver(
            model=m,
            n_problems=1,
            objectives=objectives,
            # Matches newton.examples franka_cable_ik_pick_place; 0.1 over-damps and
            # leaves the arm short of the target (looks locked / fully extended).
            lambda_initial=0.05,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        self._ik_work = wp.zeros((1, m.joint_coord_count), dtype=wp.float32, device=dev)
        self._ik_state = m.state()
        self._ik_cache_key = key

    def inverse_kinematics(
        self,
        target_pos: List[float],
        ee_link_name: str,
        target_quat: Optional[List[float]] = None,
        **kwargs: Any,
    ) -> tuple:
        """
        Inverse kinematics via Newton's ``newton.ik.IKSolver`` (Levenberg-Marquardt on analytic Jacobians).

        Note: Newton's low-level ``eval_ik`` only maps maximal body coordinates back to joints; reaching
        a Cartesian target uses this constrained IK stack, matching ``newton.examples.ik``.
        """
        if newton is None:
            raise NotImplementedError("newton is not installed")
        try:
            importlib.import_module("newton.ik")
        except Exception as e:
            raise NotImplementedError(f"newton.ik is not available: {e}") from e

        return_error = bool(kwargs.pop("return_error", False))
        # 24 LM iterations per solve is what the official Newton Franka IK demos use.
        max_iters = max(
            1, int(kwargs.pop("ik_iterations", kwargs.pop("max_iterations", 24)))
        )
        init_qpos = kwargs.pop("init_qpos", None)
        dofs_idx_local = kwargs.pop("dofs_idx_local", None)
        link_off = kwargs.pop("link_offset", (0.0, 0.0, 0.0))

        be = self._backend_entity
        if be is None or not self._backend_built():
            raise NotImplementedError(
                "inverse_kinematics requires a built Newton scene"
            )
        if not getattr(be, "expose_joints", False) or not be._joint_name_per_dof:
            raise NotImplementedError(
                "inverse_kinematics is only supported for articulated Newton entities (urdf / mjcf)"
            )
        coord_keep = set(getattr(be, "_entity_joint_coord_indices", []) or [])
        if dofs_idx_local is not None:
            sub_keep = {
                be._global_q_coord_indices[int(li)]
                for li in dofs_idx_local
                if 0 <= int(li) < len(be._global_q_coord_indices)
            }
            if sub_keep:
                coord_keep = sub_keep
        if not coord_keep:
            raise RuntimeError(
                "Entity has no joint coordinates on the Newton model (cannot IK)"
            )

        ee_body = self._resolve_newton_ee_body_index(ee_link_name)
        if ee_body < 0:
            raise ValueError(
                f"Link '{ee_link_name}' not found for this entity on the Newton model"
            )

        import warp as wp

        scene = be._scene
        m = scene.model
        use_rot = target_quat is not None
        link_off_wp = wp.vec3(
            float(link_off[0]),
            float(link_off[1]),
            float(link_off[2]),
        )
        link_rot_wp = wp.quat_identity()
        if be._link_body_indices:
            for i, name in enumerate(be._link_names):
                if _newton_joint_label_matches(str(ee_link_name), str(name)):
                    frame = be._link_body_transforms[i]
                    link_off_wp = wp.transform_point(frame, link_off_wp)
                    link_rot_wp = wp.transform_get_rotation(frame)
                    break
        self._ensure_newton_ik_solver(ee_body, use_rot, link_off_wp, link_rot_wp)

        # Solve IK in a work buffer to preserve the live physics state.
        st0 = scene.state_0
        live_q = (
            st0.joint_q if st0 is not None and st0.joint_q is not None else m.joint_q
        )
        jq_saved = np.asarray(live_q.numpy(), dtype=np.float32).reshape(-1).copy()
        tp = wp.vec3(
            float(target_pos[0]),
            float(target_pos[1]),
            float(target_pos[2]),
        )
        assert self._ik_pos_obj is not None
        self._ik_pos_obj.set_target_position(0, tp)
        if use_rot and self._ik_rot_obj is not None:
            # Unisis / teleop use wxyz; Newton IKObjectiveRotation expects xyzw.
            w, x, y, z = [float(v) for v in target_quat[:4]]  # type: ignore[index]
            self._ik_rot_obj.set_target_rotation(0, wp.vec4(x, y, z, w))

        q_seed = jq_saved.copy()
        if init_qpos is not None:
            init = np.asarray(init_qpos, dtype=np.float32).flatten()
            motor_local = self.get_joint_indices(None)
            for i, li in enumerate(motor_local):
                if i < len(init) and li < len(be._global_q_coord_indices):
                    qi = be._global_q_coord_indices[li]
                    if qi < len(q_seed):
                        q_seed[qi] = init[i]

        buf = self._ik_work.numpy()
        buf[0, :] = q_seed
        self._ik_work.assign(buf)

        assert self._ik_solver is not None
        self._ik_solver.step(self._ik_work, self._ik_work, iterations=max_iters)

        out = self._ik_work.numpy()[0].copy()
        for i in range(len(out)):
            if i not in coord_keep:
                out[i] = jq_saved[i]

        # Read motor DOFs from the IK solution vector directly. ``get_dof_positions``
        # reads ``state.joint_q``, which eval_fk does not update — returning the old
        # pose made every teleop candidate look wrong and fight the mutated FK.
        motor_local = self.get_joint_indices(None)
        motor_q_list: List[float] = []
        for li in motor_local:
            if li < 0 or li >= len(be._global_q_coord_indices):
                continue
            qi = be._global_q_coord_indices[li]
            motor_q_list.append(float(out[qi]) if qi < len(out) else 0.0)
        motor_q = np.asarray(motor_q_list, dtype=np.float64).reshape(-1)

        if not np.isfinite(motor_q).all():
            raise RuntimeError("Newton IK produced non-finite joint targets")
        ee_err = None
        if return_error:
            self._ik_state.joint_q.assign(out)
            self._ik_state.joint_qd.zero_()
            newton.eval_fk(
                m, self._ik_state.joint_q, self._ik_state.joint_qd, self._ik_state
            )
            pose = wp.transform(*self._ik_state.body_q.numpy()[ee_body])
            ee_p = np.asarray(wp.transform_point(pose, link_off_wp), dtype=np.float64)
            ee_err = float(
                np.linalg.norm(ee_p - np.asarray(target_pos[:3], dtype=np.float64))
            )

        if not return_error:
            return (motor_q,)
        return (motor_q, float(ee_err if ee_err is not None else 0.0))
