"""
Newton backend entity: wraps NewtonBackendBody; link/joint API aligned with Unisis sensors and policies.
"""

from __future__ import annotations

import importlib
import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Union

import numpy as np

from unisis.engine.mjcf_links import get_link_names_from_mjcf
from unisis.scene.entities.base_entity import BaseEntity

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


class NewtonEntity(BaseEntity):
    """Unisis entity when backend is Newton."""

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
            position=position,
            rotation=rotation,
            velocity=velocity,
            config=config,
            backend_entity=backend_entity,
        )
        self._idx: Optional[int] = None
        self._all_link_names: List[str] = []
        self._link_name_to_index: Dict[str, int] = {}
        # Cached Newton IK (newton.ik.IKSolver); rebuilt when model / EE / orientation objective changes.
        self._ik_solver: Any = None
        self._ik_pos_obj: Any = None
        self._ik_rot_obj: Any = None
        self._ik_lim_obj: Any = None
        self._ik_work: Any = None
        self._ik_cache_key: Any = None
        self._prefill_link_names()

    def _prefill_link_names(self) -> None:
        fp = self._config.get("file")
        if not fp or not isinstance(fp, str) or not os.path.isfile(fp):
            return
        if self._type == "mjcf":
            base, names = get_link_names_from_mjcf(fp)
            ordered = [base] + [n for n in names if n != base]
            self._all_link_names = ordered
            self._link_name_to_index = {n: i - 1 for i, n in enumerate(ordered)}
            self._link_name_to_index[base] = -1
        elif self._type == "urdf":
            try:
                root = ET.parse(fp).getroot()
                names = [
                    ln.get("name") for ln in root.findall("link") if ln.get("name")
                ]
                self._all_link_names = list(names)
                for i, n in enumerate(names):
                    self._link_name_to_index[n] = -1 if i == 0 else i - 1
            except ET.ParseError:
                pass

    def _set_idx(self, idx: int) -> None:
        self._idx = idx

    def get_backend_index(self) -> Optional[int]:
        if self._backend_entity is not None and hasattr(self._backend_entity, "idx"):
            return int(self._backend_entity.idx)
        return self._idx

    def set_backend_entity(self, backend_entity: Any) -> None:
        self._ik_solver = None
        self._ik_pos_obj = None
        self._ik_rot_obj = None
        self._ik_lim_obj = None
        self._ik_work = None
        self._ik_cache_key = None
        super().set_backend_entity(backend_entity)
        if backend_entity is not None and hasattr(backend_entity, "idx"):
            self._idx = int(backend_entity.idx)

    def _backend_built(self) -> bool:
        be = self._backend_entity
        if be is None or getattr(be, "_scene", None) is None:
            return False
        sc = be._scene
        return bool(getattr(sc, "_built", False)) and sc.model is not None

    def _apply_kinematic_pose_if_needed(self) -> None:
        """Push Unisis pose into Newton free-joint coords (primitives + floating URDF)."""
        be = self._backend_entity
        if (
            be is not None
            and self._backend_built()
            and int(getattr(be, "kinematic_joint_q_start", -1)) >= 0
        ):
            be.apply_kinematic_pose_from_unisis(self._position, self._rotation)

    def _sync_position_to_backend(self, position: List[float]) -> None:
        self._apply_kinematic_pose_if_needed()

    def _sync_rotation_to_backend(self, rotation: List[float]) -> None:
        self._apply_kinematic_pose_if_needed()

    def _sync_velocity_to_backend(self, velocity: List[float]) -> None:
        pass

    def _sync_links_to_backend(self) -> None:
        pass

    def _sync_joints_to_backend(self) -> None:
        pass

    def update_from_backend(self) -> None:
        be = self._backend_entity
        if be is None or getattr(be, "_scene", None) is None:
            return
        self._position = list(be.get_pos().tolist())
        self._rotation = list(be.get_quat().tolist())
        self._velocity = [0.0, 0.0, 0.0]

    def _get_links_impl(self) -> List[Dict[str, Any]]:
        be = self._backend_entity
        if (
            be is not None
            and getattr(be, "_scene", None) is not None
            and getattr(be, "_link_names", None)
        ):
            out: List[Dict[str, Any]] = []
            for i, name in enumerate(be._link_names):
                idx_loc = -1 if i == 0 else i - 1
                pos, quat = be.get_link_world_pose(idx_loc)
                out.append(
                    {
                        "index_local": idx_loc,
                        "index_global": None,
                        "name": name,
                        "position": list(pos),
                        "rotation": list(quat),
                        "velocity": [0.0] * 6,
                    }
                )
            return out
        if self._all_link_names:
            out = []
            for i, name in enumerate(self._all_link_names):
                idx_loc = self._link_name_to_index.get(name, -1 if i == 0 else i - 1)
                out.append(
                    {
                        "index_local": idx_loc,
                        "name": name,
                        "position": list(self._position),
                        "rotation": list(self._rotation),
                        "velocity": [0.0] * 6,
                    }
                )
            return out
        return []

    def _get_joints_impl(self) -> List[Dict[str, Any]]:
        be = self._backend_entity
        if (
            be is None
            or not getattr(be, "expose_joints", False)
            or not self._backend_built()
            or not be._joint_name_per_dof
        ):
            return []
        st = be._scene.state_0
        jq = (
            st.joint_q.numpy()
            if st is not None and st.joint_q is not None
            else np.array([])
        )
        jqd = (
            st.joint_qd.numpy()
            if st is not None and st.joint_qd is not None
            else np.array([])
        )
        out: List[Dict[str, Any]] = []
        for local_i, name in enumerate(be._joint_name_per_dof):
            qi = be._global_q_coord_indices[local_i]
            di = be._global_dof_indices[local_i]
            pos = float(jq[qi]) if qi < len(jq) else 0.0
            vel = float(jqd[di]) if di < len(jqd) else 0.0
            cached = self._joints.get(name, {})
            out.append(
                {
                    "name": name,
                    "parent_link": None,
                    "child_link": None,
                    "dof_index": local_i,
                    "limits": None,
                    "position": cached.get("position", pos),
                    "velocity": cached.get("velocity", vel),
                }
            )
        return out

    def get_joint(self, joint_name: str) -> Optional[Dict[str, Any]]:
        for joint in self.get_joints():
            jn = joint.get("name")
            if jn is not None and _newton_joint_label_matches(joint_name, str(jn)):
                return joint
        return None

    def get_joint_count(self) -> int:
        be = self._backend_entity
        if be is None or not getattr(be, "expose_joints", False):
            return 0
        return len(getattr(be, "_global_dof_indices", []) or [])

    def get_AABB(self) -> Optional[np.ndarray]:
        """World AABB as ``(2, 3)`` ``[min, max]`` for EE aim-disc raycasts."""
        be = self._backend_entity
        cfg = self.config if isinstance(self.config, dict) else {}
        et = str(self.type or cfg.get("type") or "").strip().lower()

        # Primitives: cheap config extents around the live root pose.
        if et == "cylinder":
            pos = np.asarray(self.get_pos(), dtype=np.float64).reshape(3)
            r = float(cfg.get("radius", 0.05))
            h = float(cfg.get("height", 0.1))
            half = 0.5 * h
            return np.array(
                [
                    [pos[0] - r, pos[1] - r, pos[2] - half],
                    [pos[0] + r, pos[1] + r, pos[2] + half],
                ],
                dtype=np.float64,
            )
        if et == "box":
            pos = np.asarray(self.get_pos(), dtype=np.float64).reshape(3)
            size = cfg.get("size") or cfg.get("extents") or [0.1, 0.1, 0.1]
            hx, hy, hz = [0.5 * float(v) for v in list(size)[:3]]
            return np.array(
                [
                    [pos[0] - hx, pos[1] - hy, pos[2] - hz],
                    [pos[0] + hx, pos[1] + hy, pos[2] + hz],
                ],
                dtype=np.float64,
            )
        if et == "plane" or bool(getattr(be, "is_static_plane", False)):
            pos = np.asarray(self.get_pos(), dtype=np.float64).reshape(3)
            return np.array(
                [
                    [pos[0] - 50.0, pos[1] - 50.0, pos[2] - 0.02],
                    [pos[0] + 50.0, pos[1] + 50.0, pos[2] + 0.02],
                ],
                dtype=np.float64,
            )

        # Mesh / robot: union Newton shape collision AABBs for this body span.
        if be is None or be._scene is None or be._scene.model is None:
            return None
        if be.body_start >= be.body_end:
            return None
        model = be._scene.model
        lower = getattr(model, "shape_collision_aabb_lower", None)
        upper = getattr(model, "shape_collision_aabb_upper", None)
        shape_body = getattr(model, "shape_body", None)
        if lower is None or upper is None or shape_body is None:
            return None
        lo_np = lower.numpy()
        up_np = upper.numpy()
        body_np = shape_body.numpy()
        mins: Optional[np.ndarray] = None
        maxs: Optional[np.ndarray] = None
        for si in range(int(getattr(model, "shape_count", 0) or len(body_np))):
            bi = int(body_np[si])
            if bi < be.body_start or bi >= be.body_end:
                continue
            lo = np.asarray(lo_np[si], dtype=np.float64).reshape(3)
            up = np.asarray(up_np[si], dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(up)):
                continue
            mins = lo.copy() if mins is None else np.minimum(mins, lo)
            maxs = up.copy() if maxs is None else np.maximum(maxs, up)
        if mins is None or maxs is None:
            return None
        return np.stack([mins, maxs], axis=0)

    def get_joint_names(self) -> List[str]:
        be = self._backend_entity
        if be is None or not be._joint_name_per_dof:
            return []
        seen: set = set()
        ordered: List[str] = []
        for n in be._joint_name_per_dof:
            if n in seen:
                continue
            seen.add(n)
            ordered.append(n)
        return ordered

    def get_joint_indices(self, joint_names: Optional[List[str]] = None) -> List[int]:
        be = self._backend_entity
        names_list = be._joint_name_per_dof if be is not None else []
        if not names_list:
            return []
        if joint_names is None:
            return list(range(len(names_list)))
        out: List[int] = []
        for name in joint_names:
            found: Optional[int] = None
            for i, lab in enumerate(names_list):
                if _newton_joint_label_matches(str(name), str(lab)):
                    found = i
                    break
            if found is not None:
                out.append(found)
        return out

    def get_dof_positions(self, joint_indices: Optional[List[int]] = None) -> Any:
        be = self._backend_entity
        if be is None or not self._backend_built() or not be._global_q_coord_indices:
            return np.array([], dtype=np.float64)
        st = be._scene.state_0
        if st is None or st.joint_q is None:
            return np.array([], dtype=np.float64)
        jq = st.joint_q.numpy()
        local = (
            joint_indices
            if joint_indices is not None
            else list(range(len(be._global_q_coord_indices)))
        )
        vals = []
        for li in local:
            if li < 0 or li >= len(be._global_q_coord_indices):
                continue
            qi = be._global_q_coord_indices[li]
            vals.append(float(jq[qi]) if qi < len(jq) else 0.0)
        return np.array(vals, dtype=np.float64)

    def get_dof_velocities(self, joint_indices: Optional[List[int]] = None) -> Any:
        be = self._backend_entity
        if be is None or not self._backend_built() or not be._global_dof_indices:
            return np.array([], dtype=np.float64)
        st = be._scene.state_0
        if st is None or st.joint_qd is None:
            return np.array([], dtype=np.float64)
        jqd = st.joint_qd.numpy()
        local = (
            joint_indices
            if joint_indices is not None
            else list(range(len(be._global_dof_indices)))
        )
        vals = []
        for li in local:
            if li < 0 or li >= len(be._global_dof_indices):
                continue
            di = be._global_dof_indices[li]
            vals.append(float(jqd[di]) if di < len(jqd) else 0.0)
        return np.array(vals, dtype=np.float64)

    def set_dofs_position(
        self,
        position: Union[List[float], Any],
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        be = self._backend_entity
        if be is None or not self._backend_built() or not be._global_q_coord_indices:
            return
        import newton

        pos = np.asarray(position, dtype=np.float64).flatten()
        scene = be._scene
        m = scene.model
        jq = m.joint_q.numpy()
        local = (
            joint_indices
            if joint_indices is not None
            else list(range(len(be._global_q_coord_indices)))
        )
        for i, li in enumerate(local):
            if i >= len(pos) or li < 0 or li >= len(be._global_q_coord_indices):
                continue
            qi = be._global_q_coord_indices[li]
            if qi < len(jq):
                jq[qi] = pos[i]
        m.joint_q.assign(jq)
        if scene.state_0 is not None and scene.state_0.joint_q is not None:
            s0_jq = scene.state_0.joint_q.numpy()
            s0_jq[: len(jq)] = jq[: len(s0_jq)]
            scene.state_0.joint_q.assign(s0_jq)
        if scene.state_1 is not None and scene.state_1.joint_q is not None:
            s1_jq = scene.state_1.joint_q.numpy()
            s1_jq[: len(jq)] = jq[: len(s1_jq)]
            scene.state_1.joint_q.assign(s1_jq)
        newton.eval_fk(m, m.joint_q, m.joint_qd, scene.state_0)
        if scene.state_1 is not None:
            newton.eval_fk(m, m.joint_q, m.joint_qd, scene.state_1)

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
        idxs: List[int]
        if joint_indices_or_names is None:
            idxs = list(range(len(be._global_dof_indices)))
        elif joint_indices_or_names and isinstance(joint_indices_or_names[0], str):
            idxs = self.get_joint_indices(
                [str(x) for x in joint_indices_or_names]  # type: ignore[arg-type]
            )
        else:
            idxs = [int(x) for x in joint_indices_or_names]  # type: ignore[arg-type]
        kp_arr = np.asarray(kp, dtype=np.float64).flatten()
        kv_arr = np.asarray(kv, dtype=np.float64).flatten()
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
            ke[g] = ke_i
            kd[g] = kd_i
        m.joint_target_ke.assign(ke)
        m.joint_target_kd.assign(kd)

    def zero_all_dofs_velocity(self, **kwargs: Any) -> None:
        be = self._backend_entity
        if be is None or not self._backend_built() or not be._global_dof_indices:
            return
        import newton

        scene = be._scene
        m = scene.model
        jqd = m.joint_qd.numpy()
        for g in be._global_dof_indices:
            if g < len(jqd):
                jqd[g] = 0.0
        m.joint_qd.assign(jqd)
        if scene.state_0 is not None and scene.state_0.joint_qd is not None:
            s0_jqd = scene.state_0.joint_qd.numpy()
            s0_jqd[: len(jqd)] = jqd[: len(s0_jqd)]
            scene.state_0.joint_qd.assign(s0_jqd)
        if scene.state_1 is not None and scene.state_1.joint_qd is not None:
            s1_jqd = scene.state_1.joint_qd.numpy()
            s1_jqd[: len(jqd)] = jqd[: len(s1_jqd)]
            scene.state_1.joint_qd.assign(s1_jqd)
        newton.eval_fk(m, m.joint_q, m.joint_qd, scene.state_0)
        if scene.state_1 is not None:
            newton.eval_fk(m, m.joint_q, m.joint_qd, scene.state_1)

    def control_joint_positions(
        self, q: Union[List[float], Any], joint_indices: Optional[List[int]] = None
    ) -> None:
        be = self._backend_entity
        if be is None or not self._backend_built() or not be._global_dof_indices:
            return
        qv = np.asarray(q, dtype=np.float64).flatten()
        local = (
            joint_indices
            if joint_indices is not None
            else list(range(len(be._global_dof_indices)))
        )
        m = be._scene.model
        ctl = be._scene.control
        # Newton 1.5 renamed joint_target_pos/vel → joint_target_q/qd.
        _pos = getattr(m, "joint_target_q", None) or m.joint_target_pos
        _cpos = getattr(ctl, "joint_target_q", None) or ctl.joint_target_pos
        _vel = getattr(m, "joint_target_qd", None) or m.joint_target_vel
        _cvel = getattr(ctl, "joint_target_qd", None) or getattr(
            ctl, "joint_target_vel", None
        )
        m_pos = _pos.numpy()
        c_pos = _cpos.numpy()
        m_ke = m.joint_target_ke.numpy()
        m_kd = m.joint_target_kd.numpy()
        m_vel = _vel.numpy()
        c_vel = _cvel.numpy() if _cvel is not None else None
        has_mode = m.joint_target_mode is not None
        if has_mode:
            m_mode = m.joint_target_mode.numpy()
        else:
            m_mode = None
        default_ke = 4500.0
        default_kd = 450.0
        for i, li in enumerate(local):
            if i >= len(qv) or li < 0 or li >= len(be._global_dof_indices):
                continue
            g = be._global_dof_indices[li]
            if g >= len(m_pos):
                continue
            tgt = float(qv[i])
            m_pos[g] = tgt
            c_pos[g] = tgt
            if g < len(m_ke) and float(m_ke[g]) <= 0.0:
                m_ke[g] = default_ke
            if g < len(m_kd) and float(m_kd[g]) <= 0.0:
                m_kd[g] = default_kd
            if g < len(m_vel):
                m_vel[g] = 0.0
            if c_vel is not None and g < len(c_vel):
                c_vel[g] = 0.0
            if m_mode is not None and g < len(m_mode):
                m_mode[g] = _NEWTON_JOINT_TARGET_POSITION
        _pos.assign(m_pos)
        _cpos.assign(c_pos)
        m.joint_target_ke.assign(m_ke)
        m.joint_target_kd.assign(m_kd)
        _vel.assign(m_vel)
        if c_vel is not None and _cvel is not None:
            _cvel.assign(c_vel)
        if m_mode is not None:
            m.joint_target_mode.assign(m_mode)

    def control_joint_forces(
        self, f: Union[List[float], Any], joint_indices: Optional[List[int]] = None
    ) -> None:
        """
        Force/torque control for Newton backend.

        This uses model/control joint target force and sets the target mode to FORCE
        when available.
        """
        be = self._backend_entity
        if be is None or not self._backend_built() or not be._global_dof_indices:
            return
        m = be._scene.model
        ctl = be._scene.control
        if not hasattr(m, "joint_target_force") or not hasattr(
            ctl, "joint_target_force"
        ):
            raise NotImplementedError(
                "Newton backend has no joint_target_force/control joint_target_force"
            )

        fv = np.asarray(f, dtype=np.float64).flatten()
        local = (
            joint_indices
            if joint_indices is not None
            else list(range(len(be._global_dof_indices)))
        )

        m_force = m.joint_target_force.numpy()
        c_force = ctl.joint_target_force.numpy()
        has_mode = m.joint_target_mode is not None
        if has_mode:
            m_mode = m.joint_target_mode.numpy()
        else:
            m_mode = None

        for i, li in enumerate(local):
            if i >= len(fv) or li < 0 or li >= len(be._global_dof_indices):
                continue
            g = be._global_dof_indices[li]
            if g >= len(m_force):
                continue
            tgt = float(fv[i])
            m_force[g] = tgt
            c_force[g] = tgt
            if m_mode is not None and g < len(m_mode):
                m_mode[g] = _NEWTON_JOINT_TARGET_FORCE

        m.joint_target_force.assign(m_force)
        ctl.joint_target_force.assign(c_force)
        if m_mode is not None:
            m.joint_target_mode.assign(m_mode)

    def _resolve_newton_ee_body_index(self, link_name: str) -> int:
        be = self._backend_entity
        if be is None or not self._backend_built():
            return -1
        labels = [str(x) for x in be._scene.model.body_label]
        name = str(link_name)
        lo = name.lower()
        for bi in range(be.body_start, be.body_end):
            lab = labels[bi]
            if lab == name:
                return bi
            short = lab.split("/")[-1]
            if short == name or lab.lower() == lo or short.lower() == lo:
                return bi
        for bi in range(be.body_start, be.body_end):
            if name in labels[bi]:
                return bi
        return -1

    def _ensure_newton_ik_solver(
        self, ee_body: int, use_rot: bool, link_off_wp: Any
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
                link_offset_rotation=wp.quat_identity(),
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
        self._ik_cache_key = key

    def inverse_kinematics(
        self,
        target_pos: List[float],
        ee_link_name: str,
        target_quat: Optional[List[float]] = None,
        **kwargs: Any,
    ) -> tuple:
        """
        Inverse kinematics via Newton's ``newton.ik.IKSolver`` (Levenberg–Marquardt on analytic Jacobians).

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
        self._ensure_newton_ik_solver(ee_body, use_rot, link_off_wp)

        # Live pose after dynamics lives in state.joint_q; model.joint_q can lag.
        # Seed / restore from state so IK matches what teleop actually sees.
        st0 = scene.state_0
        if st0 is not None and st0.joint_q is not None:
            live_q = np.asarray(st0.joint_q.numpy(), dtype=np.float32).reshape(-1)
            live_qd = (
                np.asarray(st0.joint_qd.numpy(), dtype=np.float32).reshape(-1)
                if st0.joint_qd is not None
                else np.asarray(m.joint_qd.numpy(), dtype=np.float32).reshape(-1)
            )
            m.joint_q.assign(live_q.astype(m.joint_q.numpy().dtype, copy=False))
            m.joint_qd.assign(live_qd.astype(m.joint_qd.numpy().dtype, copy=False))
        jq_saved = np.asarray(m.joint_q.numpy(), dtype=np.float32).reshape(-1).copy()
        qd_saved = np.asarray(m.joint_qd.numpy(), dtype=np.float32).reshape(-1).copy()

        newton.eval_fk(m, m.joint_q, m.joint_qd, scene.state_0)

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

        jq_tgt_dtype = m.joint_q.numpy().dtype
        merged_jq = np.asarray(out, dtype=jq_tgt_dtype)
        m.joint_q.assign(merged_jq)

        qd_np = np.asarray(qd_saved, dtype=np.float32).copy()
        entity_dof = set(be._global_dof_indices)
        for d in range(len(qd_np)):
            if d in entity_dof:
                qd_np[d] = 0.0
        m.joint_qd.assign(qd_np.astype(m.joint_qd.numpy().dtype, copy=False))

        newton.eval_fk(m, m.joint_q, m.joint_qd, scene.state_0)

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

        ee_err = None
        if return_error:
            row = scene.state_0.body_q.numpy()[ee_body]
            ee_p = np.array(row[:3], dtype=np.float64)
            ee_err = float(
                np.linalg.norm(ee_p - np.asarray(target_pos[:3], dtype=np.float64))
            )

        # Restore pre-IK state so physics continues from the real pose.
        m.joint_q.assign(np.asarray(jq_saved, dtype=jq_tgt_dtype))
        m.joint_qd.assign(np.asarray(qd_saved, dtype=m.joint_qd.numpy().dtype))
        # eval_fk updates body_q only; teleop reads state.joint_q — keep them in sync.
        if scene.state_0 is not None and scene.state_0.joint_q is not None:
            scene.state_0.joint_q.assign(np.asarray(jq_saved, dtype=jq_tgt_dtype))
            if scene.state_0.joint_qd is not None:
                scene.state_0.joint_qd.assign(
                    np.asarray(qd_saved, dtype=m.joint_qd.numpy().dtype)
                )
        if scene.state_1 is not None and scene.state_1.joint_q is not None:
            scene.state_1.joint_q.assign(np.asarray(jq_saved, dtype=jq_tgt_dtype))
            if scene.state_1.joint_qd is not None:
                scene.state_1.joint_qd.assign(
                    np.asarray(qd_saved, dtype=m.joint_qd.numpy().dtype)
                )
        newton.eval_fk(m, m.joint_q, m.joint_qd, scene.state_0)
        if scene.state_1 is not None:
            newton.eval_fk(m, m.joint_q, m.joint_qd, scene.state_1)

        if not return_error:
            return (motor_q,)
        return (motor_q, float(ee_err if ee_err is not None else 0.0))

    def get_link(self, link_id: Union[int, str]) -> Optional[Any]:
        links = self.get_links()
        if isinstance(link_id, int):
            for L in links:
                if L.get("index_local") == link_id:
                    return L
        else:
            key = str(link_id)
            for L in links:
                name = str(L.get("name") or "")
                if name == key or name.split("/")[-1] == key:
                    return L
        return None

    def get_link_names(self) -> List[str]:
        """Link names in tree order (same as get_links); used by policy runners."""
        out: List[str] = []
        for L in self.get_links():
            n = L.get("name")
            if n:
                out.append(str(n))
        return out

    def _link_local_to_body_index(self, link_local: int) -> int:
        be = self._backend_entity
        if be is None or not self._backend_built() or be.body_start >= be.body_end:
            return -1
        if link_local < 0:
            bi = be.body_start
        else:
            bi = be.body_start + link_local + 1
        return max(be.body_start, min(int(bi), be.body_end - 1))

    def get_link_orientation_quat(self, link_name: str) -> Any:
        link = self.get_link(link_name)
        if link is None:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        idx_loc = int(link.get("index_local", -1))
        be = self._backend_entity
        if be is None or not self._backend_built():
            return np.asarray(self._rotation, dtype=np.float32)
        _, quat = be.get_link_world_pose(idx_loc)
        return np.asarray(quat, dtype=np.float32)

    def get_link_angular_velocity(self, link_name: str) -> Any:
        link = self.get_link(link_name)
        if link is None:
            return np.zeros(3, dtype=np.float32)
        idx_loc = int(link.get("index_local", -1))
        be = self._backend_entity
        scene = getattr(be, "_scene", None) if be is not None else None
        st = getattr(scene, "state_0", None) if scene is not None else None
        if be is None or not self._backend_built() or st is None or st.body_qd is None:
            return np.zeros(3, dtype=np.float32)
        bi = self._link_local_to_body_index(idx_loc)
        if bi < 0:
            return np.zeros(3, dtype=np.float32)
        row = st.body_qd.numpy()[bi]
        return np.asarray(row[3:6], dtype=np.float32)

    def get_orientation_quat(self) -> Any:
        be = self._backend_entity
        if be is not None and self._backend_built():
            return np.asarray(be.get_quat(), dtype=np.float32)
        return np.asarray(self._rotation, dtype=np.float32)

    def get_angular_velocity_world(self) -> Any:
        """Root body angular velocity in world frame (rad/s); last 3 of Newton spatial velocity."""
        be = self._backend_entity
        if be is None or not self._backend_built():
            return np.zeros(3, dtype=np.float32)
        scene = be._scene
        st = getattr(scene, "state_0", None)
        if st is None or st.body_qd is None:
            return np.zeros(3, dtype=np.float32)
        bi = be._root_body_index()
        if bi < 0:
            return np.zeros(3, dtype=np.float32)
        row = st.body_qd.numpy()[bi]
        return np.asarray(row[3:6], dtype=np.float32)
