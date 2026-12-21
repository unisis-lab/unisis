"""
MuJoCo entity: bound to MjModel/MjData after scene build.
"""

import logging
import re
from typing import Any, Dict, List, Optional

import numpy as np

from unisis.scene.entities.base_entity import BaseEntity
from unisis.scene.entities.mujoco_entity_control import _MuJoCoEntityControlMixin

logger = logging.getLogger(__name__)


class MuJoCoEntity(_MuJoCoEntityControlMixin, BaseEntity):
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
        self._mocap_id: int = -1
        self._is_floating_base: bool = False
        self._target_qpos: Dict[int, float] = {}
        self._joint_kp_map: Dict[int, float] = {}
        self._joint_kv_map: Dict[int, float] = {}
        self._force_targets = {}
        self._servo_parameters = {}
        self._joint_ids = []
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
        is_floating_base: bool = False,
        joint_ids: Optional[List[int]] = None,
        body_ids: Optional[List[int]] = None,
    ) -> None:
        self._model = model
        self._data = data
        self._actuator_indices = actuator_indices or []
        self._qpos_slice = qpos_slice
        self._body_id = body_id
        if body_ids is not None:
            self._body_ids = list(body_ids)
        elif body_id >= 0:
            owned = {body_id}
            for child in range(body_id + 1, model.nbody):
                if int(model.body_parentid[child]) in owned:
                    owned.add(child)
            self._body_ids = sorted(owned)
        else:
            self._body_ids = list(range(1, model.nbody))
        self._is_floating_base = bool(is_floating_base)
        if body_id >= 0 and model is not None and hasattr(model, "body_mocapid"):
            self._mocap_id = int(model.body_mocapid[body_id])
        else:
            self._mocap_id = -1
        self._mink_configuration = mink_configuration
        self._scene_ref = scene_ref
        self._mink_ik = None
        self._joint_ids = (
            list(range(model.njnt)) if joint_ids is None else list(joint_ids)
        )
        self._target_qpos.clear()
        self._force_targets.clear()
        self._joint_kp_map.clear()
        self._joint_kv_map.clear()
        self._servo_parameters = {
            a: (
                model.actuator_gainprm[a].copy(),
                model.actuator_biasprm[a].copy(),
                int(model.actuator_ctrllimited[a]),
            )
            for a in range(model.nu)
            if model.actuator_biasprm[a, 1] < 0
        }

    def _set_idx(self, idx: int) -> None:
        self._idx = idx

    def get_backend_index(self) -> Optional[int]:
        return self._idx

    @property
    def idx(self) -> int:
        """Backend index for sync (entity_refs order)."""
        return self._idx if self._idx is not None else -1

    def _resolve_ee_frame_name(self, ee_link_name: str) -> str:
        import mujoco

        ee = str(ee_link_name or "hand")
        for obj_type in (mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_SITE):
            if mujoco.mj_name2id(self._model, obj_type, ee) >= 0:
                return ee
        eid = str(getattr(self, "id", "") or "").strip()
        if eid:
            safe = re.sub(r"[^0-9A-Za-z_]+", "_", eid).strip("_")
            for prefix in (safe, eid):
                if not prefix:
                    continue
                cand = f"{prefix}__{ee}"
                for obj_type in (mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_SITE):
                    if mujoco.mj_name2id(self._model, obj_type, cand) >= 0:
                        return cand
        return ee

    def _ensure_mink_ik(self, ee_link_name: str = "hand") -> Any:
        if self._model is None or self._data is None:
            raise RuntimeError("MuJoCo entity is not bound to model/data")
        ee = self._resolve_ee_frame_name(ee_link_name)
        if self._mink_ik is not None:
            if getattr(self._mink_ik, "eef_frame", None) != ee:
                from unisis.scene.entities.mujoco_ik import FrankaMinkIK

                self._mink_ik = FrankaMinkIK(
                    configuration=self._mink_ik.configuration,
                    eef_frame=ee,
                )
            return self._mink_ik
        from unisis.scene.entities.mujoco_ik import FrankaMinkIK

        # Solve IK in separate MjData to preserve the live scene state.
        self._mink_ik = FrankaMinkIK(model=self._model, eef_frame=ee)
        return self._mink_ik

    def _write_root_pose(self, value, *, rotation=False):
        import mujoco

        model, data = self._model, self._data
        if model is None or data is None:
            return
        value = np.asarray(value, dtype=float)
        if not np.isfinite(value).all():
            raise ValueError("root pose must be finite")
        if rotation:
            norm = np.linalg.norm(value)
            if norm == 0:
                raise ValueError("root quaternion must be nonzero")
            value = value / norm
        if self._mocap_id >= 0:
            (data.mocap_quat if rotation else data.mocap_pos)[self._mocap_id] = value
        elif self._body_id > 0:
            body = self._body_id
            joint = int(model.body_jntadr[body])
            if joint >= 0 and int(model.jnt_type[joint]) == int(
                mujoco.mjtJoint.mjJNT_FREE
            ):
                q = int(model.jnt_qposadr[joint])
                data.qpos[q + 3 : q + 7] = (
                    value if rotation else data.qpos[q + 3 : q + 7]
                )
                if not rotation:
                    data.qpos[q : q + 3] = value
            elif (
                int(model.body_jntnum[body]) == 0
                and int(model.body_parentid[body]) == 0
            ):
                (model.body_quat if rotation else model.body_pos)[body] = value
            else:
                raise NotImplementedError(
                    "root pose writes require a free, mocap, or fixed world-root body"
                )
        else:
            if (
                str(
                    getattr(self, "type", None)
                    or getattr(self, "entity_type", None)
                    or ""
                ).lower()
                == "flex"
            ):
                return
            # An MJCF scene may have multiple world roots; it has no single body pose.
            neutral = [1, 0, 0, 0] if rotation else [0, 0, 0]
            if not np.allclose(value, neutral):
                raise NotImplementedError("this entity has no single movable root body")
            return
        mujoco.mj_forward(model, data)

    def _sync_position_to_backend(self, position: List[float]) -> None:
        self._mj()._write_root_pose(position)

    def _sync_rotation_to_backend(self, rotation: List[float]) -> None:
        self._mj()._write_root_pose(rotation, rotation=True)

    def _sync_velocity_to_backend(self, velocity: List[float]) -> None:
        ent = self._mj()
        if ent._model is None or ent._data is None:
            return
        import mujoco

        if ent._body_id >= 0:
            joint = int(ent._model.body_jntadr[ent._body_id])
            if joint >= 0 and int(ent._model.jnt_type[joint]) == int(
                mujoco.mjtJoint.mjJNT_FREE
            ):
                d = int(ent._model.jnt_dofadr[joint])
                ent._data.qvel[d : d + 3] = velocity
                return
        if np.any(np.asarray(velocity) != 0):
            raise NotImplementedError("base velocity requires a free root joint")

    def update_from_backend(self) -> None:
        ent = self._mj()
        if ent is not self:
            ent.update_from_backend()
            self._position = list(ent._position)
            self._rotation = list(ent._rotation)
            return
        if self._data is None or self._model is None:
            return
        import mujoco

        try:
            if self._body_id > 0:
                body_id = self._body_id
                jnt = int(self._model.body_jntadr[body_id])
                if jnt >= 0 and int(self._model.jnt_type[jnt]) == int(
                    mujoco.mjtJoint.mjJNT_FREE
                ):
                    qadr = int(self._model.jnt_qposadr[jnt])
                    self._position = self._data.qpos[qadr : qadr + 3].tolist()
                    self._rotation = self._data.qpos[qadr + 3 : qadr + 7].tolist()
                else:
                    # Fixed, mocap, or articulated body: use xpos / xquat.
                    self._position = self._data.xpos[body_id].tolist()
                    self._rotation = self._data.xquat[body_id].tolist()
            elif self._qpos_slice is not None or self._body_ids:
                # Articulated robot root (including single-origin MJCF with body_id=0):
                # prefer link0 / panda body pose if present, else first owned body.
                found = False
                for name in ("link0", "panda_link0", "fr3_link0", "base", "world"):
                    bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
                    if bid > 0 and (not self._body_ids or bid in self._body_ids):
                        self._position = self._data.xpos[bid].tolist()
                        self._rotation = self._data.xquat[bid].tolist()
                        found = True
                        break
                if not found and self._body_ids:
                    bid = int(self._body_ids[0])
                    if 0 < bid < int(self._model.nbody):
                        self._position = self._data.xpos[bid].tolist()
                        self._rotation = self._data.xquat[bid].tolist()
        except (
            AttributeError,
            IndexError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
            mujoco.FatalError,
        ) as exc:
            logger.debug("MuJoCoEntity fallback body pose lookup skipped: %s", exc)

    def _get_links_impl(self) -> List[Dict[str, Any]]:
        ent = self._mj()
        if ent is not self:
            return ent._get_links_impl()
        if self._model is None or self._data is None:
            return []
        import mujoco

        out: List[Dict[str, Any]] = []
        for body_id in self._body_ids:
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
        ent = self._mj()
        if ent is not self:
            return ent._get_joints_impl()
        if self._model is None or self._data is None:
            return []
        import mujoco

        out: List[Dict[str, Any]] = []
        for jnt_id in self.get_joint_indices():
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
        ent = self._mj()
        if ent is not self:
            ent._joints = dict(self._joints)
            ent._sync_joints_to_backend()
            return
        if self._model is None or self._data is None or not self._joints:
            return
        import mujoco

        changed = False
        for name, val in self._joints.items():
            jnt_id = self._resolve_joint_id(str(name))
            if jnt_id < 0 or jnt_id not in self._joint_ids:
                continue
            if int(self._model.jnt_type[jnt_id]) not in (2, 3):
                continue
            qadr = int(self._model.jnt_qposadr[jnt_id])
            self._data.qpos[qadr] = float(val)
            changed = True
        if changed:
            mujoco.mj_forward(self._model, self._data)

    def get_joint_count(self) -> int:
        ent = self._mj()
        if ent is not self:
            return ent.get_joint_count()
        if self._model is None:
            return 0
        return len(self.get_joint_indices())

    def _resolve_joint_id(self, name: str) -> int:
        ent = self._mj()
        if ent is not self:
            return ent._resolve_joint_id(name)
        import mujoco

        candidates = [name]
        if not name.startswith("panda_"):
            candidates.append("panda_" + name)
        eid = str(getattr(self, "id", "") or "").strip()
        if eid:
            safe = re.sub(r"[^0-9A-Za-z_]+", "_", eid).strip("_")
            for base in list(candidates):
                if safe and not base.startswith(f"{safe}__"):
                    candidates.append(f"{safe}__{base}")
                if eid != safe and not base.startswith(f"{eid}__"):
                    candidates.append(f"{eid}__{base}")
        for cand in candidates:
            jnt_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, cand)
            if jnt_id >= 0 and (not self._joint_ids or jnt_id in self._joint_ids):
                return int(jnt_id)
        return -1

    def get_joint_indices(self, joint_names: Optional[List[str]] = None) -> List[int]:
        """Return MuJoCo joint ids (not actuator ids) for named hinge/slide joints."""
        ent = self._mj()
        if ent is not self:
            return ent.get_joint_indices(joint_names)
        if self._model is None:
            return []
        if joint_names is None:
            return [
                j for j in self._joint_ids if int(self._model.jnt_type[j]) in (2, 3)
            ]
        out: List[int] = []
        for name in joint_names:
            jnt_id = self._resolve_joint_id(str(name))
            if jnt_id < 0 or jnt_id not in self._joint_ids:
                raise ValueError(f"Joint not found in entity: {name}")
            out.append(jnt_id)
        return out

    def get_dof_positions(self, joint_indices: Optional[List[int]] = None) -> Any:
        ent = self._mj()
        if ent is not self:
            return ent.get_dof_positions(joint_indices)
        if self._data is None or self._model is None:
            return np.zeros(0, dtype=float)
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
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
            joint_indices = self.get_joint_indices(None)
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

        q, indices = self._validate_joint_values(position, joint_indices)
        for j, value in zip(indices, q):
            self._data.qpos[self._model.jnt_qposadr[j]] = value
            self._data.qvel[self._model.jnt_dofadr[j]] = 0
        mujoco.mj_forward(self._model, self._data)

    def _validate_joint_values(self, values, indices=None, *, broadcast=False):
        indices = self.get_joint_indices(None) if indices is None else list(indices)
        if indices and isinstance(indices[0], str):
            indices = self.get_joint_indices(indices)
        indices = [int(j) for j in indices]
        q = np.asarray(values, dtype=float).reshape(-1)
        if broadcast and q.size == 1:
            q = np.repeat(q, len(indices))
        if len(q) != len(indices) or not np.isfinite(q).all():
            raise ValueError(
                "joint values must be finite and match the selected joints"
            )
        if len(set(indices)) != len(indices):
            raise ValueError("duplicate joint indices")
        for j in indices:
            if j not in self._joint_ids or int(self._model.jnt_type[j]) not in (2, 3):
                raise ValueError(f"not a scalar joint of this entity: {j}")
        return q, indices
