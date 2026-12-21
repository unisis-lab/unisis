"""
Newton backend entity: wraps NewtonBackendBody; link/joint API aligned with Unisis sensors and policies.
"""

from __future__ import annotations

import os
import weakref
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Union

import numpy as np

from unisis.scene.entities.base_entity import BaseEntity
from unisis.scene.entities.mjcf_links import get_link_names_from_mjcf
from unisis.scene.entities.newton_entity_control import (  # noqa: F401
    _NEWTON_JOINT_TARGET_FORCE,
    _NEWTON_JOINT_TARGET_POSITION,
    _newton_joint_label_matches,
    _NewtonEntityControlMixin,
)


class NewtonEntity(_NewtonEntityControlMixin, BaseEntity):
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
        self._position_gains = {}
        self._force_mode = set()
        self._joint_force_limits: dict[int, float] = {}
        self._ik_state: Any = None
        self._ik_cache_key: Any = None
        self._prefill_link_names()
        if backend_entity is not None:
            backend_entity._control_mode_owner = weakref.ref(self)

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
        previous = self._backend_entity
        if previous is not None:
            previous._control_mode_owner = None
        self._ik_solver = None
        self._ik_pos_obj = None
        self._ik_rot_obj = None
        self._ik_lim_obj = None
        self._ik_work = None
        self._ik_state = None
        self._ik_cache_key = None
        self._position_gains.clear()
        self._force_mode.clear()
        self._joint_force_limits.clear()
        super().set_backend_entity(backend_entity)
        if backend_entity is not None:
            backend_entity._control_mode_owner = weakref.ref(self)
        if backend_entity is not None and hasattr(backend_entity, "idx"):
            self._idx = int(backend_entity.idx)

    def _backend_built(self) -> bool:
        be = self._backend_entity
        if be is None or getattr(be, "_scene", None) is None:
            return False
        sc = be._scene
        return bool(getattr(sc, "_built", False)) and sc.model is not None

    def _apply_kinematic_pose_if_needed(
        self,
        *,
        position: Optional[List[float]] = None,
        rotation: Optional[List[float]] = None,
    ) -> None:
        """Push Unisis pose components into Newton free-joint coords (primitives + floating URDF)."""
        be = self._backend_entity
        if (
            be is not None
            and self._backend_built()
            and int(getattr(be, "kinematic_joint_q_start", -1)) >= 0
        ):
            be.apply_kinematic_pose_from_unisis(position=position, rotation_wxyz=rotation)

    def _sync_position_to_backend(self, position: List[float]) -> None:
        self._apply_kinematic_pose_if_needed(position=position)

    def _sync_rotation_to_backend(self, rotation: List[float]) -> None:
        self._apply_kinematic_pose_if_needed(rotation=rotation)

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

    def get_link(self, link_id: Union[int, str]) -> Optional[Any]:
        links = self.get_links()
        if isinstance(link_id, int):
            for L in links:
                if L.get("index_local") == link_id:
                    return L
        else:
            key = str(link_id)
            key_short = key.split("/")[-1]
            for L in links:
                name = str(L.get("name") or "")
                if (
                    name == key
                    or name.split("/")[-1] == key
                    or name.split("/")[-1] == key_short
                ):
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

    def get_link_pose(self, link_id: Union[int, str]) -> tuple[np.ndarray, np.ndarray]:
        """Read one authored body frame, including frames retained after collapse."""
        be = self._backend_entity
        if be is None or not self._backend_built():
            return super().get_link_pose(link_id)
        if isinstance(link_id, int):
            local = link_id
            if not -1 <= local < len(be._link_names) - 1:
                raise ValueError(f"Link index {link_id!r} not found")
        else:
            key = str(link_id)
            matches = [i for i, name in enumerate(be._link_names) if name == key]
            if not matches:
                short = key.split("/")[-1]
                matches = [
                    i for i, name in enumerate(be._link_names)
                    if name.split("/")[-1] == short
                ]
            if len(matches) != 1:
                raise ValueError(f"Link {link_id!r} is missing or ambiguous")
            local = matches[0] - 1
        pos, quat = be.get_link_world_pose(local)
        return np.asarray(pos, dtype=np.float64), np.asarray(quat, dtype=np.float64)

    def _link_local_to_body_index(self, link_local: int) -> int:
        be = self._backend_entity
        if be is None or not self._backend_built() or be.body_start >= be.body_end:
            return -1
        if be._link_body_indices:
            return be._link_body_indices[link_local + 1]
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
