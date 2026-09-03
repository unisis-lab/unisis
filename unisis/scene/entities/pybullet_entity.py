"""
PyBullet entity: wraps body_id and joint state. Quaternion: Unisis [w,x,y,z] <-> PyBullet (x,y,z,w).
"""

from typing import Any, Dict, List, Optional, Union

import numpy as np

from unisis.scene.entities.base_entity import BaseEntity


def _quat_unisis_to_pb(q: List[float]) -> tuple:
    """Unisis [w,x,y,z] -> PyBullet (x,y,z,w)."""
    if len(q) < 4:
        return (0.0, 0.0, 0.0, 1.0)
    return (float(q[1]), float(q[2]), float(q[3]), float(q[0]))


def _quat_pb_to_unisis(q: tuple) -> List[float]:
    """PyBullet (x,y,z,w) -> Unisis [w,x,y,z]."""
    if len(q) < 4:
        return [1.0, 0.0, 0.0, 0.0]
    return [float(q[3]), float(q[0]), float(q[1]), float(q[2])]


class PyBulletEntity(BaseEntity):
    """PyBullet backend entity; bound to body_id and client after scene build."""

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
        self._body_id: Optional[int] = None
        self._client_id: Optional[int] = None
        self._is_robot: bool = False
        self._joint_indices: List[int] = []  # controllable joint indices
        self._joint_names: List[str] = []
        self._link_names: List[str] = []
        self._link_indices: List[int] = []  # link index per joint (child link)
        self._all_link_names: List[str] = []
        self._all_link_indices: List[int] = []
        self._link_name_to_index: Dict[str, int] = {}
        self._joint_kp: Optional[np.ndarray] = None
        self._joint_kv: Optional[np.ndarray] = None
        self._joint_lower_limits = np.zeros(0, dtype=np.float64)
        self._joint_upper_limits = np.zeros(0, dtype=np.float64)
        self._joint_ranges = np.zeros(0, dtype=np.float64)
        self._joint_max_forces = np.zeros(0, dtype=np.float64)
        self._joint_max_velocities = np.zeros(0, dtype=np.float64)
        self._joint_index_to_slot: Dict[int, int] = {}
        self._base_link_name: str = "base"

    def set_expected_links_from_mjcf(self, mjcf_path: str) -> None:
        """Pre-fill link names from MJCF so get_links()/get_link() work before build_scene (e.g. add_entity_sensor)."""
        try:
            from unisis.engine.mjcf_to_urdf import get_link_names_from_mjcf

            base_name, link_names = get_link_names_from_mjcf(mjcf_path)
            if not link_names:
                return
            self._base_link_name = base_name
            self._all_link_names = list(link_names)
            self._all_link_indices = list(range(len(link_names)))
            self._link_name_to_index = {name: i for i, name in enumerate(link_names)}
            self._link_indices = list(range(len(link_names)))
            self._joint_indices = list(range(len(link_names)))
            self._link_names = list(link_names)
        except Exception:
            pass

    def _set_body_id(
        self,
        body_id: int,
        client_id: int,
        is_robot: bool = False,
    ) -> None:
        self._body_id = body_id
        self._client_id = client_id
        self._is_robot = is_robot
        if is_robot:
            import pybullet as p

            n = p.getNumJoints(body_id, physicsClientId=client_id)
            self._joint_indices = []
            self._joint_names = []
            self._link_names = []
            self._link_indices = []
            self._all_link_names = []
            self._all_link_indices = []
            self._link_name_to_index = {}
            lower_limits = []
            upper_limits = []
            joint_ranges = []
            max_forces = []
            max_velocities = []
            for j in range(n):
                info = p.getJointInfo(body_id, j, physicsClientId=client_id)
                jtype = info[2]
                link_name = (
                    info[12].decode("utf-8")
                    if isinstance(info[12], bytes)
                    else str(info[12])
                )
                self._all_link_names.append(link_name)
                self._all_link_indices.append(j)
                self._link_name_to_index[link_name] = j
                if jtype != p.JOINT_FIXED:
                    self._joint_indices.append(j)
                    self._joint_names.append(
                        info[1].decode("utf-8")
                        if isinstance(info[1], bytes)
                        else str(info[1])
                    )
                    self._link_names.append(link_name)
                    # In PyBullet, getLinkState(bodyId, linkIndex) uses joint index as link index
                    self._link_indices.append(j)
                    lower = float(info[8])
                    upper = float(info[9])
                    if upper < lower:
                        lower = -2.0 * np.pi
                        upper = 2.0 * np.pi
                    lower_limits.append(lower)
                    upper_limits.append(upper)
                    joint_ranges.append(max(upper - lower, 1e-3))
                    max_forces.append(
                        float(info[10]) if float(info[10]) > 0.0 else 200.0
                    )
                    max_velocities.append(
                        float(info[11]) if float(info[11]) > 0.0 else 10.0
                    )
            self._joint_lower_limits = np.asarray(lower_limits, dtype=np.float64)
            self._joint_upper_limits = np.asarray(upper_limits, dtype=np.float64)
            self._joint_ranges = np.asarray(joint_ranges, dtype=np.float64)
            self._joint_max_forces = np.asarray(max_forces, dtype=np.float64)
            self._joint_max_velocities = np.asarray(max_velocities, dtype=np.float64)
            self._joint_index_to_slot = {
                jidx: slot for slot, jidx in enumerate(self._joint_indices)
            }
            # Root link name from URDF (policy often expects "pelvis" for humanoids)
            try:
                body_info = p.getBodyInfo(body_id, physicsClientId=client_id)
                if body_info and len(body_info) > 0 and body_info[0] is not None:
                    name = body_info[0]
                    self._base_link_name = (
                        name.decode("utf-8") if isinstance(name, bytes) else str(name)
                    )
            except Exception:
                pass

    def _set_idx(self, idx: int) -> None:
        self._idx = idx

    def _robot_entity(self) -> "PyBulletEntity":
        """Return the entity that actually has body_id or expected link names (self or backend_entity). Used when this instance is the Unisis wrapper."""
        if self._body_id is not None:
            return self
        if self._backend_entity is not None and isinstance(
            self._backend_entity, PyBulletEntity
        ):
            if self._backend_entity._body_id is not None:
                return self._backend_entity
            if getattr(self._backend_entity, "_all_link_names", None):
                return self._backend_entity
        return self

    @property
    def idx(self) -> int:
        return self._idx if self._idx is not None else -1

    def get_backend_index(self) -> Optional[int]:
        return self._robot_entity()._idx

    def _sync_position_to_backend(self, position: List[float]) -> None:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            return
        import pybullet as p

        _, orn = p.getBasePositionAndOrientation(
            be._body_id,
            physicsClientId=be._client_id,
        )
        p.resetBasePositionAndOrientation(
            be._body_id,
            position[:3],
            orn,
            physicsClientId=be._client_id,
        )

    def _sync_rotation_to_backend(self, rotation: List[float]) -> None:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            return
        import pybullet as p

        pos, _ = p.getBasePositionAndOrientation(
            be._body_id,
            physicsClientId=be._client_id,
        )
        orn_pb = _quat_unisis_to_pb(rotation)
        p.resetBasePositionAndOrientation(
            be._body_id,
            pos,
            orn_pb,
            physicsClientId=be._client_id,
        )

    def _sync_velocity_to_backend(self, velocity: List[float]) -> None:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            return
        import pybullet as p

        _, ang_vel = p.getBaseVelocity(
            be._body_id,
            physicsClientId=be._client_id,
        )
        p.resetBaseVelocity(
            be._body_id,
            linearVelocity=velocity[:3],
            angularVelocity=ang_vel,
            physicsClientId=be._client_id,
        )

    def update_from_backend(self) -> None:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            return
        import pybullet as p

        try:
            pos, orn = p.getBasePositionAndOrientation(
                be._body_id,
                physicsClientId=be._client_id,
            )
            self._position = list(pos[:3])
            self._rotation = _quat_pb_to_unisis(orn)
            lin_vel, ang_vel = p.getBaseVelocity(
                be._body_id,
                physicsClientId=be._client_id,
            )
            self._velocity = list(lin_vel[:3])
        except Exception:
            pass
        be._update_joints_from_backend()
        be._update_links_from_backend()

    def _update_joints_from_backend(self) -> None:
        if not self._is_robot or self._body_id is None or self._client_id is None:
            return
        import pybullet as p

        for j, jidx in enumerate(self._joint_indices):
            state = p.getJointState(
                self._body_id,
                jidx,
                physicsClientId=self._client_id,
            )
            name = (
                self._joint_names[j] if j < len(self._joint_names) else f"joint_{jidx}"
            )
            if name not in self._joints:
                self._joints[name] = {}
            self._joints[name]["position"] = float(state[0])
            self._joints[name]["velocity"] = float(state[1])

    def _update_links_from_backend(self) -> None:
        if self._body_id is None or self._client_id is None:
            return
        import pybullet as p

        # Base link
        pos, orn = p.getBasePositionAndOrientation(
            self._body_id,
            physicsClientId=self._client_id,
        )
        if -1 not in self._links:
            self._links[-1] = {}
        self._links[-1]["position"] = list(pos[:3])
        self._links[-1]["rotation"] = _quat_pb_to_unisis(orn)
        lin_vel, ang_vel = p.getBaseVelocity(
            self._body_id,
            physicsClientId=self._client_id,
        )
        self._links[-1]["velocity"] = list(lin_vel[:3]) + list(ang_vel[:3])
        if self._is_robot:
            for j, jidx in enumerate(self._joint_indices):
                link_idx = (
                    self._link_indices[j] if j < len(self._link_indices) else jidx
                )
                try:
                    state = p.getLinkState(
                        self._body_id,
                        jidx,
                        computeLinkVelocity=1,
                        computeForwardKinematics=1,
                        physicsClientId=self._client_id,
                    )
                    if link_idx not in self._links:
                        self._links[link_idx] = {}
                    self._links[link_idx]["position"] = list(state[0][:3])
                    self._links[link_idx]["rotation"] = _quat_pb_to_unisis(state[1])
                    self._links[link_idx]["velocity"] = list(state[6][:3]) + list(
                        state[7][:3]
                    )
                except Exception:
                    pass

    def _get_links_impl(self) -> List[Dict[str, Any]]:
        be = self._robot_entity()
        if be is not self:
            return be._get_links_impl()
        out = []
        if be._body_id is None or be._client_id is None:
            if getattr(be, "_all_link_names", None):
                base_name = getattr(be, "_base_link_name", "base") or "base"
                out.append(
                    {
                        "index_local": -1,
                        "name": base_name,
                        "position": [0.0, 0.0, 0.0],
                        "rotation": [1.0, 0.0, 0.0, 0.0],
                        "velocity": [0.0] * 6,
                    }
                )
                for i, name in enumerate(be._all_link_names):
                    out.append(
                        {
                            "index_local": i,
                            "name": name,
                            "position": [0.0, 0.0, 0.0],
                            "rotation": [1.0, 0.0, 0.0, 0.0],
                            "velocity": [0.0] * 6,
                        }
                    )
            return out
        import pybullet as p

        # Base (root) link: position, rotation, velocity for policy obs (e.g. pelvis)
        pos, orn = p.getBasePositionAndOrientation(
            be._body_id,
            physicsClientId=be._client_id,
        )
        lin_vel, ang_vel = p.getBaseVelocity(
            be._body_id,
            physicsClientId=be._client_id,
        )
        base_name = getattr(be, "_base_link_name", "base") or "base"
        out.append(
            {
                "index_local": -1,
                "name": base_name,
                "position": list(pos[:3]),
                "rotation": _quat_pb_to_unisis(orn),
                "velocity": list(lin_vel[:3]) + list(ang_vel[:3]),
            }
        )
        if be._is_robot:
            for j, jidx in enumerate(be._joint_indices):
                link_idx = be._link_indices[j] if j < len(be._link_indices) else jidx
                name = (
                    be._link_names[j] if j < len(be._link_names) else f"link_{link_idx}"
                )
                try:
                    state = p.getLinkState(
                        be._body_id,
                        jidx,
                        computeLinkVelocity=1,
                        computeForwardKinematics=1,
                        physicsClientId=be._client_id,
                    )
                    out.append(
                        {
                            "index_local": link_idx,
                            "name": name,
                            "position": list(state[0][:3]),
                            "rotation": _quat_pb_to_unisis(state[1]),
                        }
                    )
                except Exception:
                    out.append(
                        {
                            "index_local": link_idx,
                            "name": name,
                        }
                    )
        return out

    def _get_joints_impl(self) -> List[Dict[str, Any]]:
        be = self._robot_entity()
        if be is not self:
            return be._get_joints_impl()
        out = []
        if not be._is_robot:
            return out
        for j, jidx in enumerate(be._joint_indices):
            name = be._joint_names[j] if j < len(be._joint_names) else f"joint_{jidx}"
            info = {}
            if name in be._joints:
                info["position"] = be._joints[name].get("position", 0.0)
                info["velocity"] = be._joints[name].get("velocity", 0.0)
            else:
                info["position"] = 0.0
                info["velocity"] = 0.0
            out.append(
                {
                    "name": name,
                    "dof_index": jidx,
                    "index_local": j,
                    **info,
                }
            )
        return out

    def _sync_links_to_backend(self) -> None:
        # PyBullet does not support setting individual link pose easily; base is synced via position/rotation
        pass

    def _sync_joints_to_backend(self) -> None:
        # Joint targets are applied in control_joint_positions / set_joint_positions
        pass

    def get_joint_count(self) -> int:
        return len(self._robot_entity()._joint_indices)

    def get_joint_names(self) -> List[str]:
        return list(self._robot_entity()._joint_names)

    def get_joint_indices(self, joint_names: Optional[List[str]] = None) -> List[int]:
        be = self._robot_entity()
        if joint_names is None:
            return list(be._joint_indices)
        out = []
        for name in joint_names:
            try:
                i = be._joint_names.index(name)
                out.append(be._joint_indices[i])
            except ValueError:
                pass
        return out

    def get_dof_positions(
        self, joint_indices: Optional[List[int]] = None
    ) -> np.ndarray:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            return np.array([], dtype=np.float64)
        import pybullet as p

        indices = joint_indices if joint_indices is not None else be._joint_indices
        vals = []
        for jidx in indices:
            state = p.getJointState(
                be._body_id,
                jidx,
                physicsClientId=be._client_id,
            )
            vals.append(float(state[0]))
        return np.array(vals, dtype=np.float64)

    def get_dof_velocities(
        self, joint_indices: Optional[List[int]] = None
    ) -> np.ndarray:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            return np.array([], dtype=np.float64)
        import pybullet as p

        indices = joint_indices if joint_indices is not None else be._joint_indices
        vals = []
        for jidx in indices:
            state = p.getJointState(
                be._body_id,
                jidx,
                physicsClientId=be._client_id,
            )
            vals.append(float(state[1]))
        return np.array(vals, dtype=np.float64)

    def set_dofs_position(
        self,
        position: Union[List[float], np.ndarray],
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            return
        import pybullet as p

        pos = np.asarray(position).flatten()
        indices = joint_indices if joint_indices is not None else be._joint_indices
        for i, jidx in enumerate(indices):
            if i >= len(pos):
                break
            p.resetJointState(
                be._body_id,
                jidx,
                float(pos[i]),
                0.0,
                physicsClientId=be._client_id,
            )

    def set_joint_gains(
        self,
        kp: Union[float, List[float]],
        kv: Union[float, List[float]],
        joint_indices_or_names: Optional[Union[List[int], List[str]]] = None,
    ) -> None:
        be = self._robot_entity()
        kp_arr = np.asarray(kp).flatten()
        kv_arr = np.asarray(kv).flatten()
        n = len(be._joint_indices)
        indices = joint_indices_or_names
        if indices is None:
            target_slots = list(range(n))
        else:
            if isinstance(indices, (str, int)):
                indices = [indices]
            target_slots = []
            for item in indices:
                jidx = item
                if isinstance(item, str):
                    try:
                        jidx = be._joint_names.index(item)
                        jidx = be._joint_indices[jidx]
                    except ValueError:
                        continue
                slot = be._joint_index_to_slot.get(int(jidx))
                if slot is not None:
                    target_slots.append(slot)
        if len(kp_arr) == 1:
            kp_arr = np.full(len(target_slots), float(kp_arr[0]))
        if len(kv_arr) == 1:
            kv_arr = np.full(len(target_slots), float(kv_arr[0]))
        # PyBullet POSITION_CONTROL uses normalized gains; convert from larger Genesis-style gains.
        if be._joint_kp is None or len(be._joint_kp) != n:
            be._joint_kp = np.full(n, 0.12, dtype=np.float64)
        if be._joint_kv is None or len(be._joint_kv) != n:
            be._joint_kv = np.full(n, 0.3, dtype=np.float64)
        for i, slot in enumerate(target_slots):
            if i < len(kp_arr):
                be._joint_kp[slot] = np.clip(kp_arr[i] / 5000.0, 0.01, 1.0)
            if i < len(kv_arr):
                be._joint_kv[slot] = np.clip(kv_arr[i] / 500.0, 0.01, 1.0)

    def set_joint_force_range(
        self,
        lower: Union[float, List[float]],
        upper: Union[float, List[float]],
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            return
        lo = np.asarray(lower).flatten()
        hi = np.asarray(upper).flatten()
        indices = joint_indices if joint_indices is not None else be._joint_indices
        for i, jidx in enumerate(indices):
            slot = be._joint_index_to_slot.get(jidx)
            if slot is None:
                continue
            lo_i = float(lo[i]) if i < len(lo) else float(lo[0])
            hi_i = float(hi[i]) if i < len(hi) else float(hi[0])
            be._joint_max_forces[slot] = max(abs(lo_i), abs(hi_i), 1e-3)

    def control_joint_positions(
        self,
        q: Union[List[float], np.ndarray],
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            return
        import pybullet as p

        q = np.asarray(q).flatten()
        indices = joint_indices if joint_indices is not None else be._joint_indices
        kp = be._joint_kp
        kv = be._joint_kv
        if kp is None or len(kp) == 0:
            kp = np.ones(len(be._joint_indices), dtype=np.float64) * 0.12
        if kv is None or len(kv) == 0:
            kv = np.ones(len(be._joint_indices), dtype=np.float64) * 0.3

        target_positions = []
        position_gains = []
        velocity_gains = []
        forces = []
        active_indices = []

        for i, jidx in enumerate(indices):
            if i >= len(q):
                break
            slot = be._joint_index_to_slot.get(jidx)
            if slot is None:
                continue
            active_indices.append(jidx)
            target_positions.append(float(q[i]))
            position_gains.append(float(np.clip(kp[slot], 0.01, 1.0)))
            velocity_gains.append(float(np.clip(kv[slot], 0.01, 1.0)))
            forces.append(float(max(be._joint_max_forces[slot], 1e-3)))

        if not active_indices:
            return

        p.setJointMotorControlArray(
            be._body_id,
            active_indices,
            p.POSITION_CONTROL,
            targetPositions=target_positions,
            targetVelocities=[0.0] * len(active_indices),
            positionGains=position_gains,
            velocityGains=velocity_gains,
            forces=forces,
            physicsClientId=be._client_id,
        )

    def control_joint_forces(
        self,
        f: Union[List[float], np.ndarray],
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            return
        import pybullet as p

        fv = np.asarray(f, dtype=np.float64).flatten()
        indices = joint_indices if joint_indices is not None else be._joint_indices

        active_indices = []
        forces = []
        for i, jidx in enumerate(indices):
            if i >= len(fv):
                break
            slot = be._joint_index_to_slot.get(jidx)
            if slot is None:
                continue
            active_indices.append(jidx)
            # Clip to configured joint force range if available.
            max_f = float(max(be._joint_max_forces[slot], 1e-3))
            forces.append(float(np.clip(fv[i], -max_f, max_f)))

        if not active_indices:
            return

        p.setJointMotorControlArray(
            be._body_id,
            active_indices,
            p.TORQUE_CONTROL,
            forces=forces,
            physicsClientId=be._client_id,
        )

    def set_joint_positions(
        self,
        q: Any,
        joint_indices: Optional[List[int]] = None,
        joint_names: Optional[List[str]] = None,
    ) -> None:
        if joint_names is not None:
            joint_indices = self.get_joint_indices(joint_names)
        self.set_dofs_position(q, joint_indices)

    def get_orientation_quat(self) -> np.ndarray:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        import pybullet as p

        _, orn = p.getBasePositionAndOrientation(
            be._body_id,
            physicsClientId=be._client_id,
        )
        return np.array(_quat_pb_to_unisis(orn), dtype=np.float32)

    def get_angular_velocity_world(self) -> np.ndarray:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            return np.zeros(3, dtype=np.float32)
        import pybullet as p

        _, ang_vel = p.getBaseVelocity(
            be._body_id,
            physicsClientId=be._client_id,
        )
        return np.array(ang_vel[:3], dtype=np.float32)

    # Common root link names so policy (e.g. G1 "pelvis") always gets base state
    _ROOT_LINK_ALIASES = ("pelvis", "base", "trunk", "torso", "root")

    def get_link(self, link_name: str) -> Optional[Dict[str, Any]]:
        links = self._get_links_impl()
        for link in links:
            if link.get("name") == link_name:
                return link
        be = self._robot_entity()
        link_idx = be._link_name_to_index.get(link_name)
        if (
            link_idx is not None
            and be._body_id is not None
            and be._client_id is not None
        ):
            import pybullet as p

            try:
                state = p.getLinkState(
                    be._body_id,
                    link_idx,
                    computeLinkVelocity=1,
                    computeForwardKinematics=1,
                    physicsClientId=be._client_id,
                )
                return {
                    "index_local": link_idx,
                    "name": link_name,
                    "position": list(state[0][:3]),
                    "rotation": _quat_pb_to_unisis(state[1]),
                    "velocity": list(state[6][:3]) + list(state[7][:3]),
                }
            except Exception:
                pass
        # Policy often asks for "pelvis" but URDF root may be stored under another name
        if link_name in self._ROOT_LINK_ALIASES:
            for link in links:
                if link.get("index_local") == -1:
                    return link
        return None

    def get_link_orientation_quat(self, link_name: str) -> np.ndarray:
        link = self.get_link(link_name)
        if link is None or "rotation" not in link:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.array(link["rotation"], dtype=np.float32)

    def get_link_angular_velocity(self, link_name: str) -> np.ndarray:
        link = self.get_link(link_name)
        if link is None or "velocity" not in link or len(link["velocity"]) < 6:
            return np.zeros(3, dtype=np.float32)
        return np.array(link["velocity"][3:6], dtype=np.float32)

    def zero_all_dofs_velocity(self, **kwargs: Any) -> None:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None or not be._is_robot:
            return
        import pybullet as p

        for jidx in be._joint_indices:
            state = p.getJointState(
                be._body_id,
                jidx,
                physicsClientId=be._client_id,
            )
            p.resetJointState(
                be._body_id,
                jidx,
                state[0],
                0.0,
                physicsClientId=be._client_id,
            )

    def inverse_kinematics(
        self,
        target_pos: List[float],
        ee_link_name: str,
        target_quat: Optional[List[float]] = None,
        **kwargs: Any,
    ) -> tuple:
        be = self._robot_entity()
        if be._body_id is None or be._client_id is None:
            raise NotImplementedError(
                "inverse_kinematics not implemented for PyBullet entity"
            )
        import pybullet as p

        return_error = bool(kwargs.get("return_error", False))

        ee_idx = be._link_name_to_index.get(ee_link_name, -1)
        if ee_idx < 0:
            raise ValueError(f"Link '{ee_link_name}' not found")
        max_iters = int(kwargs.get("maxIterations", 200))
        residual = float(kwargs.get("residualThreshold", 1e-4))
        init_qpos = kwargs.get("init_qpos")

        if target_quat is None:
            try:
                ee_state = p.getLinkState(
                    be._body_id,
                    ee_idx,
                    computeForwardKinematics=1,
                    physicsClientId=be._client_id,
                )
                target_quat = _quat_pb_to_unisis(ee_state[1])
            except Exception:
                target_quat = None

        if init_qpos is None:
            rest_poses = self.get_dof_positions(be._joint_indices)
        else:
            rest_poses = np.asarray(init_qpos, dtype=np.float64).flatten()
        if rest_poses.size < len(be._joint_indices):
            current = self.get_dof_positions(be._joint_indices)
            padded = np.asarray(current, dtype=np.float64).flatten()
            padded[: rest_poses.size] = rest_poses
            rest_poses = padded
        else:
            rest_poses = rest_poses[: len(be._joint_indices)]

        ik_kwargs: Dict[str, Any] = {
            "bodyUniqueId": be._body_id,
            "endEffectorLinkIndex": ee_idx,
            "targetPosition": target_pos[:3],
            "lowerLimits": be._joint_lower_limits.tolist(),
            "upperLimits": be._joint_upper_limits.tolist(),
            "jointRanges": be._joint_ranges.tolist(),
            "restPoses": rest_poses.tolist(),
            "maxNumIterations": max_iters,
            "residualThreshold": residual,
            "physicsClientId": be._client_id,
        }
        if target_quat is not None:
            ik_kwargs["targetOrientation"] = _quat_unisis_to_pb(target_quat)

        q = p.calculateInverseKinematics(**ik_kwargs)
        q_arr = np.asarray(q, dtype=np.float64).flatten()
        if len(q_arr) >= len(be._joint_indices):
            q_arr = q_arr[: len(be._joint_indices)]
        if return_error:
            return (q_arr, 0.0)
        return (q_arr,)
