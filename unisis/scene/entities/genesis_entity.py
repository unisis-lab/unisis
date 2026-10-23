"""
Genesis Entity implementation
Encapsulates entity objects in Genesis backend simulation scenes
"""

import copy
from typing import Any, Dict, List, Optional

from unisis.scene.entities.base_entity import BaseEntity


class GenesisEntity(BaseEntity):
    """Genesis Entity implementation, represents entity objects in Genesis backend simulation scenes"""

    USE_BACKEND_ENTITY_DICT_SYNC = False
    USE_SET_POS_FUNCTION = False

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
        from genesis.engine.entities import RigidEntity

        self._backend_entity: RigidEntity = backend_entity
        self._qpos = None
        self._qvel = None
        self._backend_entity_dict_cache: Optional[Dict[str, Any]] = None
        # Lazy name->DOF index map (Unisis layer). dof_start preferred so control/state match training.
        self._joint_name_to_index: Optional[Dict[str, int]] = None

    def sync_to_backend(self) -> None:
        """
        Sync entity state to backend.
        When USE_BACKEND_ENTITY_DICT_SYNC is enabled, copy backend entity __dict__ instead.
        """
        if self.USE_BACKEND_ENTITY_DICT_SYNC:
            if self._backend_entity is None or not hasattr(
                self._backend_entity, "__dict__"
            ):
                return
            if self._backend_entity_dict_cache is None:
                # Fallback to default behavior if no cached state exists.
                super().sync_to_backend()
                return
            try:
                # Only update attributes that exist in cache, don't clear the entire dict
                # This preserves internal references like renderer nodes, UIDs, etc.
                for key, value in self._backend_entity_dict_cache.items():
                    if self._should_exclude_key(key):
                        continue
                    try:
                        # Deep copy the value before setting to avoid reference issues
                        copied_value = copy.deepcopy(value)
                        setattr(self._backend_entity, key, copied_value)
                    except (AttributeError, TypeError, ValueError, RuntimeError):
                        # Skip attributes that can't be set or copied (read-only, etc.)
                        try:
                            # Try shallow copy as fallback
                            setattr(self._backend_entity, key, copy.copy(value))
                        except (AttributeError, TypeError, ValueError, RuntimeError):
                            pass
            except Exception as e:
                print(f"Warning: Failed to sync backend entity dict: {e}")
            return

        super().sync_to_backend()

    def _get_excluded_dict_keys(self) -> set:
        """
        Get keys that should be excluded when syncing __dict__.
        These are typically internal references that shouldn't be copied.
        """
        excluded = {
            # Renderer-related attributes
            "_vis_node",
            "_vis_nodes",
            "vis_node",
            "vis_nodes",
            "_rasterizer",
            "rasterizer",
            "_renderer",
            "renderer",
            # UID and internal references
            "uid",
            "_uid",
            # Scene and context references
            "_scene",
            "scene",
            "_context",
            "context",
            # Solver and simulator references (contain references to Scene/Visualizer)
            "_solver",
            "solver",
            "_sim",
            "sim",
            # Links and joints (contain references to Scene objects)
            "_links",
            "links",
            "_joints",
            "joints",
            "_equalities",
            "equalities",
            # Geometry references (may contain Scene references)
            "_geoms",
            "geoms",
            "_vgeoms",
            "vgeoms",
            # Material and morph references (may contain Scene references)
            "_material",
            "material",
            "_morph",
            "morph",
            "_surface",
            "surface",
            # Other internal attributes that might cause issues
            "__weakref__",
            "__dict__",
            "__class__",
            "__module__",
            "__doc__",
        }
        return excluded

    def _should_exclude_key(self, key: str) -> bool:
        """
        Check if a key should be excluded from dict sync.
        This provides additional filtering beyond the base excluded set.
        Note: _links, links, _joints, joints are already excluded in _get_excluded_dict_keys().
        We don't exclude all _link/link_/_joint/joint_ prefixes here to allow saving
        configuration attributes like link_start.
        """
        if key in self._get_excluded_dict_keys():
            return True
        # Exclude keys that start with certain prefixes
        exclude_prefixes = (
            "_vis",
            "vis_",
            "_renderer",
            "renderer_",
            "_rasterizer",
            "rasterizer_",
            "_solver",
            "solver_",
            "_sim",
            "sim_",
            "_geom",
            "geom_",
            "_material",
            "material_",
            "_morph",
            "morph_",
            "_surface",
            "surface_",
        )
        if any(key.startswith(prefix) for prefix in exclude_prefixes):
            return True
        return False

    def _sync_position_to_backend(self, position: List[float]) -> None:
        """
        Sync position to Genesis backend entity

        Args:
            position: Position [x, y, z]
        """
        if self._backend_entity is not None and hasattr(
            self._backend_entity, "set_pos"
        ):
            try:
                self._backend_entity.set_pos(position)
            except Exception as e:
                # Only log warning if setting fails, don't raise exception
                print(f"Warning: Failed to set position on backend entity: {e}")

    def _sync_rotation_to_backend(self, rotation: List[float]) -> None:
        """
        Sync rotation to Genesis backend entity

        Args:
            rotation: Rotation (quaternion) [w, x, y, z] in asset / YAML frame
        """
        if self._backend_entity is not None and hasattr(
            self._backend_entity, "set_quat"
        ):
            try:
                be = self._backend_entity
                # n_qs==7: single free-floating rigid body (3 pos + 4 quat in qpos).
                # Skip URDF/robots/fixed bodies where init_qpos is not [pos, quat].
                n_qs = int(getattr(be, "n_qs", 0) or 0)
                init_qpos = getattr(be, "init_qpos", None)
                morph = getattr(be, "morph", None)
                if (
                    n_qs == 7
                    and init_qpos is not None
                    and len(init_qpos) == 7
                    and morph is not None
                ):
                    import numpy as np
                    from genesis.utils import geom as gu

                    q_asset = np.asarray(rotation, dtype=np.float64).reshape(4)
                    q_morph = np.asarray(
                        getattr(morph, "quat", None) or (1.0, 0.0, 0.0, 0.0),
                        dtype=np.float64,
                    ).reshape(4)
                    q_align = np.asarray(init_qpos[3:7], dtype=np.float64).reshape(4)
                    # Absolute link quat: q_link = q_asset * inv(q_morph) * q_align
                    q_tmp = gu.transform_quat_by_quat(gu.inv_quat(q_morph), q_asset)
                    q_link = gu.transform_quat_by_quat(q_align, q_tmp)
                    be.set_quat(
                        [float(v) for v in np.asarray(q_link).reshape(4)],
                        relative=False,
                    )
                else:
                    be.set_quat(rotation, relative=False)
            except Exception as e:
                # Only log warning if setting fails, don't raise exception
                print(f"Warning: Failed to set rotation on backend entity: {e}")

    def _sync_velocity_to_backend(self, velocity: List[float]) -> None:
        """
        Sync velocity to Genesis backend entity

        Args:
            velocity: Velocity [vx, vy, vz]
        """
        if self._backend_entity is None:
            return

        be = self._backend_entity
        if hasattr(be, "set_dofs_velocity") and hasattr(be, "n_dofs"):
            # Free-joint rigid bodies expose 6 velocity dofs (3 linear + 3 angular).
            if hasattr(be, "joints"):
                import numpy as np

                for joint in be.joints:
                    n_joint_dofs = int(getattr(joint, "n_dofs", 0) or 0)
                    dofs_idx = getattr(joint, "dofs_idx_local", None)
                    if n_joint_dofs != 6 or not dofs_idx or len(dofs_idx) != 6:
                        continue
                    vel6 = np.asarray(
                        list(velocity[:3]) + [0.0, 0.0, 0.0], dtype=np.float64
                    )
                    try:
                        be.set_dofs_velocity(vel6, dofs_idx_local=list(dofs_idx))
                        return
                    except Exception as e:
                        print(f"Warning: Failed to set free-joint velocity: {e}")
            if be.n_dofs >= 3:
                try:
                    be.set_dofs_velocity(velocity, dofs_idx_local=[0, 1, 2])
                except Exception as e:
                    print(f"Warning: Failed to set velocity on backend entity: {e}")
        elif hasattr(be, "set_velocity"):
            try:
                be.set_velocity(velocity)
            except Exception as e:
                print(f"Warning: Failed to set velocity on backend entity: {e}")

    def update_from_backend(self) -> None:
        """
        Update position, rotation, velocity, links and joints information from Genesis backend entity
        If the underlying entity supports getting this information, sync and update
        """
        if self._backend_entity is None:
            return

        if self.USE_BACKEND_ENTITY_DICT_SYNC and hasattr(
            self._backend_entity, "__dict__"
        ):
            try:
                # Copy dict but exclude internal references that shouldn't be copied
                self._backend_entity_dict_cache = {}
                for k, v in self._backend_entity.__dict__.items():
                    if self._should_exclude_key(k):
                        continue
                    try:
                        # Try to deep copy the value, skip if it fails
                        self._backend_entity_dict_cache[k] = copy.deepcopy(v)
                    except (TypeError, AttributeError, ValueError, RuntimeError):
                        # Skip attributes that can't be deep copied (e.g., tensor, weakref, etc.)
                        # Try shallow copy as fallback
                        try:
                            self._backend_entity_dict_cache[k] = copy.copy(v)
                        except (TypeError, AttributeError, ValueError, RuntimeError):
                            # Skip if both deep and shallow copy fail
                            pass
            except Exception as e:
                print(f"Warning: Failed to copy backend entity dict: {e}")
            return

        try:
            # Try to get position
            if hasattr(self._backend_entity, "get_pos"):
                pos = self._backend_entity.get_pos()
                # Handle tensor format
                if hasattr(pos, "cpu"):
                    pos = pos.cpu()
                if hasattr(pos, "numpy"):
                    pos = pos.numpy()
                if hasattr(pos, "flatten"):
                    pos = pos.flatten()
                if len(pos) >= 3:
                    self._position = pos[:3].tolist()

            # Try to get rotation
            if hasattr(self._backend_entity, "get_quat"):
                quat = self._backend_entity.get_quat()
                # Handle tensor format
                if hasattr(quat, "cpu"):
                    quat = quat.cpu()
                if hasattr(quat, "numpy"):
                    quat = quat.numpy()
                if hasattr(quat, "flatten"):
                    quat = quat.flatten()
                if len(quat) >= 4:
                    self._rotation = quat[:4].tolist()

            # Try to get velocity
            if hasattr(self._backend_entity, "get_vel"):
                vel = self._backend_entity.get_vel()
                # Handle tensor format
                if hasattr(vel, "cpu"):
                    vel = vel.cpu()
                if hasattr(vel, "numpy"):
                    vel = vel.numpy()
                if hasattr(vel, "flatten"):
                    vel = vel.flatten()
                if len(vel) >= 3:
                    self._velocity = vel[:3].tolist()

            # Update links and joints
            self._update_links_from_backend()
            self._update_joints_from_backend()
            self._rotation_authoritative = True
        except Exception as e:
            # Only log warning if update fails
            print(f"Warning: Failed to update from backend entity: {e}")

    def _get_links_impl(self) -> List[Dict[str, Any]]:
        """
        Get all link information (combine static config from backend with dynamic state)

        Returns:
            List[Dict]: Link information list
        """
        if self._backend_entity is None or not hasattr(self._backend_entity, "links"):
            return []

        links_info = []
        for link in self._backend_entity.links:
            # Get local index (Genesis uses idx_local property)
            idx_local = link.idx_local if hasattr(link, "idx_local") else None
            if idx_local is None:
                # Fallback: calculate from idx and link_start
                if hasattr(link, "idx") and hasattr(self._backend_entity, "link_start"):
                    idx_local = link.idx - self._backend_entity.link_start
                else:
                    continue  # Skip if we can't determine local index

            link_info: Dict[str, Any] = {
                "index_local": idx_local,
                "index_global": link.idx if hasattr(link, "idx") else None,
                "name": link.name if hasattr(link, "name") else f"link_{idx_local}",
            }

            # Get parent link index if available
            if hasattr(link, "parent_idx"):
                parent_idx_global = link.parent_idx
                if parent_idx_global >= 0 and hasattr(
                    self._backend_entity, "link_start"
                ):
                    parent_idx_local = (
                        parent_idx_global - self._backend_entity.link_start
                    )
                    if parent_idx_local >= 0:
                        link_info["parent_link"] = parent_idx_local

            # Get dynamic state from self._links if available
            if idx_local in self._links:
                link_state = self._links[idx_local]
                if "position" in link_state:
                    link_info["position"] = link_state["position"]
                if "rotation" in link_state:
                    link_info["rotation"] = link_state["rotation"]
                if "velocity" in link_state:
                    link_info["velocity"] = link_state["velocity"]
                if "force" in link_state:
                    link_info["force"] = link_state["force"]
                if "torque" in link_state:
                    link_info["torque"] = link_state["torque"]

            # Try to get link position and rotation from backend (if not in cache)
            if "position" not in link_info and hasattr(link, "get_pos"):
                try:
                    pos = link.get_pos()
                    # Handle tensor format
                    if hasattr(pos, "cpu"):
                        pos = pos.cpu()
                    if hasattr(pos, "numpy"):
                        pos = pos.numpy()
                    if hasattr(pos, "flatten"):
                        pos = pos.flatten()
                    # Handle batch dimension
                    if len(pos.shape) > 1:
                        pos = pos[0]
                    if len(pos) >= 3:
                        link_info["position"] = pos[:3].tolist()
                except Exception:
                    pass

            if "rotation" not in link_info and hasattr(link, "get_quat"):
                try:
                    quat = link.get_quat()
                    # Handle tensor format
                    if hasattr(quat, "cpu"):
                        quat = quat.cpu()
                    if hasattr(quat, "numpy"):
                        quat = quat.numpy()
                    if hasattr(quat, "flatten"):
                        quat = quat.flatten()
                    # Handle batch dimension
                    if len(quat.shape) > 1:
                        quat = quat[0]
                    if len(quat) >= 4:
                        link_info["rotation"] = quat[:4].tolist()
                except Exception:
                    pass

            links_info.append(link_info)

        return links_info

    def _get_joints_impl(self) -> List[Dict[str, Any]]:
        """
        Get all joint information (combine static config from backend with dynamic state)

        Returns:
            List[Dict]: Joint information list
        """
        if self._backend_entity is None or not hasattr(self._backend_entity, "joints"):
            return []

        joints_info = []
        link_start = getattr(self._backend_entity, "link_start", 0)

        for joint in self._backend_entity.joints:
            if not hasattr(joint, "name"):
                continue

            joint_info: Dict[str, Any] = {
                "name": joint.name,
                "index_global": joint.idx if hasattr(joint, "idx") else None,
                "index_local": joint.idx_local if hasattr(joint, "idx_local") else None,
            }

            # Get connected child link (Genesis joint.link returns the child link)
            if hasattr(joint, "link"):
                try:
                    child_link = joint.link
                    if hasattr(child_link, "idx_local"):
                        joint_info["child_link"] = child_link.idx_local
                    elif hasattr(child_link, "idx"):
                        child_link_local = child_link.idx - link_start
                        if child_link_local >= 0:
                            joint_info["child_link"] = child_link_local

                    # Get parent link from child link's parent_idx
                    if "child_link" in joint_info and hasattr(child_link, "parent_idx"):
                        parent_idx_global = child_link.parent_idx
                        if parent_idx_global >= 0:
                            parent_idx_local = parent_idx_global - link_start
                            if parent_idx_local >= 0:
                                joint_info["parent_link"] = parent_idx_local
                except Exception:
                    pass
            elif hasattr(joint, "link_idx"):
                # Fallback: use link_idx property
                try:
                    child_link_global = joint.link_idx
                    child_link_local = child_link_global - link_start
                    if child_link_local >= 0:
                        joint_info["child_link"] = child_link_local
                except Exception:
                    pass

            # Get DOF information
            if hasattr(joint, "dofs_idx_local"):
                dofs_idx_local = joint.dofs_idx_local
                if len(dofs_idx_local) > 0:
                    joint_info["dof_index"] = dofs_idx_local[0]
                    joint_info["dof_indices"] = list(dofs_idx_local)  # All DOF indices

                    # Get dynamic state from self._joints if available
                    if joint.name in self._joints:
                        joint_state = self._joints[joint.name]
                        if "position" in joint_state:
                            joint_info["position"] = joint_state["position"]
                        if "velocity" in joint_state:
                            joint_info["velocity"] = joint_state["velocity"]

                    # Try to get current joint position from backend (if not in cache)
                    if "position" not in joint_info:
                        try:
                            if hasattr(self._backend_entity, "get_dofs_position"):
                                pos = self._backend_entity.get_dofs_position(
                                    [dofs_idx_local[0]]
                                )
                                # Handle tensor format
                                if hasattr(pos, "cpu"):
                                    pos = pos.cpu()
                                if hasattr(pos, "numpy"):
                                    pos = pos.numpy()
                                if hasattr(pos, "flatten"):
                                    pos = pos.flatten()
                                # Handle batch dimension
                                if len(pos.shape) > 1:
                                    pos = pos[0]
                                if len(pos) > 0:
                                    joint_info["position"] = float(
                                        pos[0] if hasattr(pos, "__getitem__") else pos
                                    )
                        except Exception:
                            pass

                    # Try to get joint limits
                    try:
                        if hasattr(self._backend_entity, "get_dofs_limit"):
                            lower, upper = self._backend_entity.get_dofs_limit(
                                [dofs_idx_local[0]]
                            )
                            # Handle tensor format
                            if hasattr(lower, "cpu"):
                                lower = lower.cpu()
                            if hasattr(upper, "cpu"):
                                upper = upper.cpu()
                            if hasattr(lower, "numpy"):
                                lower = lower.numpy()
                            if hasattr(upper, "numpy"):
                                upper = upper.numpy()
                            # Handle batch dimension
                            if len(lower.shape) > 0:
                                lower = (
                                    lower[0] if hasattr(lower, "__getitem__") else lower
                                )
                            if len(upper.shape) > 0:
                                upper = (
                                    upper[0] if hasattr(upper, "__getitem__") else upper
                                )
                            joint_info["limits"] = [float(lower), float(upper)]
                    except Exception:
                        pass

            # Get anchor position and axis (if available)
            try:
                if hasattr(joint, "get_anchor_pos"):
                    anchor_pos = joint.get_anchor_pos()
                    # Handle tensor format
                    if hasattr(anchor_pos, "cpu"):
                        anchor_pos = anchor_pos.cpu()
                    if hasattr(anchor_pos, "numpy"):
                        anchor_pos = anchor_pos.numpy()
                    if hasattr(anchor_pos, "flatten"):
                        anchor_pos = anchor_pos.flatten()
                    # Handle batch dimension
                    if len(anchor_pos.shape) > 1:
                        anchor_pos = anchor_pos[0]
                    if len(anchor_pos) >= 3:
                        joint_info["anchor_position"] = anchor_pos[:3].tolist()
            except Exception:
                pass

            try:
                if hasattr(joint, "get_anchor_axis"):
                    anchor_axis = joint.get_anchor_axis()
                    # Handle tensor format
                    if hasattr(anchor_axis, "cpu"):
                        anchor_axis = anchor_axis.cpu()
                    if hasattr(anchor_axis, "numpy"):
                        anchor_axis = anchor_axis.numpy()
                    if hasattr(anchor_axis, "flatten"):
                        anchor_axis = anchor_axis.flatten()
                    # Handle batch dimension
                    if len(anchor_axis.shape) > 1:
                        anchor_axis = anchor_axis[0]
                    if len(anchor_axis) >= 3:
                        joint_info["anchor_axis"] = anchor_axis[:3].tolist()
            except Exception:
                pass

            joints_info.append(joint_info)

        return joints_info

    def _sync_links_to_backend(self) -> None:
        """
        Sync link dynamic state to Genesis backend entity
        Supports both individual link access and bulk qpos/qvel update for RigidEntity
        """
        if self._backend_entity is None:
            return

        if self.USE_SET_POS_FUNCTION and self._qpos is not None:
            # self._backend_entity.set_dofs_position(self._qpos)
            return

        # Try to use set_qpos/set_qvel for bulk update (more efficient for RigidEntity)
        if hasattr(self._backend_entity, "set_qpos") and hasattr(
            self._backend_entity, "link_start"
        ):
            try:
                import numpy as np

                # Check if we have any link states to sync
                if not self._links:
                    return

                # Get current qpos to preserve unchanged links
                current_qpos = None
                if hasattr(self._backend_entity, "get_qpos"):
                    try:
                        current_qpos = self._backend_entity.get_qpos()
                        if hasattr(current_qpos, "cpu"):
                            current_qpos = current_qpos.cpu()
                        if hasattr(current_qpos, "numpy"):
                            current_qpos = current_qpos.numpy()
                        if hasattr(current_qpos, "flatten"):
                            current_qpos = current_qpos.flatten()
                        if len(current_qpos.shape) > 1:
                            current_qpos = current_qpos[0]
                        current_qpos = current_qpos.copy()
                    except Exception:
                        pass

                # Get current qvel to preserve unchanged links
                current_qvel = None
                if hasattr(self._backend_entity, "get_qvel"):
                    try:
                        current_qvel = self._backend_entity.get_qvel()
                        if hasattr(current_qvel, "cpu"):
                            current_qvel = current_qvel.cpu()
                        if hasattr(current_qvel, "numpy"):
                            current_qvel = current_qvel.numpy()
                        if hasattr(current_qvel, "flatten"):
                            current_qvel = current_qvel.flatten()
                        if len(current_qvel.shape) > 1:
                            current_qvel = current_qvel[0]
                        current_qvel = current_qvel.copy()
                    except Exception:
                        pass

                # Build qpos and qvel arrays
                qpos_start = getattr(self._backend_entity, "qpos_start", None)
                link_start = self._backend_entity.link_start
                qpos_updated = False
                qvel_updated = False

                if current_qpos is not None and qpos_start is not None:
                    for link_idx_local, link_state in self._links.items():
                        if link_idx_local >= len(self._backend_entity.links):
                            continue

                        link = self._backend_entity.links[link_idx_local]
                        if not hasattr(link, "idx"):
                            continue

                        link_global_idx = link.idx
                        if link_global_idx < link_start:
                            continue

                        # Update qpos (7 values: 3 pos + 4 quat per link)
                        qpos_offset = (link_global_idx - qpos_start) * 7
                        if qpos_offset >= 0 and qpos_offset + 7 <= len(current_qpos):
                            if (
                                "position" in link_state
                                and len(link_state["position"]) >= 3
                            ):
                                current_qpos[qpos_offset : qpos_offset + 3] = (
                                    link_state["position"][:3]
                                )
                                qpos_updated = True
                            if (
                                "rotation" in link_state
                                and len(link_state["rotation"]) >= 4
                            ):
                                current_qpos[qpos_offset + 3 : qpos_offset + 7] = (
                                    link_state["rotation"][:4]
                                )
                                qpos_updated = True

                    if qpos_updated:
                        try:
                            self._backend_entity.set_qpos(current_qpos)
                        except Exception as e:
                            print(f"Warning: Failed to set qpos: {e}")

                if current_qvel is not None:
                    qvel_start = getattr(self._backend_entity, "qvel_start", link_start)
                    for link_idx_local, link_state in self._links.items():
                        if link_idx_local >= len(self._backend_entity.links):
                            continue

                        link = self._backend_entity.links[link_idx_local]
                        if not hasattr(link, "idx"):
                            continue

                        link_global_idx = link.idx
                        if link_global_idx < link_start:
                            continue

                        # Update qvel (6 values: 3 linear + 3 angular velocity per link)
                        if (
                            "velocity" in link_state
                            and len(link_state["velocity"]) >= 3
                        ):
                            qvel_offset = (link_global_idx - qvel_start) * 6
                            if qvel_offset >= 0 and qvel_offset + 6 <= len(
                                current_qvel
                            ):
                                current_qvel[qvel_offset : qvel_offset + 3] = (
                                    link_state["velocity"][:3]
                                )
                                current_qvel[qvel_offset + 3 : qvel_offset + 6] = 0.0
                                qvel_updated = True

                    if qvel_updated and hasattr(self._backend_entity, "set_qvel"):
                        try:
                            self._backend_entity.set_qvel(current_qvel)
                        except Exception as e:
                            print(f"Warning: Failed to set qvel: {e}")

                # If we successfully used set_qpos/set_qvel, return early
                if qpos_updated or qvel_updated:
                    return
            except Exception as e:
                # Fall back to individual link access if bulk update fails
                print(
                    f"Warning: Failed to sync links using qpos/qvel, falling back to individual access: {e}"
                )

        # Fallback: individual link access
        for link_idx_local, link_state in self._links.items():
            try:
                # Get the link object from backend
                if hasattr(self._backend_entity, "links") and 0 <= link_idx_local < len(
                    self._backend_entity.links
                ):
                    link = self._backend_entity.links[link_idx_local]

                    # Sync position
                    if "position" in link_state and hasattr(link, "set_pos"):
                        try:
                            link.set_pos(link_state["position"])
                        except Exception as e:
                            print(
                                f"Warning: Failed to set position on link {link_idx_local}: {e}"
                            )

                    # Sync rotation
                    if "rotation" in link_state and hasattr(link, "set_quat"):
                        try:
                            link.set_quat(link_state["rotation"])
                        except Exception as e:
                            print(
                                f"Warning: Failed to set rotation on link {link_idx_local}: {e}"
                            )

                    # Sync velocity (if supported)
                    if "velocity" in link_state:
                        if hasattr(link, "set_vel"):
                            try:
                                link.set_vel(link_state["velocity"])
                            except Exception as e:
                                print(
                                    f"Warning: Failed to set velocity on link {link_idx_local}: {e}"
                                )
                        elif hasattr(link, "set_velocity"):
                            try:
                                link.set_velocity(link_state["velocity"])
                            except Exception as e:
                                print(
                                    f"Warning: Failed to set velocity on link {link_idx_local}: {e}"
                                )
            except Exception as e:
                print(f"Warning: Failed to sync link {link_idx_local} to backend: {e}")

    def _sync_joints_to_backend(self) -> None:
        """
        Sync joint dynamic state to Genesis backend entity
        """
        if self._backend_entity is None:
            return

        if self.USE_SET_POS_FUNCTION and self._qpos is not None:
            dofs_idx = [joint.dof_idx_local for joint in self._backend_entity.joints]
            self._backend_entity.set_dofs_position(self._qpos, dofs_idx)
            self._backend_entity.set_dofs_velocity(self._qvel, dofs_idx)
            self._backend_entity.control_dofs_position(self._qpos, dofs_idx)
            # input()
            return

        # Sync each joint's position
        for joint_name, joint_state in self._joints.items():
            try:
                # Get the joint object from backend
                joint = self._backend_entity.get_joint(joint_name)
                if joint is None:
                    continue

                # Get DOF index
                if (
                    not hasattr(joint, "dofs_idx_local")
                    or len(joint.dofs_idx_local) == 0
                ):
                    continue

                dof_idx = joint.dofs_idx_local[0]

                # Sync position: set actual physics state (qpos) first, then PD target.
                # Without set_dofs_position, reset would leave old joint angles (e.g. crossed legs).
                if "position" in joint_state:
                    import numpy as np

                    pos_val = np.array([joint_state["position"]], dtype=np.float64)
                    if hasattr(self._backend_entity, "set_dofs_position"):
                        try:
                            self._backend_entity.set_dofs_position(pos_val, [dof_idx])
                        except Exception as e:
                            print(
                                f"Warning: Failed to set_dofs_position on joint '{joint_name}': {e}"
                            )
                    if hasattr(self._backend_entity, "control_dofs_position"):
                        try:
                            self._backend_entity.control_dofs_position(
                                pos_val, [dof_idx]
                            )
                        except Exception as e:
                            print(
                                f"Warning: Failed to set control target on joint '{joint_name}': {e}"
                            )

                # Sync velocity: set actual physics state (qvel) so reset restores full state.
                if "velocity" in joint_state:
                    if hasattr(self._backend_entity, "set_dofs_velocity"):
                        try:
                            import numpy as np

                            self._backend_entity.set_dofs_velocity(
                                np.array([joint_state["velocity"]]), [dof_idx]
                            )
                        except Exception as e:
                            print(
                                f"Warning: Failed to set_dofs_velocity on joint '{joint_name}': {e}"
                            )
                    elif hasattr(self._backend_entity, "control_dofs_velocity"):
                        try:
                            import numpy as np

                            self._backend_entity.control_dofs_velocity(
                                np.array([joint_state["velocity"]]), [dof_idx]
                            )
                        except Exception as e:
                            print(
                                f"Warning: Failed to set velocity on joint '{joint_name}': {e}"
                            )
            except Exception as e:
                print(f"Warning: Failed to sync joint '{joint_name}' to backend: {e}")

    def _update_links_from_backend(self) -> None:
        """
        Update link dynamic state from Genesis backend entity
        Supports both individual link access and bulk qpos/qvel/qfrc access for RigidEntity
        """
        if self._backend_entity is None or not hasattr(self._backend_entity, "links"):
            return

        if self.USE_SET_POS_FUNCTION:
            # self._qpos = self._backend_entity.get_links_pos()

            return

        # Try to use qpos/qvel/qfrc for bulk update (more efficient for RigidEntity)
        if hasattr(self._backend_entity, "get_qpos") and hasattr(
            self._backend_entity, "link_start"
        ):
            try:
                import numpy as np

                # Get qpos (position and rotation for all links)
                qpos = self._backend_entity.get_qpos()
                # Handle tensor format
                if hasattr(qpos, "cpu"):
                    qpos = qpos.cpu()
                if hasattr(qpos, "numpy"):
                    qpos = qpos.numpy()
                if hasattr(qpos, "flatten"):
                    qpos = qpos.flatten()
                # Handle batch dimension
                if len(qpos.shape) > 1:
                    qpos = qpos[0]

                # Get qvel (velocity for all links)
                qvel = None
                if hasattr(self._backend_entity, "get_qvel"):
                    try:
                        qvel = self._backend_entity.get_qvel()
                        if hasattr(qvel, "cpu"):
                            qvel = qvel.cpu()
                        if hasattr(qvel, "numpy"):
                            qvel = qvel.numpy()
                        if hasattr(qvel, "flatten"):
                            qvel = qvel.flatten()
                        if len(qvel.shape) > 1:
                            qvel = qvel[0]
                    except Exception:
                        pass

                # Get qfrc (force for all links)
                qfrc = None
                if hasattr(self._backend_entity, "get_qfrc"):
                    try:
                        qfrc = self._backend_entity.get_qfrc()
                        if hasattr(qfrc, "cpu"):
                            qfrc = qfrc.cpu()
                        if hasattr(qfrc, "numpy"):
                            qfrc = qfrc.numpy()
                        if hasattr(qfrc, "flatten"):
                            qfrc = qfrc.flatten()
                        if len(qfrc.shape) > 1:
                            qfrc = qfrc[0]
                    except Exception:
                        pass

                # Extract link states from qpos/qvel/qfrc
                link_start = self._backend_entity.link_start
                qpos_start = getattr(self._backend_entity, "qpos_start", None)

                for i, link in enumerate(self._backend_entity.links):
                    # Initialize link state if not exists
                    if i not in self._links:
                        self._links[i] = {}

                    # Get link's qpos indices (7 values: 3 pos + 4 quat per link)
                    if qpos_start is not None and hasattr(link, "idx"):
                        link_global_idx = link.idx
                        if link_global_idx >= link_start:
                            link_local_idx = link_global_idx - link_start
                            # Calculate qpos offset for this link (7 values per link: 3 pos + 4 quat)
                            qpos_offset = (link_global_idx - qpos_start) * 7
                            if qpos_offset >= 0 and qpos_offset + 7 <= len(qpos):
                                # Extract position (first 3 values)
                                self._links[i]["position"] = qpos[
                                    qpos_offset : qpos_offset + 3
                                ].tolist()
                                # Extract rotation/quaternion (next 4 values)
                                self._links[i]["rotation"] = qpos[
                                    qpos_offset + 3 : qpos_offset + 7
                                ].tolist()

                    # Get link's qvel indices (6 values: 3 linear + 3 angular velocity per link)
                    if qvel is not None and hasattr(link, "idx"):
                        link_global_idx = link.idx
                        if link_global_idx >= link_start:
                            qvel_start = getattr(
                                self._backend_entity, "qvel_start", link_start
                            )
                            qvel_offset = (link_global_idx - qvel_start) * 6
                            if qvel_offset >= 0 and qvel_offset + 6 <= len(qvel):
                                # Extract linear velocity (first 3 values)
                                self._links[i]["velocity"] = qvel[
                                    qvel_offset : qvel_offset + 3
                                ].tolist()

                    # Get link's qfrc indices (6 values: 3 force + 3 torque per link)
                    if qfrc is not None and hasattr(link, "idx"):
                        link_global_idx = link.idx
                        if link_global_idx >= link_start:
                            qfrc_start = getattr(
                                self._backend_entity, "qfrc_start", link_start
                            )
                            qfrc_offset = (link_global_idx - qfrc_start) * 6
                            if qfrc_offset >= 0 and qfrc_offset + 6 <= len(qfrc):
                                # Extract force (first 3 values)
                                self._links[i]["force"] = qfrc[
                                    qfrc_offset : qfrc_offset + 3
                                ].tolist()
                                # Extract torque (next 3 values)
                                self._links[i]["torque"] = qfrc[
                                    qfrc_offset + 3 : qfrc_offset + 6
                                ].tolist()

                # If we successfully used qpos/qvel/qfrc, return early
                return
            except Exception as e:
                # Fall back to individual link access if bulk update fails
                print(
                    f"Warning: Failed to update links from qpos/qvel/qfrc, falling back to individual access: {e}"
                )

        # Fallback: individual link access
        try:
            for i, link in enumerate(self._backend_entity.links):
                # Initialize link state if not exists
                if i not in self._links:
                    self._links[i] = {}

                # Try to get position
                if hasattr(link, "get_pos"):
                    try:
                        pos = link.get_pos()
                        # Handle tensor format
                        if hasattr(pos, "cpu"):
                            pos = pos.cpu()
                        if hasattr(pos, "numpy"):
                            pos = pos.numpy()
                        if hasattr(pos, "flatten"):
                            pos = pos.flatten()
                        if len(pos) >= 3:
                            self._links[i]["position"] = pos[:3].tolist()
                    except Exception:
                        pass

                # Try to get rotation
                if hasattr(link, "get_quat"):
                    try:
                        quat = link.get_quat()
                        # Handle tensor format
                        if hasattr(quat, "cpu"):
                            quat = quat.cpu()
                        if hasattr(quat, "numpy"):
                            quat = quat.numpy()
                        if hasattr(quat, "flatten"):
                            quat = quat.flatten()
                        if len(quat) >= 4:
                            self._links[i]["rotation"] = quat[:4].tolist()
                    except Exception:
                        pass

                # Try to get velocity
                if hasattr(link, "get_vel"):
                    try:
                        vel = link.get_vel()
                        # Handle tensor format
                        if hasattr(vel, "cpu"):
                            vel = vel.cpu()
                        if hasattr(vel, "numpy"):
                            vel = vel.numpy()
                        if hasattr(vel, "flatten"):
                            vel = vel.flatten()
                        if len(vel) >= 3:
                            self._links[i]["velocity"] = vel[:3].tolist()
                    except Exception:
                        pass

                # Try to get force (if available)
                if hasattr(link, "get_force"):
                    try:
                        force = link.get_force()
                        # Handle tensor format
                        if hasattr(force, "cpu"):
                            force = force.cpu()
                        if hasattr(force, "numpy"):
                            force = force.numpy()
                        if hasattr(force, "flatten"):
                            force = force.flatten()
                        if len(force) >= 3:
                            self._links[i]["force"] = force[:3].tolist()
                    except Exception:
                        pass
        except Exception as e:
            print(f"Warning: Failed to update links from backend: {e}")

    def _update_joints_from_backend(self) -> None:
        """
        Update joint dynamic state from Genesis backend entity
        """
        if self._backend_entity is None or not hasattr(self._backend_entity, "joints"):
            return

        if self.USE_SET_POS_FUNCTION:
            dofs_idx = [joint.dof_idx_local for joint in self._backend_entity.joints]
            print("dofs_idx", self._id, dofs_idx)
            self._qpos = self._backend_entity.get_dofs_position(dofs_idx).cpu().numpy()
            self._qvel = self._backend_entity.get_dofs_velocity(dofs_idx).cpu().numpy()
            print("qpos", self._qpos)
            print(type(self._qpos))

            return

        try:
            for joint in self._backend_entity.joints:
                if not hasattr(joint, "name"):
                    continue

                joint_name = joint.name

                # Initialize joint state if not exists
                if joint_name not in self._joints:
                    self._joints[joint_name] = {}

                # Get DOF index
                if (
                    not hasattr(joint, "dofs_idx_local")
                    or len(joint.dofs_idx_local) == 0
                ):
                    continue

                dof_idx = joint.dofs_idx_local[0]

                # Try to get current joint position
                if hasattr(self._backend_entity, "get_dofs_position"):
                    try:
                        pos = self._backend_entity.get_dofs_position([dof_idx])
                        # Handle tensor format
                        if hasattr(pos, "cpu"):
                            pos = pos.cpu()
                        if hasattr(pos, "numpy"):
                            pos = pos.numpy()
                        if hasattr(pos, "flatten"):
                            pos = pos.flatten()
                        if len(pos) > 0:
                            self._joints[joint_name]["position"] = float(
                                pos[0] if hasattr(pos, "__getitem__") else pos
                            )
                    except Exception:
                        pass

                # Try to get joint velocity
                if hasattr(self._backend_entity, "get_dofs_velocity"):
                    try:
                        vel = self._backend_entity.get_dofs_velocity([dof_idx])
                        # Handle tensor format
                        if hasattr(vel, "cpu"):
                            vel = vel.cpu()
                        if hasattr(vel, "numpy"):
                            vel = vel.numpy()
                        if hasattr(vel, "flatten"):
                            vel = vel.flatten()
                        if len(vel) > 0:
                            self._joints[joint_name]["velocity"] = float(
                                vel[0] if hasattr(vel, "__getitem__") else vel
                            )
                    except Exception:
                        pass
        except Exception as e:
            print(f"Warning: Failed to update joints from backend: {e}")

    # --- Robot / engine-agnostic API (delegate to Genesis backend) ---

    def get_backend_index(self) -> Optional[int]:
        if self._backend_entity is None:
            return None
        return getattr(self._backend_entity, "idx", None)

    def get_joint_count(self) -> int:
        if self._backend_entity is None:
            return 0
        return getattr(self._backend_entity, "n_dofs", 0)

    def _joint_index(self, name: str) -> int:
        """Resolve name -> entity-local DOF index; cache.

        Prefer ``dofs_idx_local`` for control APIs. ``dof_start`` is scene-global and
        must not be passed to ``control_dofs_position``.
        """
        if self._joint_name_to_index is None:
            self._joint_name_to_index = {}
        if name in self._joint_name_to_index:
            return self._joint_name_to_index[name]
        joint = self._backend_entity.get_joint(name) if self._backend_entity else None
        if joint is None:
            raise ValueError(f"Joint not found: {name}")
        local = getattr(joint, "dofs_idx_local", None)
        if local is not None and len(local) > 0:
            idx = int(local[0])
        elif hasattr(joint, "dof_start"):
            idx = int(joint.dof_start)
        else:
            raise ValueError(f"Cannot get DOF index for joint: {name}")
        self._joint_name_to_index[name] = idx
        return idx

    def get_joint_indices(self, joint_names: Optional[List[str]] = None) -> List[int]:
        if self._backend_entity is None or not hasattr(self._backend_entity, "joints"):
            return []
        n_dofs = getattr(self._backend_entity, "n_dofs", 0)
        if joint_names is None:
            return list(range(n_dofs))
        return [self._joint_index(n) for n in joint_names]

    def get_orientation_quat(self) -> Any:
        """Quat (w,x,y,z) from backend."""
        if self._backend_entity is None:
            raise NotImplementedError("No backend entity")
        return self._backend_entity.get_quat()

    def get_angular_velocity_world(self) -> Any:
        """Angular velocity in world frame."""
        if self._backend_entity is None:
            raise NotImplementedError("No backend entity")
        return self._backend_entity.get_ang()

    def get_dof_positions(self, joint_indices: Optional[List[int]] = None) -> Any:
        if self._backend_entity is None:
            raise NotImplementedError("No backend entity")
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
        return self._backend_entity.get_dofs_position(joint_indices)

    def get_dof_velocities(self, joint_indices: Optional[List[int]] = None) -> Any:
        if self._backend_entity is None:
            raise NotImplementedError("No backend entity")
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
        return self._backend_entity.get_dofs_velocity(joint_indices)

    def set_dofs_position(
        self,
        position: Any,
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        """One-shot set DOF positions (e.g. reset); backend must support set_dofs_position."""
        if self._backend_entity is None or not hasattr(
            self._backend_entity, "set_dofs_position"
        ):
            return
        import numpy as np

        pos = np.asarray(position).flatten()
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
        try:
            self._backend_entity.set_dofs_position(pos, joint_indices)
        except Exception as e:
            print(f"Warning: set_dofs_position failed: {e}")

    def set_joint_gains(
        self,
        kp: Any,
        kv: Any,
        joint_indices_or_names: Optional[Any] = None,
    ) -> None:
        if self._backend_entity is None:
            return
        dofs_idx = joint_indices_or_names
        if dofs_idx is None:
            dofs_idx = self.get_joint_indices(None)
        if isinstance(kp, (int, float)):
            kp = [float(kp)] * len(dofs_idx)
        if isinstance(kv, (int, float)):
            kv = [float(kv)] * len(dofs_idx)
        try:
            if hasattr(self._backend_entity, "set_dofs_gains"):
                self._backend_entity.set_dofs_gains(kp, kv, dofs_idx)
            elif hasattr(self._backend_entity, "set_dofs_kp") and hasattr(
                self._backend_entity, "set_dofs_kv"
            ):
                self._backend_entity.set_dofs_kp(kp, dofs_idx)
                self._backend_entity.set_dofs_kv(kv, dofs_idx)
            else:
                print("Warning: backend has no set_dofs_gains/set_dofs_kp/set_dofs_kv")
        except Exception as e:
            print(f"Warning: set_joint_gains failed: {e}")

    def set_joint_force_range(
        self,
        lower: Any,
        upper: Any,
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        import numpy as np

        if self._backend_entity is None or not hasattr(
            self._backend_entity, "set_dofs_force_range"
        ):
            return
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
        lower = np.asarray(lower).flatten()
        upper = np.asarray(upper).flatten()
        try:
            self._backend_entity.set_dofs_force_range(lower, upper, joint_indices)
        except Exception as e:
            print(f"Warning: set_joint_force_range failed: {e}")

    def control_joint_positions(
        self, q: Any, joint_indices: Optional[List[int]] = None
    ) -> None:
        if self._backend_entity is None or not hasattr(
            self._backend_entity, "control_dofs_position"
        ):
            raise NotImplementedError("control_dofs_position not available")
        import numpy as np
        import torch

        q = np.asarray(q, dtype=np.float32).flatten()
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
        try:
            import genesis as gs

            q = torch.as_tensor(q, dtype=gs.tc_float, device=gs.device)
        except Exception:
            q = torch.as_tensor(q, dtype=torch.float32)
        # Genesis solver: _sanitize_io_variables path expects (n_envs, n_dofs) e.g. (1, 9); zerocopy path wants (n_dofs,).
        # Prefer (1, 9); if backend raises "Expecting at most 1D", retry with (9,).
        q_2d = q.unsqueeze(0)
        try:
            self._backend_entity.control_dofs_position(q_2d, joint_indices)
        except Exception as e:
            err_msg = str(e)
            if "at most 1D" in err_msg or "Expecting at most" in err_msg:
                self._backend_entity.control_dofs_position(q, joint_indices)
            else:
                raise

    def control_joint_forces(
        self, f: Any, joint_indices: Optional[List[int]] = None
    ) -> None:
        if self._backend_entity is None or not hasattr(
            self._backend_entity, "control_dofs_force"
        ):
            raise NotImplementedError("control_dofs_force not available")
        import numpy as np
        import torch

        fv = np.asarray(f, dtype=np.float32).flatten()
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
        try:
            import genesis as gs

            ft = torch.as_tensor(fv, dtype=gs.tc_float, device=gs.device)
        except Exception:
            ft = torch.as_tensor(fv, dtype=torch.float32)
        # Similar to position control: Genesis may accept 1D (n_dofs,) or 2D (1, n_dofs).
        ft_2d = ft.unsqueeze(0)
        try:
            self._backend_entity.control_dofs_force(ft_2d, joint_indices)
        except Exception as e:
            err_msg = str(e)
            if "at most 1D" in err_msg or "Expecting at most" in err_msg:
                self._backend_entity.control_dofs_force(ft, joint_indices)
            else:
                raise

    def _normalize_ik_init_qpos(self, init_qpos: Any) -> Any:
        """Ensure Genesis IK ``init_qpos`` is shape ``(1, n_qs)`` and keeps caller seed.

        Callers often pass dof-length vectors (or current dofs with a few joints
        overwritten). Previously a length mismatch dropped the seed entirely and
        fell back to raw ``get_qpos()``. Always merge into full ``n_qs`` instead.
        """
        import numpy as np

        be = self._backend_entity
        if be is None:
            return None
        n_qs = getattr(be, "n_qs", None)
        n_dofs = getattr(be, "n_dofs", None)
        if n_qs is None:
            if init_qpos is None:
                return None
            flat = np.asarray(init_qpos, dtype=np.float64).reshape(-1)
            return flat.reshape(1, -1)

        def _current_qpos() -> np.ndarray | None:
            if not hasattr(be, "get_qpos"):
                return None
            try:
                q = be.get_qpos()
                if hasattr(q, "cpu"):
                    q = q.cpu().numpy()
                q = np.asarray(q, dtype=np.float64).reshape(-1)
                return q if q.size == int(n_qs) else None
            except Exception:
                return None

        base = _current_qpos()
        if init_qpos is None:
            return None if base is None else base.reshape(1, -1)

        flat = np.asarray(init_qpos, dtype=np.float64).reshape(-1)
        if flat.size == int(n_qs) and np.all(np.isfinite(flat)):
            return flat.reshape(1, -1)

        # Dof-length seed: map into qpos via set_dofs_position, then read qpos back.
        if (
            base is not None
            and n_dofs is not None
            and flat.size == int(n_dofs)
            and np.all(np.isfinite(flat))
            and hasattr(be, "set_dofs_position")
            and hasattr(be, "set_qpos")
        ):
            try:
                be.set_dofs_position(flat, list(range(int(n_dofs))))
                merged = _current_qpos()
                be.set_qpos(base)
                if merged is not None and merged.size == int(n_qs):
                    return merged.reshape(1, -1)
            except Exception:
                try:
                    be.set_qpos(base)
                except Exception:
                    pass

        # Already a full qpos but wrong batch shape, or unusable seed → keep base.
        if base is not None:
            return base.reshape(1, -1)
        return None

    def inverse_kinematics(
        self,
        target_pos: List[float],
        ee_link_name: str,
        target_quat: Optional[List[float]] = None,
        **kwargs: Any,
    ) -> tuple:
        if self._backend_entity is None or not hasattr(
            self._backend_entity, "inverse_kinematics"
        ):
            raise NotImplementedError("inverse_kinematics not available")
        link = self._backend_entity.get_link(ee_link_name)
        if link is None:
            raise ValueError(f"Link '{ee_link_name}' not found")

        import numpy as np

        return_error = kwargs.pop("return_error", False)
        # Newton-only kwargs must not reach Genesis RigidEntity.inverse_kinematics.
        kwargs.pop("ik_iterations", None)
        kwargs.pop("max_iterations", None)
        # Genesis IK broadcasts init_qpos to shape (n_envs, n_qs). Always normalize
        # so a dof-length / arm seed is merged into full qpos — never dropped.
        kwargs["init_qpos"] = self._normalize_ik_init_qpos(kwargs.get("init_qpos"))

        # Genesis IK returns full qpos (link poses, n_qs); control_dofs_position expects
        # joint angles (n_dofs). Convert by temporarily applying IK qpos and reading dofs.
        saved_qpos = None
        if hasattr(self._backend_entity, "get_qpos") and hasattr(
            self._backend_entity, "set_qpos"
        ):
            try:
                saved_qpos = self._backend_entity.get_qpos()
                if hasattr(saved_qpos, "cpu"):
                    saved_qpos = saved_qpos.cpu().numpy()
                saved_qpos = np.asarray(saved_qpos).copy()
            except Exception:
                saved_qpos = None

        result = self._backend_entity.inverse_kinematics(
            link=link,
            pos=target_pos,
            quat=target_quat,
            return_error=return_error,
            **kwargs,
        )
        qpos_ik = result[0] if return_error else result
        qpos_ik = qpos_ik.cpu().numpy()
        if qpos_ik.ndim > 1:
            qpos_ik = qpos_ik[0]

        if (
            saved_qpos is not None
            and hasattr(self._backend_entity, "get_dofs_position")
            and len(qpos_ik) != getattr(self._backend_entity, "n_dofs", 0)
        ):
            try:
                # Apply IK qpos and read back dof positions for control target
                self._backend_entity.set_qpos(qpos_ik)
                dof_pos = self._backend_entity.get_dofs_position(None)
                if hasattr(dof_pos, "cpu"):
                    dof_pos = dof_pos.cpu().numpy()
                dof_pos = np.asarray(dof_pos).flatten()
                # Restore only root (first 7: 3 pos + 4 quat) so base stays fixed; keep arm at IK
                n_qs = len(saved_qpos)
                if n_qs >= 7 and len(qpos_ik) >= 7:
                    merged = np.asarray(qpos_ik).copy()
                    merged[:7] = saved_qpos[:7]
                    self._backend_entity.set_qpos(merged)
                else:
                    self._backend_entity.set_qpos(saved_qpos)
                dof_out = np.asarray(dof_pos, dtype=np.float64).reshape(-1)
                if return_error:
                    return (dof_out, result[1])
                return (dof_out,)
            except Exception:
                self._backend_entity.set_qpos(saved_qpos)
                raise

        q_out = np.asarray(qpos_ik, dtype=np.float64).reshape(-1)
        if return_error:
            return (q_out, result[1])
        return (q_out,)

    def get_link(self, link_name: str) -> Optional[Any]:
        if self._backend_entity is None or not hasattr(
            self._backend_entity, "get_link"
        ):
            return None
        return self._backend_entity.get_link(link_name)

    def get_link_orientation_quat(self, link_name: str) -> Any:
        """Link orientation (w,x,y,z) as numpy float32."""
        import numpy as np

        link = self.get_link(link_name)
        if link is None or not hasattr(link, "get_quat"):
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        q = link.get_quat()
        q = np.asarray(q, dtype=np.float32).flatten()
        return q if q.size >= 4 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def get_link_angular_velocity(self, link_name: str) -> Any:
        """Link angular velocity in world frame (3,) as numpy float32."""
        import numpy as np

        link = self.get_link(link_name)
        if link is None or not hasattr(link, "get_ang"):
            return np.zeros(3, dtype=np.float32)
        ang = link.get_ang()
        ang = np.asarray(ang, dtype=np.float32).flatten()
        return ang[:3] if ang.size >= 3 else np.zeros(3, dtype=np.float32)

    def zero_all_dofs_velocity(self, **kwargs: Any) -> None:
        if self._backend_entity is None:
            return
        if hasattr(self._backend_entity, "zero_all_dofs_velocity"):
            self._backend_entity.zero_all_dofs_velocity(**kwargs)
