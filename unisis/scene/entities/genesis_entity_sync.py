"""Backend state extraction and synchronization mixin for GenesisEntity."""

import logging
import sys
from typing import Any, Dict, List

import numpy as np

logger = logging.getLogger(__name__)


def _genesis_backend_errors(
    *extra: type[BaseException],
) -> tuple[type[BaseException], ...]:
    """Return Genesis query exception types, including GenesisException when loaded."""
    errors: list[type[BaseException]] = [
        AttributeError,
        IndexError,
        RuntimeError,
        TypeError,
        ValueError,
        *extra,
    ]
    genesis_mod = sys.modules.get("genesis")
    genesis_exc = getattr(genesis_mod, "GenesisException", None)
    if isinstance(genesis_exc, type) and issubclass(genesis_exc, BaseException):
        errors.append(genesis_exc)
    return tuple(errors)


def _tensor_to_1d_numpy(value: Any) -> np.ndarray:
    """Convert a Genesis tensor/ndarray/sequence to a 1D float64 numpy array (env 0 if batched)."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim > 1:
        arr = arr[0]
    return arr.reshape(-1)


class _GenesisEntitySyncMixin:
    """Link/joint metadata extraction and bidirectional backend state sync."""

    def _collect_first_dof_indices(self) -> tuple[list[int], dict[int, int]]:
        """Collect unique first local DOF indices across joints and return (indices, dof->slot)."""
        dof_indices: list[int] = []
        dof_to_slot: dict[int, int] = {}
        be = self._backend_entity
        if be is None or not hasattr(be, "joints"):
            return dof_indices, dof_to_slot
        for joint in be.joints:
            if not hasattr(joint, "name"):
                continue
            dofs_local = getattr(joint, "dofs_idx_local", None)
            if dofs_local is None or len(dofs_local) == 0:
                continue
            dof_idx = int(dofs_local[0])
            if dof_idx not in dof_to_slot:
                dof_to_slot[dof_idx] = len(dof_indices)
                dof_indices.append(dof_idx)
        return dof_indices, dof_to_slot

    def _read_batched_joint_state(
        self, dof_indices: list[int]
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Read joint positions and velocities with at most one batched call each."""
        be = self._backend_entity
        if be is None or not dof_indices or not getattr(be, "_is_built", True):
            return None, None
        pos_arr = None
        vel_arr = None
        if hasattr(be, "get_dofs_position"):
            try:
                pos_arr = _tensor_to_1d_numpy(be.get_dofs_position(dof_indices))
            except _genesis_backend_errors() as exc:
                logger.debug("GenesisEntity batched get_dofs_position skipped: %s", exc)
        if hasattr(be, "get_dofs_velocity"):
            try:
                vel_arr = _tensor_to_1d_numpy(be.get_dofs_velocity(dof_indices))
            except _genesis_backend_errors() as exc:
                logger.debug("GenesisEntity batched get_dofs_velocity skipped: %s", exc)
        return pos_arr, vel_arr

    def _get_links_impl(self) -> List[Dict[str, Any]]:
        """
        Get all link information (combine static config from backend with live dynamic state).

        Returns:
            List[Dict]: Link information list
        """
        be = self._backend_entity
        if be is None or not hasattr(be, "links"):
            return []

        is_built = bool(getattr(be, "_is_built", True))
        links_info = []
        for link in be.links:
            # Get local index (Genesis uses idx_local property)
            idx_local = link.idx_local if hasattr(link, "idx_local") else None
            if idx_local is None:
                # Fallback: calculate from idx and link_start
                if hasattr(link, "idx") and hasattr(be, "link_start"):
                    idx_local = link.idx - be.link_start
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
                if parent_idx_global >= 0 and hasattr(be, "link_start"):
                    parent_idx_local = parent_idx_global - be.link_start
                    if parent_idx_local >= 0:
                        link_info["parent_link"] = parent_idx_local

            # Read live pose (preserving fixed-child alignment fix) and velocity when built.
            if is_built:
                try:
                    pos_raw, quat_raw = self.get_link_pose(idx_local)
                    pos = _tensor_to_1d_numpy(pos_raw)
                    quat = _tensor_to_1d_numpy(quat_raw)
                    if pos.size >= 3:
                        link_info["position"] = pos[:3].tolist()
                    if quat.size >= 4:
                        link_info["rotation"] = quat[:4].tolist()
                except _genesis_backend_errors() as exc:
                    logger.debug("GenesisEntity live link pose skipped: %s", exc)

                if hasattr(link, "get_vel"):
                    try:
                        vel = _tensor_to_1d_numpy(link.get_vel())
                        if vel.size >= 3:
                            link_info["velocity"] = vel[:3].tolist()
                    except _genesis_backend_errors() as exc:
                        logger.debug("GenesisEntity live link velocity skipped: %s", exc)

            # Fall back to cached state in self._links only when live queries were unavailable.
            if idx_local in self._links:
                link_state = self._links[idx_local]
                for key in ("position", "rotation", "velocity", "force", "torque"):
                    if key not in link_info and key in link_state:
                        link_info[key] = link_state[key]

            links_info.append(link_info)

        return links_info

    def _get_joints_impl(self) -> List[Dict[str, Any]]:
        """
        Get all joint information (combine static config from backend with live dynamic state).

        Returns:
            List[Dict]: Joint information list
        """
        be = self._backend_entity
        if be is None or not hasattr(be, "joints"):
            return []

        is_built = bool(getattr(be, "_is_built", True))
        dof_indices, dof_to_slot = self._collect_first_dof_indices()
        pos_arr, vel_arr = self._read_batched_joint_state(dof_indices)

        low_arr = None
        high_arr = None
        if is_built and dof_indices and hasattr(be, "get_dofs_limit"):
            try:
                lower, upper = be.get_dofs_limit(dof_indices)
                low_arr = _tensor_to_1d_numpy(lower)
                high_arr = _tensor_to_1d_numpy(upper)
            except _genesis_backend_errors() as exc:
                logger.debug("GenesisEntity batched get_dofs_limit skipped: %s", exc)

        joints_info = []
        link_start = getattr(be, "link_start", 0)

        for joint in be.joints:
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
                except _genesis_backend_errors() as exc:
                    logger.debug("GenesisEntity backend attribute sync skipped: %s", exc)
            elif hasattr(joint, "link_idx"):
                # Fallback: use link_idx property
                try:
                    child_link_global = joint.link_idx
                    child_link_local = child_link_global - link_start
                    if child_link_local >= 0:
                        joint_info["child_link"] = child_link_local
                except _genesis_backend_errors() as exc:
                    logger.debug("GenesisEntity backend attribute sync skipped: %s", exc)

            # Get DOF information
            if hasattr(joint, "dofs_idx_local"):
                dofs_idx_local = joint.dofs_idx_local
                if len(dofs_idx_local) > 0:
                    dof_idx = int(dofs_idx_local[0])
                    slot = dof_to_slot.get(dof_idx)
                    joint_info["dof_index"] = dofs_idx_local[0]
                    joint_info["dof_indices"] = list(dofs_idx_local)

                    if slot is not None:
                        if pos_arr is not None and slot < pos_arr.size:
                            joint_info["position"] = float(pos_arr[slot])
                        if vel_arr is not None and slot < vel_arr.size:
                            joint_info["velocity"] = float(vel_arr[slot])
                        if (
                            low_arr is not None
                            and high_arr is not None
                            and slot < low_arr.size
                            and slot < high_arr.size
                        ):
                            joint_info["limits"] = [
                                float(low_arr[slot]),
                                float(high_arr[slot]),
                            ]

                    # Fall back to self._joints cache only when live reads were unavailable.
                    if joint.name in self._joints:
                        joint_state = self._joints[joint.name]
                        if "position" not in joint_info and "position" in joint_state:
                            joint_info["position"] = joint_state["position"]
                        if "velocity" not in joint_info and "velocity" in joint_state:
                            joint_info["velocity"] = joint_state["velocity"]

            # Get anchor position and axis (if built and available)
            if is_built:
                try:
                    if hasattr(joint, "get_anchor_pos"):
                        anchor_pos = _tensor_to_1d_numpy(joint.get_anchor_pos())
                        if anchor_pos.size >= 3:
                            joint_info["anchor_position"] = anchor_pos[:3].tolist()
                except _genesis_backend_errors() as exc:
                    logger.debug("GenesisEntity backend attribute sync skipped: %s", exc)

                try:
                    if hasattr(joint, "get_anchor_axis"):
                        anchor_axis = _tensor_to_1d_numpy(joint.get_anchor_axis())
                        if anchor_axis.size >= 3:
                            joint_info["anchor_axis"] = anchor_axis[:3].tolist()
                except _genesis_backend_errors() as exc:
                    logger.debug("GenesisEntity backend attribute sync skipped: %s", exc)

            joints_info.append(joint_info)

        return joints_info

    def _sync_links_to_backend(self) -> None:
        """
        Sync link dynamic state to Genesis backend entity via individual link setters
        when exposed by the underlying link object.
        """
        if self._backend_entity is None or not self._links:
            return

        for link_idx_local, link_state in self._links.items():
            try:
                if hasattr(self._backend_entity, "links") and 0 <= link_idx_local < len(
                    self._backend_entity.links
                ):
                    link = self._backend_entity.links[link_idx_local]

                    if "position" in link_state and hasattr(link, "set_pos"):
                        try:
                            link.set_pos(link_state["position"])
                        except Exception as e:
                            logger.warning(
                                f"Warning: Failed to set position on link {link_idx_local}: {e}"
                            )

                    if "rotation" in link_state and hasattr(link, "set_quat"):
                        try:
                            link.set_quat(link_state["rotation"])
                        except Exception as e:
                            logger.warning(
                                f"Warning: Failed to set rotation on link {link_idx_local}: {e}"
                            )

                    if "velocity" in link_state:
                        if hasattr(link, "set_vel"):
                            try:
                                link.set_vel(link_state["velocity"])
                            except Exception as e:
                                logger.warning(
                                    f"Warning: Failed to set velocity on link {link_idx_local}: {e}"
                                )
                        elif hasattr(link, "set_velocity"):
                            try:
                                link.set_velocity(link_state["velocity"])
                            except Exception as e:
                                logger.warning(
                                    f"Warning: Failed to set velocity on link {link_idx_local}: {e}"
                                )
            except Exception as e:
                logger.warning(f"Warning: Failed to sync link {link_idx_local} to backend: {e}")

    def _sync_joints_to_backend(self) -> None:
        """
        Sync joint dynamic state to Genesis backend entity
        """
        if self._backend_entity is None:
            return

        # Sync each joint's position
        for joint_name, joint_state in self._joints.items():
            try:
                # Get the joint object from backend
                joint = self._backend_entity.get_joint(joint_name)
                if joint is None:
                    continue

                # Only restore 1-DOF articulated joints via single-scalar DOF writes;
                # multi-DOF free/spherical joints (e.g. 6-DOF base free joints) are
                # synchronized by _sync_position/rotation/velocity_to_backend and must
                # not have DOF 0 overwritten or switched to POSITION control mode.
                dofs_local = getattr(joint, "dofs_idx_local", None)
                if dofs_local is None or len(dofs_local) != 1:
                    continue

                dof_idx = int(dofs_local[0])

                # Sync position: set actual physics state (qpos) first, then PD target.
                # Without set_dofs_position, reset would leave old joint angles (e.g. crossed legs).
                if "position" in joint_state:
                    pos_val = np.array([joint_state["position"]], dtype=np.float64)
                    if hasattr(self._backend_entity, "set_dofs_position"):
                        try:
                            self._backend_entity.set_dofs_position(pos_val, [dof_idx])
                        except Exception as e:
                            logger.warning(
                                f"Warning: Failed to set_dofs_position on joint '{joint_name}': {e}"
                            )
                    if hasattr(self._backend_entity, "control_dofs_position"):
                        try:
                            self._backend_entity.control_dofs_position(
                                pos_val, [dof_idx]
                            )
                        except Exception as e:
                            logger.warning(
                                f"Warning: Failed to set control target on joint '{joint_name}': {e}"
                            )

                # Sync velocity: set actual physics state (qvel) so reset restores full state.
                if "velocity" in joint_state:
                    if hasattr(self._backend_entity, "set_dofs_velocity"):
                        try:
                            self._backend_entity.set_dofs_velocity(
                                np.array([joint_state["velocity"]]), [dof_idx]
                            )
                        except Exception as e:
                            logger.warning(
                                f"Warning: Failed to set_dofs_velocity on joint '{joint_name}': {e}"
                            )
                    elif hasattr(self._backend_entity, "control_dofs_velocity"):
                        try:
                            self._backend_entity.control_dofs_velocity(
                                np.array([joint_state["velocity"]]), [dof_idx]
                            )
                        except Exception as e:
                            logger.warning(
                                f"Warning: Failed to set velocity on joint '{joint_name}': {e}"
                            )
            except Exception as e:
                logger.warning(f"Warning: Failed to sync joint '{joint_name}' to backend: {e}")

    def _update_links_from_backend(self) -> None:
        """
        Snapshot link dynamic state from Genesis backend entity into ``self._links``.
        """
        be = self._backend_entity
        if be is None or not hasattr(be, "links") or not getattr(be, "_is_built", True):
            return

        try:
            for i, link in enumerate(be.links):
                if i not in self._links:
                    self._links[i] = {}

                try:
                    pos_raw, quat_raw = self.get_link_pose(i)
                    pos = _tensor_to_1d_numpy(pos_raw)
                    quat = _tensor_to_1d_numpy(quat_raw)
                    if pos.size >= 3:
                        self._links[i]["position"] = pos[:3].tolist()
                    if quat.size >= 4:
                        self._links[i]["rotation"] = quat[:4].tolist()
                except _genesis_backend_errors() as exc:
                    logger.debug("GenesisEntity link snapshot skipped: %s", exc)

                if hasattr(link, "get_vel"):
                    try:
                        vel = _tensor_to_1d_numpy(link.get_vel())
                        if vel.size >= 3:
                            self._links[i]["velocity"] = vel[:3].tolist()
                    except _genesis_backend_errors() as exc:
                        logger.debug("GenesisEntity link vel snapshot skipped: %s", exc)
        except Exception as e:
            logger.warning(f"Warning: Failed to update links from backend: {e}")

    def _update_joints_from_backend(self) -> None:
        """
        Snapshot joint dynamic state from Genesis backend entity into ``self._joints``
        using one batched DOF position and velocity read.
        """
        be = self._backend_entity
        if be is None or not hasattr(be, "joints") or not getattr(be, "_is_built", True):
            return

        try:
            dof_indices, dof_to_slot = self._collect_first_dof_indices()
            pos_arr, vel_arr = self._read_batched_joint_state(dof_indices)
            for joint in be.joints:
                if not hasattr(joint, "name"):
                    continue
                dofs_local = getattr(joint, "dofs_idx_local", None)
                # Snapshot only 1-DOF articulated joints for save/restore_initial_state();
                # 6-DOF free joints are snapshotted via root pose/velocity instead.
                if dofs_local is None or len(dofs_local) != 1:
                    continue
                joint_name = joint.name
                if joint_name not in self._joints:
                    self._joints[joint_name] = {}

                slot = dof_to_slot.get(int(dofs_local[0]))
                if slot is None:
                    continue
                if pos_arr is not None and slot < pos_arr.size:
                    self._joints[joint_name]["position"] = float(pos_arr[slot])
                if vel_arr is not None and slot < vel_arr.size:
                    self._joints[joint_name]["velocity"] = float(vel_arr[slot])
        except Exception as e:
            logger.warning(f"Warning: Failed to update joints from backend: {e}")
