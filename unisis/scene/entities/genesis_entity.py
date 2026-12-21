"""
Genesis Entity implementation
Encapsulates entity objects in Genesis backend simulation scenes
"""
import logging
from typing import Any, Dict, List, Optional

from unisis.scene.entities.base_entity import BaseEntity
from unisis.scene.entities.genesis_entity_control import _GenesisEntityControlMixin
from unisis.scene.entities.genesis_entity_sync import (  # noqa: F401
    _genesis_backend_errors,
    _GenesisEntitySyncMixin,
    _tensor_to_1d_numpy,
)

logger = logging.getLogger(__name__)


class GenesisEntity(_GenesisEntitySyncMixin, _GenesisEntityControlMixin, BaseEntity):
    """Genesis Entity implementation, represents entity objects in Genesis backend simulation scenes"""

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
        # Lazy name->DOF index map (Unisis layer). dof_start preferred so control/state match training.
        self._joint_name_to_index: Optional[Dict[str, int]] = None

    def save_initial_state(self) -> None:
        """Snapshot root pose plus live link/joint states for reset_scene()."""
        if self._backend_entity is not None and getattr(
            self._backend_entity, "_is_built", True
        ):
            self.update_from_backend()
            self._update_links_from_backend()
            self._update_joints_from_backend()
        super().save_initial_state()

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
                logger.warning(f"Warning: Failed to set position on backend entity: {e}")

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
                # Genesis 1.5.0 defaults to relative=True (authored frame), preserving
                # the authored origin without COM-pivot position drift.
                self._backend_entity.set_quat(rotation)
            except Exception as e:
                # Only log warning if setting fails, don't raise exception
                logger.warning(f"Warning: Failed to set rotation on backend entity: {e}")

    def _sync_velocity_to_backend(self, velocity: List[float]) -> None:
        """
        Sync velocity to Genesis backend entity

        Args:
            velocity: Velocity [vx, vy, vz]
        """
        if self._backend_entity is None or not getattr(
            self._backend_entity, "_is_built", True
        ):
            return

        be = self._backend_entity
        if hasattr(be, "set_dofs_velocity") and hasattr(be, "n_dofs"):
            # Free-joint rigid bodies expose 6 velocity dofs (3 linear + 3 angular).
            # Never fall through to dofs_idx_local=[0, 1, 2] on jointed entities without
            # a 6-DOF free joint (that would overwrite fixed-base revolute joint velocities).
            if hasattr(be, "joints"):
                import numpy as np

                for joint in be.joints or ():
                    n_joint_dofs = int(getattr(joint, "n_dofs", 0) or 0)
                    dofs_idx = getattr(joint, "dofs_idx_local", None)
                    if n_joint_dofs != 6 or dofs_idx is None or len(dofs_idx) != 6:
                        continue
                    vel6 = np.asarray(
                        list(velocity[:3]) + [0.0, 0.0, 0.0], dtype=np.float64
                    )
                    try:
                        be.set_dofs_velocity(vel6, dofs_idx_local=list(dofs_idx))
                        return
                    except Exception as e:
                        logger.warning(f"Warning: Failed to set free-joint velocity: {e}")
            elif be.n_dofs >= 3:
                try:
                    be.set_dofs_velocity(velocity, dofs_idx_local=[0, 1, 2])
                except Exception as e:
                    logger.warning(f"Warning: Failed to set velocity on backend entity: {e}")
        elif hasattr(be, "set_velocity"):
            try:
                be.set_velocity(velocity)
            except Exception as e:
                logger.warning(f"Warning: Failed to set velocity on backend entity: {e}")

    def update_from_backend(self) -> None:
        """
        Update root position, rotation, and velocity from Genesis backend entity.

        Link and joint state are read live on demand by ``get_links()`` /
        ``get_joints()`` rather than eagerly looping GPU->CPU on every pose query.
        """
        if self._backend_entity is None or not getattr(
            self._backend_entity, "_is_built", True
        ):
            return

        try:
            if hasattr(self._backend_entity, "get_pos"):
                pos = _tensor_to_1d_numpy(self._backend_entity.get_pos())
                if pos.size >= 3:
                    self._position = pos[:3].tolist()

            if hasattr(self._backend_entity, "get_quat"):
                quat = _tensor_to_1d_numpy(self._backend_entity.get_quat())
                if quat.size >= 4:
                    self._rotation = quat[:4].tolist()

            if hasattr(self._backend_entity, "get_vel"):
                vel = _tensor_to_1d_numpy(self._backend_entity.get_vel())
                if vel.size >= 3:
                    self._velocity = vel[:3].tolist()

            self._rotation_authoritative = True
        except Exception as e:
            # Only log warning if update fails
            logger.warning(f"Warning: Failed to update from backend entity: {e}")
