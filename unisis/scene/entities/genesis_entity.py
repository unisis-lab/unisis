"""
Genesis Entity implementation
Encapsulates entity objects in Genesis backend simulation scenes
"""

from typing import List

from unisis.scene.entities.base_entity import BaseEntity


class GenesisEntity(BaseEntity):
    """Genesis Entity implementation, represents entity objects in Genesis backend simulation scenes"""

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
            rotation: Rotation (quaternion) [w, x, y, z]
        """
        if self._backend_entity is not None and hasattr(
            self._backend_entity, "set_quat"
        ):
            try:
                self._backend_entity.set_quat(rotation)
            except Exception as e:
                # Only log warning if setting fails, don't raise exception
                print(f"Warning: Failed to set rotation on backend entity: {e}")

    def _sync_velocity_to_backend(self, velocity: List[float]) -> None:
        """
        Sync velocity to Genesis backend entity

        Args:
            velocity: Velocity [vx, vy, vz]
        """
        if self._backend_entity is not None:
            # Choose correct method based on entity type
            # RigidEntity uses set_dofs_velocity, first 3 dofs correspond to linear velocity
            if hasattr(self._backend_entity, "set_dofs_velocity") and hasattr(
                self._backend_entity, "n_dofs"
            ):
                # Check if there are enough dofs (at least 3 for linear velocity)
                if self._backend_entity.n_dofs >= 3:
                    self._backend_entity.set_dofs_velocity(
                        velocity, dofs_idx_local=[0, 1, 2]
                    )
                # If no dofs (fixed entity), cannot set velocity, skip
            elif hasattr(self._backend_entity, "set_velocity"):
                # Other Entity types (ToolEntity, ParticleEntity, FEMEntity, etc.) use set_velocity
                self._backend_entity.set_velocity(velocity)

    def update_from_backend(self) -> None:
        """
        Update position, rotation and velocity information from Genesis backend entity
        If the underlying entity supports getting this information, sync and update
        """
        if self._backend_entity is None:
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
        except Exception as e:
            # Only log warning if update fails
            print(f"Warning: Failed to update from backend entity: {e}")
