"""
Base Entity abstract class
Defines common interface for all Entities
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseEntity(ABC):
    """Base Entity abstract class, defines common interface for all Entities"""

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
        """
        Initialize entity

        Args:
            entity_id: Entity unique identifier
            entity_type: Entity type ('plane', 'box', 'sphere', 'cylinder', 'mesh', 'mjcf', etc.)
            position: Initial position [x, y, z], defaults to [0, 0, 0]
            rotation: Initial rotation (quaternion) [w, x, y, z], defaults to [1, 0, 0, 0] (no rotation)
            velocity: Initial velocity [vx, vy, vz], defaults to [0, 0, 0]
            config: Entity configuration dictionary, contains type-specific parameters (e.g., size, radius, height, etc.)
            backend_entity: Underlying backend entity object, optional
        """
        self._id = entity_id
        self._type = entity_type
        self._position = position if position is not None else [0.0, 0.0, 0.0]
        self._rotation = rotation if rotation is not None else [1.0, 0.0, 0.0, 0.0]
        self._velocity = velocity if velocity is not None else [0.0, 0.0, 0.0]
        self._config = config if config is not None else {}
        self._backend_entity = backend_entity

        # Validate dimensions of position, rotation and velocity
        if len(self._position) != 3:
            raise ValueError(
                f"Position must be a 3D vector [x, y, z], got {len(self._position)} elements"
            )
        if len(self._rotation) != 4:
            raise ValueError(
                f"Rotation must be a quaternion [w, x, y, z], got {len(self._rotation)} elements"
            )
        if len(self._velocity) != 3:
            raise ValueError(
                f"Velocity must be a 3D vector [vx, vy, vz], got {len(self._velocity)} elements"
            )

    @property
    def id(self) -> str:
        """Get entity ID"""
        return self._id

    @property
    def type(self) -> str:
        """Get entity type"""
        return self._type

    @property
    def position(self) -> List[float]:
        """Get entity position [x, y, z]"""
        return self._position.copy()

    @property
    def rotation(self) -> List[float]:
        """Get entity rotation (quaternion) [w, x, y, z]"""
        return self._rotation.copy()

    @property
    def velocity(self) -> List[float]:
        """Get entity velocity [vx, vy, vz]"""
        return self._velocity.copy()

    @property
    def config(self) -> Dict[str, Any]:
        """Get entity configuration"""
        return self._config.copy()

    @property
    def backend_entity(self) -> Optional[Any]:
        """Get underlying backend entity object"""
        return self._backend_entity

    def set_position(self, position: List[float]) -> None:
        """
        Set entity position

        Args:
            position: Position [x, y, z]
        """
        if len(position) != 3:
            raise ValueError(
                f"Position must be a 3D vector [x, y, z], got {len(position)} elements"
            )
        self._position = list(position)

    def set_rotation(self, rotation: List[float]) -> None:
        """
        Set entity rotation (quaternion)

        Args:
            rotation: Rotation (quaternion) [w, x, y, z]
        """
        if len(rotation) != 4:
            raise ValueError(
                f"Rotation must be a quaternion [w, x, y, z], got {len(rotation)} elements"
            )
        self._rotation = list(rotation)

    def set_velocity(self, velocity: List[float]) -> None:
        """
        Set entity velocity

        Args:
            velocity: Velocity [vx, vy, vz]
        """
        if len(velocity) != 3:
            raise ValueError(
                f"Velocity must be a 3D vector [vx, vy, vz], got {len(velocity)} elements"
            )
        self._velocity = list(velocity)

    def sync_to_backend(self):
        self._sync_position_to_backend(self._position)
        self._sync_rotation_to_backend(self._rotation)
        self._sync_velocity_to_backend(self._velocity)

    @abstractmethod
    def _sync_position_to_backend(self, position: List[float]) -> None:
        """
        Sync position to backend entity (implemented by subclasses)

        Args:
            position: Position [x, y, z]
        """
        pass

    @abstractmethod
    def _sync_rotation_to_backend(self, rotation: List[float]) -> None:
        """
        Sync rotation to backend entity (implemented by subclasses)

        Args:
            rotation: Rotation (quaternion) [w, x, y, z]
        """
        pass

    @abstractmethod
    def _sync_velocity_to_backend(self, velocity: List[float]) -> None:
        """
        Sync velocity to backend entity (implemented by subclasses)

        Args:
            velocity: Velocity [vx, vy, vz]
        """
        pass

    @abstractmethod
    def update_from_backend(self) -> None:
        """
        Update position, rotation and velocity information from underlying backend entity
        Subclasses implement specific sync logic
        """
        pass

    def set_backend_entity(self, backend_entity: Any) -> None:
        """
        Set underlying backend entity object

        Args:
            backend_entity: Underlying backend entity object
        """
        self._backend_entity = backend_entity

    def update_config(self, config: Dict[str, Any]) -> None:
        """
        Update entity configuration

        Args:
            config: Configuration dictionary, will be merged with existing configuration
        """
        self._config.update(config)

    def get_config_value(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value

        Args:
            key: Configuration key
            default: Default value

        Returns:
            Configuration value or default value
        """
        return self._config.get(key, default)

    def __repr__(self) -> str:
        """Return string representation of entity"""
        return f"{self.__class__.__name__}(id='{self._id}', type='{self._type}', position={self._position}, rotation={self._rotation}, velocity={self._velocity})"

    def __str__(self) -> str:
        """Return string representation of entity"""
        return self.__repr__()
