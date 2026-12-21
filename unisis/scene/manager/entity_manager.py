"""
Entity manager
Manages all entities
"""

from typing import Any, Dict, List, Optional, Type

from unisis.scene.entities.base_entity import BaseEntity


class EntityManager:
    """Entity manager, manages all Entity objects."""

    def __init__(self, entity_class: Optional[Type[BaseEntity]] = None):
        """
        Initialize entity manager.

        Args:
            entity_class: Entity class (required; e.g. from engine registry by backend).
        """
        self._entity_class = entity_class
        self._entities: Dict[str, BaseEntity] = {}
        self._next_auto_id = 0

    def add_entity(self, entity_config: Dict[str, Any]) -> BaseEntity:
        """
        Create Entity from configuration and add to manager

        This method will:
        1. Generate unique ID for entity config (if not provided)
        2. Check if entity with same ID already exists
        3. Create Entity object (using specified entity_class)
        4. Add to EntityManager

        Args:
            entity_config: Entity configuration dictionary
                - id: Entity unique identifier (optional, auto-generated if not provided)
                - type: Entity type ('plane', 'box', 'sphere', 'cylinder', 'mesh', 'mjcf', 'urdf')
                - size: Size [x, y, z] (only valid for box)
                - euler: Initial rotation in Euler angles [rx, ry, rz] (degrees), optional;
                         forwarded to backends that support it (e.g. Genesis morphs)
                - radius: Radius (only valid for sphere/cylinder)
                - height: Height (only valid for cylinder)
                - position: Initial position [x, y, z], defaults to [0, 0, 0]
                - rotation: Initial rotation (quaternion) [w, x, y, z], defaults to [1, 0, 0, 0]
                - velocity: Initial velocity [vx, vy, vz], defaults to [0, 0, 0]

        Returns:
            Created Entity object

        Raises:
            ValueError: If entity with same ID already exists
        """
        # Generate unique ID for entity config (if not provided) without mutating caller dict.
        entity_config = dict(entity_config)
        if "id" not in entity_config:
            while True:
                cand = f"entity_{self._next_auto_id}"
                self._next_auto_id += 1
                if not self.has_entity(cand):
                    entity_config["id"] = cand
                    break

        entity_id = entity_config["id"]

        # Check if entity with same ID already exists
        if self.has_entity(entity_id):
            raise ValueError(f"Entity with id '{entity_id}' already exists")

        if self._entity_class is None:
            raise ValueError(
                "EntityManager requires entity_class (e.g. from registry by backend)"
            )
        # Create Entity object using specified Entity class
        entity = self._entity_class(
            entity_id=entity_id,
            entity_type=entity_config.get("type", "box"),
            position=entity_config.get("position", [0.0, 0.0, 0.0]),
            rotation=entity_config.get("rotation", [1.0, 0.0, 0.0, 0.0]),
            velocity=entity_config.get("velocity", [0.0, 0.0, 0.0]),
            config={
                k: v
                for k, v in entity_config.items()
                if k not in ["id", "type", "position", "rotation", "velocity"]
            },
        )

        # Add to EntityManager
        self._entities[entity.id] = entity

        return entity

    def prepend_entity(self, entity_config: Dict[str, Any]) -> BaseEntity:
        """
        Same as add_entity, but the new entity is inserted first in iteration order
        (e.g. default ground plane before robots for backends sensitive to entity order).
        """
        if "id" not in entity_config:
            entity_config = {**entity_config, "id": "__unisis_default_ground"}
        entity_id = entity_config["id"]
        if self.has_entity(entity_id):
            raise ValueError(f"Entity with id '{entity_id}' already exists")

        if self._entity_class is None:
            raise ValueError(
                "EntityManager requires entity_class (e.g. from registry by backend)"
            )
        entity = self._entity_class(
            entity_id=entity_id,
            entity_type=entity_config.get("type", "box"),
            position=entity_config.get("position", [0.0, 0.0, 0.0]),
            rotation=entity_config.get("rotation", [1.0, 0.0, 0.0, 0.0]),
            velocity=entity_config.get("velocity", [0.0, 0.0, 0.0]),
            config={
                k: v
                for k, v in entity_config.items()
                if k not in ["id", "type", "position", "rotation", "velocity"]
            },
        )
        self._entities = {entity.id: entity, **self._entities}
        return entity

    def remove_entity(self, entity_id: str) -> None:
        """
        Remove entity

        Args:
            entity_id: Entity ID
        """
        if entity_id in self._entities:
            del self._entities[entity_id]

    def get_entity(self, entity_id: str) -> Optional[BaseEntity]:
        """
        Get entity

        Args:
            entity_id: Entity ID

        Returns:
            Entity object or None
        """
        return self._entities.get(entity_id)

    def get_all_entities(self) -> List[BaseEntity]:
        """Get all entities"""
        return list(self._entities.values())

    def get_entity_count(self) -> int:
        """Get total number of entities"""
        return len(self._entities)

    def get_entities_by_type(self, entity_type: str) -> List[BaseEntity]:
        """
        Get entity list by type

        Args:
            entity_type: Entity type

        Returns:
            List of entities matching the type
        """
        return [
            entity for entity in self._entities.values() if entity.type == entity_type
        ]

    def has_entity(self, entity_id: str) -> bool:
        """
        Check if entity exists

        Args:
            entity_id: Entity ID

        Returns:
            True if entity exists, False otherwise
        """
        return entity_id in self._entities

    def clear(self) -> None:
        """Clear all entities"""
        self._entities.clear()
