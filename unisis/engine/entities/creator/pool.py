"""
Entity Pool Manager

Manages pre-created entity pool, including entity creation, finding, release, etc.
"""
import logging
import random
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _get_genesis():
    """Lazy import genesis (avoid loading when --backend mujoco, prevents Tk crash on macOS)."""
    import genesis as gs

    return gs


class PoolConfig:
    """
    Entity Pool Configuration

    Used to configure pre-created entity types, count, size, etc.
    """

    def __init__(
        self,
        count: int = 5,
        entity_types: Optional[List[str]] = None,
        min_size: float = 0.15,
        max_size: float = 0.45,
        far_position: Tuple[float, float, float] = (1000.0, 1000.0, 1000.0),
    ):
        """
        Initialize entity pool configuration

        Args:
            count: Pre-created entity count (default 5)
            entity_types: Entity type list, e.g., ['sphere', 'box', 'cylinder'] (default random)
            min_size: Minimum size (default 0.15)
            max_size: Maximum size (default 0.45)
            far_position: Hidden position (default (1000, 1000, 1000))
        """
        self.count = count
        self.entity_types = entity_types or [
            "sphere",
            "box",
            "cylinder",
            "sphere",
            "box",
        ]
        self.min_size = min_size
        self.max_size = max_size
        self.far_position = far_position


class Pool:
    """
    Entity Pool Manager

    Responsible for managing pre-created entities, including:
    - Create entity pool
    - Find available entities
    - Release entities
    - Entity state management
    """

    def __init__(self, config: PoolConfig):
        """
        Initialize entity pool

        Args:
            config: Entity pool configuration
        """
        self.config = config
        self.entities: List[Dict[str, Any]] = []
        self._initialized = False

    def create_pool(self, scene) -> List[Dict[str, Any]]:
        """
        Create entity pool in scene

        Args:
            scene: Genesis Scene object

        Returns:
            List[Dict]: Created entity list, each element contains:
                - entity: Entity object
                - type: Entity type ('sphere', 'box', 'cylinder')
                - size: Entity size
                - in_use: Whether in use
        """
        if self._initialized:
            logger.warning("[Pool] Entity pool already initialized, skipping creation")
            return self.entities

        logger.info(f"[Pool] Starting to pre-create {self.config.count} creatable entities...")

        # Ensure entity_types list is long enough
        entity_types = (
            self.config.entity_types
            * ((self.config.count // len(self.config.entity_types)) + 1)
        )[: self.config.count]

        for i in range(self.config.count):
            entity_type = entity_types[i] if i < len(entity_types) else "sphere"

            # Random size (between min_size and max_size)
            random_size = (
                self.config.min_size
                + (self.config.max_size - self.config.min_size) * random.random()
            )

            # Create entity by type
            entity = self._create_entity_by_type(scene, entity_type, random_size)

            self.entities.append(
                {
                    "entity": entity,
                    "type": entity_type,
                    "size": random_size,
                    "in_use": False,  # Mark whether in use
                }
            )
            logger.info(f"[Pool] Pre-created entity {i}: type={entity_type}, size={random_size:.3f}, entity_idx={entity.idx}")

        self._initialized = True
        logger.info(f"[Pool] ✓ Entity pool creation completed, total {len(self.entities)} entities")
        return self.entities

    def _create_entity_by_type(self, scene, entity_type: str, size: float):
        """
        Create entity by type

        Args:
            scene: Genesis Scene object
            entity_type: Entity type ('sphere', 'box', 'cylinder')
            size: Entity size

        Returns:
            Created entity object
        """
        # Use much higher density material (rho=2500) to make entities feel heavier and more realistic
        # Default Rigid() has rho=200, which feels too light
        # rho=2500 is similar to concrete/stone density (kg/m³) for realistic weight feel
        gs = _get_genesis()
        material = gs.materials.Rigid(
            rho=2500
        )  # Much higher density for realistic weight

        if entity_type == "sphere":
            return scene.add_entity(
                material=material,
                morph=gs.morphs.Sphere(
                    radius=size,
                    pos=self.config.far_position,  # Place at far position
                ),
            )
        elif entity_type == "box":
            # Use equal side lengths for the cube.
            return scene.add_entity(
                material=material,
                morph=gs.morphs.Box(
                    size=(
                        size * 2,
                        size * 2,
                        size * 2,
                    ),  # Box size is 2x half-edge length
                    pos=self.config.far_position,
                ),
            )
        elif entity_type == "cylinder":
            return scene.add_entity(
                material=material,
                morph=gs.morphs.Cylinder(
                    radius=size,
                    height=size * 2,  # Height is 2x radius
                    pos=self.config.far_position,
                ),
            )
        else:
            # Default to sphere
            return scene.add_entity(
                material=material,
                morph=gs.morphs.Sphere(
                    radius=size,
                    pos=self.config.far_position,
                ),
            )

    def find_available_entity(self) -> Optional[Dict[str, Any]]:
        """
        Find an available entity (unused)

        Returns:
            Dict: Available entity information, or None if none
        """
        for entity_info in self.entities:
            if not entity_info["in_use"]:
                return entity_info
        return None

    def release_entity(self, entity_idx: int):
        """
        Release entity (mark as unused)

        Args:
            entity_idx: Entity index
        """
        for entity_info in self.entities:
            if entity_info["entity"].idx == entity_idx:
                entity_info["in_use"] = False
                logger.info(f"[Pool] Entity {entity_idx} released, can be reused")
                return

    def get_entity_count(self) -> int:
        """
        Get total entity count in pool

        Returns:
            int: Total entity count
        """
        return len(self.entities)

    def get_available_count(self) -> int:
        """
        Get available entity count

        Returns:
            int: Available entity count
        """
        return sum(1 for e in self.entities if not e["in_use"])
