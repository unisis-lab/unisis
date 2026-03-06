"""
Scene manager
Manages the lifecycle of simulation scenes
"""

from typing import Any, Dict, List, Optional

from unisis.scene.entities import BaseEntity


class SceneManager:
    """Scene manager"""

    def __init__(self):
        """Initialize scene manager"""
        self._scene: Optional[Any] = None
        self._backend: Optional[Any] = None  # Save backend reference
        self._is_open = False  # Whether Scene is open
        self._is_built = False  # Whether Scene is built
        self._scene_config: Optional[
            dict
        ] = None  # Save scene creation config (for reuse in next create_scene)
        self._build_config: Optional[
            dict
        ] = None  # Save build config (for reuse in next build_scene)
        self._backend_entities_map: dict = (
            {}
        )  # Entity ID -> backend entity object mapping
        self._entities_map: dict = (
            {}
        )  # Entity ID -> Entity object mapping (for setting pose after build)

    def create_scene(self, backend: Any, entities: List[BaseEntity], **kwargs) -> Any:
        """
        Create scene (create Scene object and add Entities to it)

        Args:
            backend: Backend object
            entities: List of Entity objects, obtained from EntityManager
            **kwargs: Scene creation parameters. If not provided, will use last saved configuration

        Returns:
            Scene object
        """
        if self._is_open:
            raise RuntimeError("Scene is already open. Call close_scene() first.")

        # Save backend reference
        self._backend = backend

        # If parameters are provided, update saved config; otherwise use saved config
        if kwargs:
            self._scene_config = kwargs.copy()
        elif self._scene_config is None:
            raise ValueError(
                "No scene configuration available. Please provide scene creation parameters."
            )

        # Create scene
        self._scene = backend.create_scene(**self._scene_config)
        self._backend_entities_map = {}  # Reset backend entity mapping
        self._entities_map = {}  # Reset Entity mapping
        self._is_open = True
        self._is_built = False

        # Add all Entities to Scene
        for entity in entities:
            entity_config = self._entity_to_config(entity)
            backend_entity = backend.create_entity(
                self._scene,
                entity_config,
                set_pose=False,  # Cannot set pose before scene is built
            )
            # Save Entity ID to backend entity mapping
            self._backend_entities_map[entity.id] = backend_entity
            # Save Entity reference
            self._entities_map[entity.id] = entity
            # Set backend entity to Entity object
            entity.set_backend_entity(backend_entity)

        return self._scene

    # Unisis-only fields, used for synchronization/Unity etc., not passed to underlying physics engine
    _UNISIS_ONLY_CONFIG_KEYS = frozenset({"tags"})

    def _entity_to_config(self, entity: BaseEntity) -> Dict[str, Any]:
        """
        Convert Entity object to backend configuration dictionary.
        Unisis-only keys (e.g. tags) are excluded so the physics backend never sees them.
        """
        config = {
            "id": entity.id,
            "type": entity.type,
            "position": entity.position,
        }
        # Genesis forbids euler and quat together: pass only one (euler takes precedence)
        if getattr(entity, "euler", None) is not None:
            config["euler"] = entity.euler
        else:
            config["rotation"] = entity.rotation
        skip = self._UNISIS_ONLY_CONFIG_KEYS
        config.update(
            {k: v for k, v in entity.config.items() if k not in skip}
        )
        return config

    def build_scene(self, **kwargs) -> None:
        """
        Build scene

        Args:
            **kwargs: Build parameters. If not provided, will use last saved configuration
        """
        if not self._is_open:
            raise RuntimeError("Scene is not open. Call create_scene() first.")

        # If parameters are provided, update saved config; otherwise use saved config
        if kwargs:
            self._build_config = kwargs.copy()
        elif self._build_config is None:
            # If no saved config and no parameters provided, use empty dictionary
            self._build_config = {}

        if self._scene and hasattr(self._scene, "build"):
            self._scene.build(**self._build_config)
            self._is_built = True

    def step_scene(self, **kwargs) -> None:
        """
        Execute one simulation step

        Args:
            **kwargs: Step parameters
        """
        if not self._is_open or not self._scene:
            return

        # If scene is not built yet, build it first (using saved config)
        if not self._is_built:
            self.build_scene()

        # Execute simulation step
        if self._is_built:
            if hasattr(self._scene, "step"):
                self._scene.step(**kwargs)

    def close_scene(self) -> None:
        """
        Close scene (destroy Scene object)
        """
        if not self._is_open:
            return

        # Destroy Scene object
        if self._scene:
            if hasattr(self._scene, "close"):
                self._scene.close()
            elif hasattr(self._scene, "destroy"):
                self._scene.destroy()

        # Clean up state (but keep configs for reuse next time)
        self._scene = None
        self._backend = None
        self._is_open = False
        self._is_built = False
        self._backend_entities_map.clear()
        self._entities_map.clear()
        # Note: Do not clear _scene_config and _build_config, for reuse in next create_scene and build_scene

    def get_scene(self) -> Optional[Any]:
        """Get scene object"""
        return self._scene

    def is_open(self) -> bool:
        """Check if scene is open"""
        return self._is_open

    def is_built(self) -> bool:
        """Check if scene is built"""
        return self._is_built

    def get_backend_entity(self, entity_id: str) -> Optional[Any]:
        """
        Get backend entity object

        Args:
            entity_id: Entity ID

        Returns:
            Backend entity object or None
        """
        return self._backend_entities_map.get(entity_id)
