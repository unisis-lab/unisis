"""
Unisis main class
Unified simulation framework
"""

from typing import Any, Dict, Optional, Type

from unisis.engine import BaseEngine, GenesisEngine
from unisis.scene.entities import BaseEntity, GenesisEntity
from unisis.scene.manager import EntityManager, SceneManager


class Unisis:
    """
    Unisis unified simulation framework

    Entity and Scene are completely separated:
    - Adding/removing Entities only affects EntityManager, not directly affecting Scene
    - Scene has two states: open and close
    - When open: Create Scene object, load all Entities from EntityManager into Scene, then (optionally) execute build
    - When close: (Optionally) sync state from Scene objects back to Entities, then destroy Scene
    """

    def __init__(self, backend: str = "genesis"):
        """
        Initialize Unisis

        Args:
            backend: Backend engine name, currently supports 'genesis'
        """
        self._backend_name = backend
        self._backend: Optional[BaseEngine] = None
        self._initialized = False

        # Create corresponding backend instance and Entity class based on backend name
        entity_class: Type[BaseEntity]
        if backend == "genesis":
            # TODO: Do import Genesis Entity and Manager here.
            self._backend = GenesisEngine()
            entity_class = GenesisEntity
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        # Create EntityManager using the corresponding Entity class
        self._entity_manager = EntityManager(entity_class=entity_class)
        self._scene_manager = SceneManager()

    def initialize(self, **kwargs) -> None:
        """
        Initialize backend

        Args:
            **kwargs: Initialization parameters passed to backend
                     For Genesis, can pass parameters like backend=gs.cpu
        """
        if not self._backend:
            raise RuntimeError("Backend not set")

        if not self._backend.is_available():
            raise RuntimeError(f"Backend '{self._backend_name}' is not available")

        self._backend.initialize(**kwargs)
        self._initialized = True

    def open_scene(self, auto_build: bool = True, **kwargs) -> Any:
        """
        Open scene (create Scene object and add all Entities from EntityManager)

        Args:
            auto_build: Whether to automatically execute build
            **kwargs: Scene creation parameters. If not provided, will use last saved configuration

        Returns:
            Scene object

        Note:
            - Must provide scene creation parameters on first call
            - Subsequent calls can omit parameters, will automatically use last saved configuration
            - If new parameters are provided, will update saved configuration
        """
        if not self._backend:
            raise RuntimeError("Backend not initialized. Call initialize() first.")

        # Get all Entities from EntityManager
        entities = self._entity_manager.get_all_entities()

        scene = self._scene_manager.open_scene(self._backend, entities, **kwargs)
        if auto_build:
            self.build_scene()
        return scene

    def build_scene(self, sync_entity_pose: bool = True, **kwargs) -> None:
        """
        Build scene

        Args:
            sync_entity_pose: Whether to sync Entity state to backend after build, default True
            **kwargs: Build parameters. If not provided, will use last saved configuration

        Note:
            - Can provide build parameters on first call, parameters will be saved
            - Subsequent calls can omit parameters, will automatically use last saved configuration
            - If new parameters are provided, will update saved configuration
            - When sync_entity_pose is True, will sync all Entity positions and rotations to backend after build
        """
        # First execute backend Scene build
        self._scene_manager.build_scene(**kwargs)

        # If sync is enabled, call Entity's sync function to sync state to backend
        if sync_entity_pose:
            entities = self._entity_manager.get_all_entities()
            for entity in entities:
                # Directly call Entity's sync method to sync to backend, without updating Entity internal state
                entity.sync_to_backend()

    def step_scene(self, **kwargs) -> None:
        """
        Execute one step of scene simulation

        Args:
            **kwargs: Step parameters
        """
        self._scene_manager.step_scene(**kwargs)

    def add_entity(self, entity_config: Dict[str, Any]) -> BaseEntity:
        """
        Add entity to EntityManager (does not directly affect Scene)

        Adding/removing Entities does not directly affect Scene. Need to call open_scene() to load Entities into Scene.

        Args:
            entity_config: Entity configuration dictionary
                - id: Entity unique identifier (optional, auto-generated if not provided)
                - type: Entity type ('plane', 'box', 'sphere', 'cylinder', 'mjcf', 'urdf')
                - size: Size [x, y, z] (only valid for box)
                - radius: Radius (only valid for sphere/cylinder)
                - height: Height (only valid for cylinder)
                - position: Initial position [x, y, z], default [0, 0, 0]
                - rotation: Initial rotation (quaternion) [w, x, y, z], default [1, 0, 0, 0]
                - velocity: Initial velocity [vx, vy, vz], default [0, 0, 0]
                - file: File path (only valid for mjcf/urdf)
                - Any other custom parameters will be passed to backend morph constructors

        Returns:
            Added Entity object

        Example:
            # Add entity to EntityManager (does not directly affect Scene)
            ground = sim.add_entity({'type': 'plane', 'position': [0, 0, 0]})
            box = sim.add_entity({'type': 'box', 'size': [0.1, 0.1, 0.1], 'position': [0, 0, 1.0]})
            
            # Add entity with custom parameters
            box_with_custom = sim.add_entity({
                'type': 'box', 
                'size': [0.1, 0.1, 0.1], 
                'position': [0, 0, 1.0],
                'custom_param': 'value'  # Will be passed to gs.morphs.Box()
            })

            # When opening Scene, these Entities will be loaded into Scene
            sim.open_scene(auto_build=True)
        """
        return self._entity_manager.add_entity(entity_config)

    def remove_entity(self, entity_id: str) -> None:
        """
        Remove entity from EntityManager (does not directly affect Scene)

        Adding/removing Entities does not directly affect Scene. If Scene is already open, need to close Scene first, then reopen to see changes.

        Args:
            entity_id: Entity ID

        Example:
            sim.remove_entity('entity_0')
        """
        if not self._entity_manager.has_entity(entity_id):
            raise ValueError(f"Entity with id '{entity_id}' does not exist")

        self._entity_manager.remove_entity(entity_id)

    def get_entity(self, entity_id: str) -> Optional[BaseEntity]:
        """
        Get Entity object

        Args:
            entity_id: Entity ID

        Returns:
            Entity object or None
        """
        return self._entity_manager.get_entity(entity_id)

    def close_scene(self, sync_state: bool = True) -> None:
        """
        Close scene (destroy Scene object)

        Args:
            sync_state: Whether to sync state from Scene objects back to Entities in EntityManager before closing
        """
        if sync_state:
            self.sync_entities_from_scene()
        self._scene_manager.close_scene()
        entities = self._entity_manager.get_all_entities()
        for entity in entities:
            entity.set_backend_entity(None)

    def get_scene(self) -> Optional[Any]:
        """Get scene object"""
        return self._scene_manager.get_scene()

    def is_scene_open(self) -> bool:
        """Check if scene is open"""
        return self._scene_manager.is_open()

    def is_scene_built(self) -> bool:
        """Check if scene is built"""
        return self._scene_manager.is_built()

    def is_initialized(self) -> bool:
        """Check if initialized"""
        if not self._backend:
            return False
        return (
            self._backend.is_initialized()
            if hasattr(self._backend, "is_initialized")
            else self._initialized
        )

    def get_backend(self) -> Optional[BaseEngine]:
        """Get backend instance"""
        return self._backend

    def get_entity_manager(self) -> EntityManager:
        """Get entity manager"""
        return self._entity_manager

    def get_scene_manager(self) -> SceneManager:
        """Get scene manager"""
        return self._scene_manager

    def sync_entities_from_scene(self) -> None:
        """
        Update Entity state in EntityManager from Scene object state

        This method can be called while Scene is running to sync state.
        """
        if not self._scene_manager.is_open():
            return

        entities = self._entity_manager.get_all_entities()
        for entity in entities:
            entity.update_from_backend()
