"""
Abstract interfaces for state and mesh collectors.
Backends implement these; sync layer uses the interface only.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class IStateCollector(ABC):
    """Abstract state collector: scene state -> unified dict for client sync."""

    def get_entities_refs(self, scene: Any) -> List[Any]:
        """Return list of entities to sync from scene. Override in backend impl (server uses this, not scene.entities)."""
        entities = getattr(scene, "entities", None)
        if entities is None:
            return []
        return self.filter_rigid_entities(entities)

    @abstractmethod
    def filter_rigid_entities(self, entities: Any) -> List[Any]:
        """Return list of entities that need state sync (rigid/robot)."""
        pass

    @abstractmethod
    def collect_state(
        self,
        scene: Any,
        entities_refs: Optional[List[Any]] = None,
        entity_tags_map: Optional[Dict[int, List[str]]] = None,
        entity_names_map: Optional[Dict[int, str]] = None,
        entity_color_map: Optional[Dict[int, List[float]]] = None,
    ) -> Dict[str, Any]:
        """Collect scene state to a unified dict (timestamp, frame_id, entities)."""
        pass

    @abstractmethod
    def serialize(self, state: Dict[str, Any]) -> str:
        """Serialize state dict to string (e.g. JSON)."""
        pass

    def get_entity_position(self, scene: Any, entity_idx: int) -> Optional[List[float]]:
        """Get world position [x,y,z] for an entity by backend index. Optional for handlers (e.g. target tracking)."""
        return None


class IMeshCollector(ABC):
    """Abstract mesh collector: entity -> mesh data and file export for client."""

    @property
    @abstractmethod
    def project_root(self) -> str:
        """Project root path for saving mesh files."""
        pass

    @abstractmethod
    def is_mesh_entity(self, entity: Any) -> bool:
        """Return True if entity has mesh data to send."""
        pass

    @abstractmethod
    def collect_mesh_data(self, entity: Any) -> Dict[str, Any]:
        """Collect mesh data for entity (links, geoms, etc.)."""
        pass

    @abstractmethod
    def save_to_file(self, mesh_data: Dict[str, Any]) -> tuple:
        """Save mesh data to file; return (absolute_path, relative_path)."""
        pass

    @abstractmethod
    def create_file_message(
        self, mesh_data: Dict[str, Any], file_path: str, relative_path: str
    ) -> Dict[str, Any]:
        """Build message dict for client (path, url, etc.)."""
        pass
