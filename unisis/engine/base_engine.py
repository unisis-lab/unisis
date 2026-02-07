"""
Base Backend interface.
Backends may optionally provide to_scene_kwargs and state/mesh collectors for Unity sync.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class BaseEngine(ABC):
    """Base Backend abstract class."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend name."""
        pass

    @abstractmethod
    def initialize(self, **kwargs) -> None:
        """
        Initialize Backend.

        Args:
            **kwargs: Initialization parameters
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if Backend is available."""
        pass

    @abstractmethod
    def create_scene(self, **kwargs) -> Any:
        """
        Create scene.

        Args:
            **kwargs: Scene creation parameters

        Returns:
            Scene object
        """
        pass

    @abstractmethod
    def create_entity(self, scene: Any, entity_config: dict) -> Any:
        """
        Create entity and add to scene.

        Args:
            scene: Scene object
            entity_config: Entity configuration dictionary

        Returns:
            Created entity object
        """
        pass

    # --- Optional: Unity sync and scene kwargs (default: no-op / None) ---

    def to_scene_kwargs(
        self,
        camera: Any = None,
        sim_options: Any = None,
        rigid_options: Any = None,
        show_viewer: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Convert Unisis config to backend create_scene kwargs.
        Override in backend; default returns only show_viewer and extra kwargs.
        """
        out = dict(kwargs)
        out["show_viewer"] = show_viewer
        return out

    def get_state_collector(self) -> Optional[Any]:
        """Return state collector for sync, or None if not supported."""
        return None

    def get_mesh_collector(self, project_root: Optional[str] = None) -> Optional[Any]:
        """Return mesh collector for sync, or None if not supported."""
        return None
