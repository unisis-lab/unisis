"""
Base Backend interface
"""

from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseEngine(ABC):
    """Base Backend abstract class"""

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend name"""
        pass

    @abstractmethod
    def initialize(self, **kwargs) -> None:
        """
        Initialize Backend

        Args:
            **kwargs: Initialization parameters
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if Backend is available"""
        pass

    @abstractmethod
    def create_scene(self, **kwargs) -> Any:
        """
        Create scene

        Args:
            **kwargs: Scene creation parameters

        Returns:
            Scene object
        """
        pass

    @abstractmethod
    def create_entity(self, scene: Any, entity_config: dict) -> Any:
        """
        Create entity and add to scene

        Args:
            scene: Scene object
            entity_config: Entity configuration dictionary

        Returns:
            Created entity object
        """
        pass
