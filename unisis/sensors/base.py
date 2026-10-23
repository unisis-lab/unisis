"""Camera adapter protocol for Unisis physics backends."""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, runtime_checkable


@runtime_checkable
class CameraAdapter(Protocol):
    """Per-backend RGB camera create/read (entity-attached and scene-level)."""

    def create_entity_camera(
        self,
        scene: Any,
        entity: Any,
        config: Dict[str, Any],
        *,
        entity_idx: Optional[int] = None,
        link_idx_local: Optional[int] = None,
        gs: Any = None,
    ) -> Any:
        """Create an entity-attached camera; return backend sensor handle."""
        ...

    def read_entity_camera(
        self, backend_sensor: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Read entity camera frame as ``{\"rgb\": ..., \"depth\": ...}``."""
        ...

    def create_scene_camera(self, scene: Any, config: Dict[str, Any]) -> Any:
        """Create a scene-level camera; return backend camera handle."""
        ...

    def read_scene_camera(
        self, backend_camera: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Read scene camera frame as ``{\"rgb\": ..., \"depth\": ...}``."""
        ...
