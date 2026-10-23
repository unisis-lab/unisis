"""Newton RGB camera / tactile adapters (noop until physics sensors are implemented)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from unisis.engine.sensor_compat import (
    UnisisNoopSensor,
    empty_camera_output,
    empty_tactile_output,
)


def create_entity_camera(
    scene: Any,
    entity: Any,
    config: Dict[str, Any],
    *,
    entity_idx: Optional[int] = None,
    link_idx_local: Optional[int] = None,
    gs: Any = None,
) -> Any:
    """Register a no-op entity camera handle (Unity PiP still uses Unisis config)."""
    del scene, entity, config, entity_idx, link_idx_local, gs
    return UnisisNoopSensor(
        kind="entity_camera", reason="newton entity camera unsupported"
    )


def read_entity_camera(backend_sensor: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    del backend_sensor, config
    return empty_camera_output()


def create_scene_camera(scene: Any, config: Dict[str, Any]) -> Any:
    del scene, config
    return UnisisNoopSensor(
        kind="scene_camera", reason="newton scene camera unsupported"
    )


def read_scene_camera(backend_camera: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    del backend_camera, config
    return empty_camera_output()


def create_entity_tactile(
    scene: Any,
    entity: Any,
    config: Dict[str, Any],
    *,
    entity_idx: Optional[int] = None,
    link_idx_local: Optional[int] = None,
    gs: Any = None,
) -> Any:
    del scene, entity, config, entity_idx, link_idx_local, gs
    return UnisisNoopSensor(kind="tactile", reason="newton tactile unsupported")


def read_entity_tactile(backend_sensor: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    del backend_sensor, config
    return empty_tactile_output()
