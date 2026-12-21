"""
Base Backend interface.
Backends may optionally provide to_scene_kwargs and state/mesh collectors for Unity sync.
"""

import os
import warnings
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union


class NumericalInstabilityError(RuntimeError):
    """Raised when a physics solver produces NaN/Inf state during stepping."""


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

    def add_entity_sensor(self, scene: Any, entity: Any, config: Dict[str, Any]) -> Any:
        """
        Add a sensor (e.g. camera) attached to an entity link. Call after create_scene, before build_scene.
        entity: Unisis BaseEntity with backend_entity set; config["link"] is link name.
        Returns backend sensor object (stored by Unisis; used in get_sensor_output).
        """
        raise NotImplementedError("add_entity_sensor not implemented for this backend")

    def get_sensor_output(
        self, scene: Any, backend_sensor: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Get current frame from sensor. Returns dict with "rgb" (H,W,3) and optionally "depth" (H,W).
        """
        raise NotImplementedError("get_sensor_output not implemented for this backend")

    def add_scene_camera(self, scene: Any, config: Dict[str, Any]) -> Any:
        """
        Add a scene-level camera (headless, for rendering). Call after build_scene.
        Returns backend camera object. Use get_scene_camera_output to get frames.
        """
        raise NotImplementedError("add_scene_camera not implemented for this backend")

    def get_scene_camera_output(
        self, scene: Any, backend_camera: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Get current frame from scene camera. Returns dict with rgb and optionally depth."""
        raise NotImplementedError(
            "get_scene_camera_output not implemented for this backend"
        )

    def clear_scene_residual_state(self, scene: Any) -> None:
        """
        Clear residual physics state in the scene so that after reset_scene()
        the next step does not apply leftover state. Called by Unisis.reset_scene()
        after restoring entity pose/velocity. Override in backends that keep
        per-step state such as:
        - External forces/torques (e.g. apply_links_external_force buffers)
        - Contact/constraint impulses that persist one step
        - Actuator or solver internal caches that would otherwise use pre-reset
          values on the first step after reset
        Default: no-op.
        """
        pass

    def save_checkpoint(self, scene: Any, path: Union[str, os.PathLike]) -> None:
        """
        Persist full backend physics state to a file.
        Override in backends that support checkpointing (e.g. Genesis Scene).
        """
        raise NotImplementedError(
            f"{self.name} backend does not support scene checkpoints"
        )

    def load_checkpoint(
        self, scene: Any, path: Union[str, os.PathLike]
    ) -> Optional[int]:
        """
        Restore backend physics state in place and optionally return its step index.
        Override in backends that support checkpointing (e.g. Genesis Scene).
        """
        raise NotImplementedError(
            f"{self.name} backend does not support scene checkpoints"
        )

    def get_backend_state(self, scene: Any) -> Any:
        """
        Return the current in-memory backend physics state (e.g. Genesis SimState).
        Override in backends that support scene state get/reset.
        """
        raise NotImplementedError(
            f"{self.name} backend does not support in-memory backend state"
        )

    def reset_backend_state(
        self,
        scene: Any,
        state: Any = None,
        *,
        envs_idx: Any = None,
    ) -> None:
        """
        Reset backend physics to *state*, or to the backend's registered initial state.
        Override in backends that support scene state get/reset.
        """
        raise NotImplementedError(
            f"{self.name} backend does not support in-memory backend state"
        )

    def capture_control_snapshot(
        self,
        scene: Any,
        entity_manager: Any,
    ) -> dict[str, list[float]] | None:
        """Capture per-robot DOF control forces for backend-state restore."""
        del scene, entity_manager
        warnings.warn(
            f"{self.name} backend: control snapshot is not implemented; "
            "only physics will be restored from get_backend_state().",
            UserWarning,
            stacklevel=2,
        )
        return None

    def restore_control_snapshot(
        self,
        scene: Any,
        entity_manager: Any,
        snapshot: dict[str, list[float]] | None,
    ) -> None:
        """Restore control forces captured by capture_control_snapshot."""
        del scene, entity_manager
        if not snapshot:
            return
        warnings.warn(
            f"{self.name} backend: control snapshot restore is not implemented; "
            "robot control forces were not restored.",
            UserWarning,
            stacklevel=2,
        )
