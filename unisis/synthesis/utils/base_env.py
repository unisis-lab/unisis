from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Type

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
    load_default,
)


@dataclass(slots=True)
class BaseEnvConfig:
    backend: str = "genesis"
    device: Device = Device.GPU
    show_viewer: bool = False
    enable_unity_sync: bool = False
    auto_add_ground: bool = True
    dt: float = 0.002
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    camera_pos: tuple[float, float, float] = (3.5, 0.0, 2.5)
    camera_lookat: tuple[float, float, float] = (0.0, 0.0, 0.5)
    camera_fov: float = 40.0
    max_fps: int = 60


class UnisisBaseEnv:
    """
    Minimal base class for task environments built on top of Unisis.

    Subclasses are expected to override:
    - setup_robots(): register robots with add_robot(...)
    - setup_entities(): add task objects, sensors, and other scene content
    - reset(): implement task-specific reset behavior when needed
    """

    def __init__(self, config: BaseEnvConfig | None = None) -> None:
        self.config = config or BaseEnvConfig()
        default_cfg = load_default()
        service = default_cfg["service"] if self.config.enable_unity_sync else None

        self.sim = Unisis(
            backend=self.config.backend,
            service=service,
            device=self.config.device,
        )
        self._initialized = False
        self._scene_created = False
        self._scene_built = False
        self.entities_by_name: dict[str, Any] = {}
        self.robot_adapter: Any | None = None
        self.robots_by_name: dict[str, Any] = {}
        self.robot_adapters_by_name: dict[str, Any] = {}

    def initialize(self) -> None:
        """Initialize the underlying Unisis simulator and optional sync service."""
        if self._initialized:
            return
        self.sim.initialize()
        if self.config.enable_unity_sync:
            self.sim.start_sync()
        self._initialized = True

    def create_scene(self, auto_build: bool = True) -> None:
        """Create the scene, register robots/entities, and optionally build it."""
        if not self._initialized:
            self.initialize()

        if self.config.auto_add_ground:
            self.add_ground()

        self.setup_robots()
        self.setup_entities()

        self.sim.create_scene(
            auto_build=False,
            camera=CameraConfig(
                camera_pos=self.config.camera_pos,
                camera_lookat=self.config.camera_lookat,
                camera_fov=self.config.camera_fov,
                max_FPS=self.config.max_fps,
            ),
            sim_options=SimOptionsConfig(
                dt=self.config.dt,
                gravity=self.config.gravity,
            ),
            rigid_options=RigidOptionsConfig(),
            show_viewer=self.config.show_viewer,
            enable_unity_sync=self.config.enable_unity_sync,
        )
        self._scene_created = True

        if auto_build:
            self.build_scene()

    def setup_entities(self) -> None:
        """Override to add task objects, sensors, and other non-robot scene content."""

    def setup_robots(self) -> None:
        """Override to register one or more robots via add_robot(...)."""

    def add_ground(self) -> Any:
        """Add a default ground plane to the scene definition."""
        return self.sim.add_entity({"type": "plane", "position": [0, 0, 0]})

    def add_entity(self, config: dict[str, Any]) -> Any:
        """Register a non-robot entity and index it by its optional name."""
        config_without_name = dict(config)
        name = config_without_name.pop("name", None)
        entity = self.sim.add_entity(config_without_name)
        if name:
            self.entities_by_name[str(name)] = entity
        return entity

    def get_entity(self, name: str) -> Any | None:
        return self.entities_by_name.get(name)

    def add_robot(
        self,
        config: dict[str, Any],
        *,
        adapter_cls: Type[Any],
        adapter_kwargs: dict[str, Any] | None = None,
        set_as_default: bool = True,
    ) -> Any:
        """Register a robot entity, create its adapter, and optionally mark it as default."""
        robot_entity = self.add_entity(config)
        name = str(config.get("name", f"robot_{len(self.robots_by_name)}"))
        adapter = adapter_cls(robot_entity, **(adapter_kwargs or {}))
        self.robots_by_name[name] = robot_entity
        self.robot_adapters_by_name[name] = adapter

        if set_as_default:
            self.robot = robot_entity
            self.robot_adapter = adapter

        return robot_entity

    def get_robot(self, name: str | None = None) -> Any | None:
        """Return the default robot or a named robot if available."""
        if name is None:
            return getattr(self, "robot", None)
        return self.robots_by_name.get(name)

    def get_robot_adapter(self, name: str | None = None) -> Any | None:
        """Return the default robot adapter or a named adapter if available."""
        if name is None:
            return self.robot_adapter
        return self.robot_adapters_by_name.get(name)

    def require_entity(self, name: str) -> Any:
        """Return a named entity or raise if it has not been registered."""
        entity = self.get_entity(name)
        if entity is None:
            raise KeyError(
                f"Entity '{name}' was not found. Add it with a 'name' field or register it in env.entities_by_name."
            )
        return entity

    def resolve_backend_entity(self, entity: Any) -> Any:
        """Return the backend-bound entity when available, otherwise the wrapper itself."""
        backend_entity = getattr(entity, "backend_entity", None)
        return backend_entity if backend_entity is not None else entity

    def require_robot_adapter(self) -> Any:
        """Return the default robot adapter or raise if no default robot is registered."""
        if self.robot_adapter is not None:
            return self.robot_adapter
        raise AttributeError(
            "This operation requires env.robot_adapter to be set to a RobotAdapter instance."
        )

    def require_robot(self, name: str | None = None) -> Any:
        """Return a robot handle or raise if the requested robot is missing."""
        robot = self.get_robot(name)
        if robot is not None:
            return robot
        raise KeyError(
            "This operation requires a registered robot. "
            "Register one with add_robot(...)."
        )

    def configure_robots(self) -> None:
        """Apply robot-specific post-build configuration through each adapter."""
        for adapter in self.robot_adapters_by_name.values():
            if hasattr(adapter, "configure_robot"):
                adapter.configure_robot()

    def build_scene(self, **kwargs: Any) -> None:
        """Build the scene and then run adapter-specific robot configuration."""
        if not self._scene_created:
            raise RuntimeError("Scene has not been created yet.")
        self.sim.build_scene(**kwargs)
        self.configure_robots()
        self._scene_built = True

    def step(self, steps: int = 1) -> None:
        """Advance the simulation for the requested number of steps."""
        if not self._scene_built:
            raise RuntimeError("Scene has not been built yet.")
        for _ in range(steps):
            self.sim.step()

    def reset(self) -> None:
        """Override to implement task-specific reset logic."""

    def close(self) -> None:
        """Close the active scene and stop sync if it is enabled."""
        if self.sim.is_scene_open():
            self.sim.close_scene()
        if self.config.enable_unity_sync:
            self.sim.stop_sync()

    def __enter__(self) -> "UnisisBaseEnv":
        self.create_scene(auto_build=True)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
