from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Type

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
    _dict_to_rigid_options_config,
    _dict_to_sim_options_config,
    load_default,
)
from unisis.utils import resolve_asset_path_preset
from unisis.validation.spec import load_scene_yaml


@dataclass(slots=True)
class BaseEnvConfig:
    backend: str = "genesis"
    device: Device = Device.CPU
    genesis_precision: str | None = "64"
    genesis_init_kwargs: dict[str, Any] = field(default_factory=dict)
    show_viewer: bool = False
    enable_unity_sync: bool = False
    auto_add_ground: bool = True
    dt: float = 0.002
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    camera_pos: tuple[float, float, float] = (3.5, 0.0, 2.5)
    camera_lookat: tuple[float, float, float] = (0.0, 0.0, 0.5)
    camera_fov: float = 40.0
    max_fps: int = 60
    recording_fps: float = 60.0
    recording_camera_res: tuple[int, int] = (1280, 720)
    recording_camera_pos: tuple[float, float, float] | None = None
    recording_camera_lookat: tuple[float, float, float] | None = None
    recording_camera_fov: float | None = None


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
        self.sensor_handles_by_name: dict[str, str] = {}
        self.robot_adapter: Any | None = None
        self.robots_by_name: dict[str, Any] = {}
        self.robot_adapters_by_name: dict[str, Any] = {}
        self._step_dt_seconds = float(self.config.dt)
        self._recording_camera_handle: str | None = None
        self._recording_camera_config: dict[str, Any] | None = None
        self._is_recording = False
        self._recording_render_interval = 1
        self._recording_step_counter = 0

    def initialize(self) -> None:
        """Initialize the underlying Unisis simulator and optional sync service."""
        if self._initialized:
            return
        init_kwargs: dict[str, Any] = {}
        if self.config.backend == "genesis":
            if self.config.genesis_precision is not None:
                init_kwargs["precision"] = self.config.genesis_precision
            init_kwargs.update(self.config.genesis_init_kwargs)
        self.sim.initialize(**init_kwargs)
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

        sim_options = SimOptionsConfig(
            dt=self.config.dt,
            gravity=self.config.gravity,
        )
        self.sim.create_scene(
            auto_build=False,
            camera=CameraConfig(
                camera_pos=self.config.camera_pos,
                camera_lookat=self.config.camera_lookat,
                camera_fov=self.config.camera_fov,
                max_FPS=self.config.max_fps,
            ),
            sim_options=sim_options,
            rigid_options=RigidOptionsConfig(),
            show_viewer=self.config.show_viewer,
            enable_unity_sync=self.config.enable_unity_sync,
        )
        self._recording_camera_handle = self._try_add_recording_camera()
        self._scene_created = True
        self._step_dt_seconds = float(sim_options.dt)

        if auto_build:
            self.build_scene()

    def _resolve_scene_entity_config(
        self,
        entity_config: dict[str, Any],
        *,
        bundle_dir: Path,
        project_root: str | None,
    ) -> dict[str, Any]:
        resolved = dict(entity_config)
        preset = resolved.pop("file_preset", None)
        if preset:
            resolved["file"] = resolve_asset_path_preset(
                str(preset), project_root=project_root
            )
        file_path = resolved.get("file")
        if isinstance(file_path, str):
            candidate = Path(file_path).expanduser()
            if not candidate.is_absolute():
                bundle_candidate = (bundle_dir / candidate).resolve()
                if bundle_candidate.exists():
                    resolved["file"] = str(bundle_candidate)
        if resolved.get("type") == "mjcf" and "file" not in resolved:
            raise ValueError(
                f"Entity {resolved.get('id') or resolved.get('name')}: "
                "mjcf needs file or file_preset"
            )
        return resolved

    def _strip_yaml_only_entity_fields(self, config: dict[str, Any]) -> dict[str, Any]:
        yaml_only_keys = {"robot", "robot_adapter", "robot_adapter_kwargs"}
        return {k: v for k, v in config.items() if k not in yaml_only_keys}

    def _resolve_robot_adapter_cls(self, config: dict[str, Any]) -> Type[Any]:
        from .adapter import GenesisFrankaAdapter, NewtonFrankaAdapter

        def _resolve_franka_adapter() -> Type[Any]:
            if self.config.backend == "newton":
                return NewtonFrankaAdapter
            if self.config.backend == "genesis":
                return GenesisFrankaAdapter
            raise ValueError(
                f"Backend {self.config.backend!r} does not have a Franka synthesis adapter."
            )

        adapter_name = config.get("robot_adapter")
        if adapter_name is not None:
            adapter_key = str(adapter_name).strip().lower()
            if adapter_key in {"franka", "panda"}:
                return _resolve_franka_adapter()
            if adapter_key in {"genesis_franka", "genesis_panda"}:
                return GenesisFrankaAdapter
            if adapter_key in {"newton_franka", "newton_panda"}:
                return NewtonFrankaAdapter
            raise ValueError(
                f"Unsupported robot_adapter {adapter_name!r} for "
                f"{config.get('id') or config.get('name')!r}"
            )

        candidates = [
            str(config.get("id", "")),
            str(config.get("name", "")),
            str(config.get("file", "")),
            str(config.get("file_preset", "")),
        ]
        marker = " ".join(candidates).lower()
        if "franka" in marker or "panda" in marker:
            return _resolve_franka_adapter()

        raise ValueError(
            "robot: true requires a known adapter. "
            "Set robot_adapter: franka, or use an id/name/file containing "
            "'franka' or 'panda'."
        )

    def _register_yaml_entity(self, entity_config: dict[str, Any]) -> Any:
        if bool(entity_config.get("robot", False)):
            adapter_cls = self._resolve_robot_adapter_cls(entity_config)
            adapter_kwargs = entity_config.get("robot_adapter_kwargs")
            if adapter_kwargs is not None and not isinstance(adapter_kwargs, dict):
                raise ValueError("robot_adapter_kwargs must be a mapping when provided")
            entity = self.add_robot(
                self._strip_yaml_only_entity_fields(entity_config),
                adapter_cls=adapter_cls,
                adapter_kwargs=dict(adapter_kwargs or {}),
                set_as_default=self.robot_adapter is None,
            )
        else:
            entity = self.add_entity(self._strip_yaml_only_entity_fields(entity_config))
        return entity

    def _camera_config_from_yaml(self, raw: dict[str, Any]) -> CameraConfig:
        camera_raw = raw.get("camera") or {}
        return CameraConfig(
            camera_pos=tuple(camera_raw.get("camera_pos", self.config.camera_pos))[:3],
            camera_lookat=tuple(
                camera_raw.get("camera_lookat", self.config.camera_lookat)
            )[:3],
            camera_fov=float(camera_raw.get("camera_fov", self.config.camera_fov)),
            max_FPS=int(camera_raw.get("max_FPS", self.config.max_fps)),
            res=tuple(camera_raw["res"])[:2]
            if isinstance(camera_raw.get("res"), list) and len(camera_raw["res"]) == 2
            else None,
            show_fps=bool(camera_raw.get("show_fps", True)),
        )

    def _sim_options_config_from_yaml(self, raw: dict[str, Any]) -> SimOptionsConfig:
        sim_raw = raw.get("sim_options") or {}
        sim_cfg = _dict_to_sim_options_config(sim_raw)
        sim_cfg.dt = float(sim_raw.get("dt", self.config.dt))
        gravity = sim_raw.get("gravity", self.config.gravity)
        sim_cfg.gravity = tuple(gravity)[:3]
        return sim_cfg

    def get_sim_dt_seconds(self) -> float:
        """Return the active scene step size in seconds."""
        return float(self._step_dt_seconds)

    def get_sim_dt_milliseconds(self) -> float:
        """Return the active scene step size in milliseconds."""
        return self.get_sim_dt_seconds() * 1000.0

    def milliseconds_to_steps(self, duration_ms: float | int) -> int:
        """Convert a requested duration in milliseconds to backend sim steps."""
        duration_ms = float(duration_ms)
        if duration_ms < 0.0:
            raise ValueError("duration_ms must be non-negative.")
        if duration_ms == 0.0:
            return 0
        dt_ms = self.get_sim_dt_milliseconds()
        if dt_ms <= 0.0:
            raise RuntimeError("Simulation dt must be positive.")
        return max(1, int(math.ceil(duration_ms / dt_ms)))

    def _rigid_options_config_from_yaml(
        self, raw: dict[str, Any]
    ) -> RigidOptionsConfig:
        return _dict_to_rigid_options_config(raw.get("rigid_options"))

    def load_scene_from_yaml(
        self,
        yaml_path: str | Path,
        *,
        auto_build: bool = True,
        project_root: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """
        Load a scene YAML, register entities, create the scene, attach sensors,
        and optionally build it.

        The YAML may be a pure scene document or a bundle containing a top-level
        ``scene:`` block. Relative entity ``file`` paths are resolved against the
        YAML file location; ``file_preset`` is resolved with ``project_root``.
        """
        if self._scene_created:
            raise RuntimeError("Scene has already been created for this env.")
        if not self._initialized:
            self.initialize()

        path = Path(yaml_path).expanduser().resolve()
        scene_spec = load_scene_yaml(path)
        raw = scene_spec.raw
        pr = project_root or raw.get("project_root")

        entities_by_id: dict[str, Any] = {}
        has_ground = False
        for entity_cfg in raw.get("entities", []):
            resolved_cfg = self._resolve_scene_entity_config(
                dict(entity_cfg), bundle_dir=path.parent, project_root=pr
            )
            entity = self._register_yaml_entity(resolved_cfg)
            entities_by_id[entity.id] = entity
            if entity.type == "plane":
                has_ground = True

        if self.config.auto_add_ground and not has_ground:
            ground = self.add_ground()
            entities_by_id[ground.id] = ground

        create_kwargs = dict(raw.get("create_scene") or {})
        create_kwargs.pop("auto_build", None)
        yaml_show_viewer = bool(
            create_kwargs.pop("show_viewer", self.config.show_viewer)
        )
        yaml_enable_unity = bool(
            create_kwargs.pop("enable_unity_sync", self.config.enable_unity_sync)
        )

        sim_options = self._sim_options_config_from_yaml(raw)
        self.sim.create_scene(
            auto_build=False,
            camera=self._camera_config_from_yaml(raw),
            sim_options=sim_options,
            rigid_options=self._rigid_options_config_from_yaml(raw),
            show_viewer=yaml_show_viewer,
            enable_unity_sync=yaml_enable_unity,
            **create_kwargs,
        )
        self._recording_camera_handle = self._try_add_recording_camera()
        self._scene_created = True
        self._step_dt_seconds = float(sim_options.dt)

        sensor_handles: dict[str, str] = {}
        for sensor in raw.get("sensors", []):
            entity_id = str(sensor["entity_id"])
            entity = self.sim.get_entity(entity_id)
            if entity is None:
                raise ValueError(f"Sensor references unknown entity_id {entity_id!r}")
            handle = self.sim.add_entity_sensor(entity, dict(sensor["config"]))
            alias = sensor.get("alias")
            if alias is not None:
                sensor_handles[str(alias)] = handle
                self.sensor_handles_by_name[str(alias)] = handle

        if auto_build:
            self.build_scene(sync_entity_pose=bool(raw.get("sync_entity_pose", True)))

        return entities_by_id, sensor_handles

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
        entity_id = config_without_name.get("id")
        if entity_id and str(entity_id) not in self.entities_by_name:
            self.entities_by_name[str(entity_id)] = entity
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
        name = str(
            config.get(
                "name",
                config.get("id", f"robot_{len(self.robots_by_name)}"),
            )
        )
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

    def _get_recording_camera_config(self) -> dict[str, Any]:
        return {
            "pos": self.config.recording_camera_pos or self.config.camera_pos,
            "lookat": self.config.recording_camera_lookat or self.config.camera_lookat,
            "res": self.config.recording_camera_res,
            "fov": self.config.recording_camera_fov or self.config.camera_fov,
            "output": ("rgb",),
            "GUI": False,
        }

    def _try_add_recording_camera(self) -> str | None:
        self._recording_camera_config = self._get_recording_camera_config()
        try:
            return self.sim.add_scene_camera(self._recording_camera_config)
        except (NotImplementedError, RuntimeError) as exc:
            warnings.warn(
                f"Recording camera is unavailable for this environment: {exc}",
                UserWarning,
                stacklevel=2,
            )
            self._recording_camera_config = None
            return None

    def get_recording_fps(self) -> float:
        """Return the target video FPS used for recording output."""
        fps = float(self.config.recording_fps)
        if fps <= 0.0:
            raise RuntimeError("Recording FPS must be positive.")
        return fps

    def start_recording(self) -> None:
        """Start recording video frames from the environment recording camera."""
        if not self._scene_built:
            raise RuntimeError("Scene has not been built yet.")
        if self._is_recording:
            return
        if self._recording_camera_handle is None:
            raise RuntimeError("Recording camera has not been created.")
        stored = getattr(self.sim, "_sensor_handles", {}).get(
            self._recording_camera_handle
        )
        if not stored:
            raise RuntimeError("Recording camera backend is not available.")
        camera = stored[0]
        if not hasattr(camera, "start_recording") or not hasattr(camera, "render"):
            raise NotImplementedError(
                f"Backend '{self.config.backend}' recording is not supported by the recording camera."
            )
        dt = self.get_sim_dt_seconds()
        if dt <= 0.0:
            raise RuntimeError("Simulation dt must be positive.")
        self._recording_render_interval = max(
            1, int(round(1.0 / (self.get_recording_fps() * dt)))
        )
        self._recording_step_counter = 0
        camera.start_recording()
        self._is_recording = True

    def stop_recording(
        self,
        save_to_filename: str | Path,
        *,
        fps: float | None = None,
    ) -> None:
        """Stop recording and save the video to disk."""
        if not self._is_recording:
            raise RuntimeError("Recording has not been started.")
        if self._recording_camera_handle is None:
            raise RuntimeError("Recording camera has not been created.")
        stored = getattr(self.sim, "_sensor_handles", {}).get(
            self._recording_camera_handle
        )
        if not stored:
            raise RuntimeError("Recording camera backend is not available.")
        camera = stored[0]
        if not hasattr(camera, "stop_recording"):
            raise NotImplementedError(
                f"Backend '{self.config.backend}' recording is not supported by the recording camera."
            )
        output_path = Path(save_to_filename).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        camera.stop_recording(
            save_to_filename=str(output_path),
            fps=float(fps if fps is not None else self.get_recording_fps()),
        )
        self._is_recording = False
        self._recording_step_counter = 0

    def build_scene(self, **kwargs: Any) -> None:
        """Build the scene and then run adapter-specific robot configuration."""
        if not self._scene_created:
            raise RuntimeError("Scene has not been created yet.")
        self.sim.build_scene(**kwargs)
        self.configure_robots()
        self._scene_built = True

    def step(self, duration_ms: float | int | None = None) -> None:
        """Advance the simulation once by default, or for the requested milliseconds."""
        if not self._scene_built:
            raise RuntimeError("Scene has not been built yet.")
        if duration_ms is None:
            steps = 1
        else:
            steps = self.milliseconds_to_steps(duration_ms)
        for _ in range(steps):
            self.sim.step()
            if self._is_recording and self._recording_camera_handle is not None:
                self._recording_step_counter += 1
                stored = getattr(self.sim, "_sensor_handles", {}).get(
                    self._recording_camera_handle
                )
                if (
                    stored
                    and hasattr(stored[0], "render")
                    and self._recording_step_counter % self._recording_render_interval
                    == 0
                ):
                    stored[0].render()

    def reset(self) -> None:
        """Override to implement task-specific reset logic."""

    def close(self) -> None:
        """Close the active scene and stop sync if it is enabled."""
        self._is_recording = False
        self._recording_step_counter = 0
        self._recording_camera_handle = None
        self._recording_camera_config = None
        if self.sim.is_scene_open():
            self.sim.close_scene()
        self._scene_created = False
        self._scene_built = False
        self.sensor_handles_by_name.clear()
        if self.config.enable_unity_sync:
            self.sim.stop_sync()

    def __enter__(self) -> "UnisisBaseEnv":
        self.create_scene(auto_build=True)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
