from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Type

import numpy as np
import yaml

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
    dict_to_rigid_options_config,
    dict_to_sim_options_config,
    load_default,
)
from unisis.scene.position import resolve_position_in_entity_config
from unisis.synthesis.env.base_env_recording import (  # noqa: F401
    _axis_angle_to_rotmat,
    _BaseEnvRecordingMixin,
    _get_default_open_width,
    _get_gripper_opening,
    _normalize_quat_wxyz,
    _quat_to_rotmat_wxyz,
    _rotmat_to_quat_wxyz,
    _to_numpy_action,
)
from unisis.utils import resolve_asset_path_preset
from unisis.validation.scene import (
    normalize_scene_sensor_entry,
    resolve_entity_mesh_file,
    resolve_entity_surface_texture_files,
)
from unisis.validation.scene_cache import (
    try_export_offline_scene_manifest_after_materialize,
)
from unisis.validation.unity_scene_client import apply_unity_scene_client_settings


def pd_control_hz_to_steps(dt: float, pd_control_hz: float) -> int:
    """Convert the low-level PD command frequency to a sim-step interval."""
    hz = float(pd_control_hz)
    if hz <= 0.0:
        raise RuntimeError("PD control frequency must be positive.")
    dt = float(dt)
    if dt <= 0.0:
        raise RuntimeError("Simulation dt must be positive.")
    return max(1, int(round(1.0 / (hz * dt))))


def target_update_hz_to_steps(
    dt: float,
    target_update_hz: float,
) -> int:
    """Convert the high-level target update frequency to a sim-step interval."""
    hz = float(target_update_hz)
    if hz <= 0.0:
        raise RuntimeError("Target update frequency must be positive.")
    dt = float(dt)
    if dt <= 0.0:
        raise RuntimeError("Simulation dt must be positive.")
    return max(1, int(round(1.0 / (hz * dt))))


@dataclass(slots=True)
class BaseEnvConfig:
    backend: str = "genesis"
    device: Device = Device.CPU
    genesis_precision: str | None = "64"
    genesis_init_kwargs: dict[str, Any] = field(default_factory=dict)
    genesis_vis_options_kwargs: dict[str, Any] = field(default_factory=dict)
    scene_kwargs: dict[str, Any] = field(default_factory=dict)
    show_fps_console: bool = False
    show_viewer: bool = False
    enable_unity_sync: bool = True
    # Skip unsupported tactile sensors when tactile_fallback=True (scene still loads).
    tactile_fallback: bool = True
    auto_add_ground: bool = False
    dt: float = 0.002
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    camera_pos: tuple[float, float, float] = (3.5, 0.0, 2.5)
    camera_lookat: tuple[float, float, float] = (0.0, 0.0, 0.5)
    camera_fov: float = 40.0
    max_fps: int = 60
    pd_control_hz: float = 250.0
    target_update_hz: float = 50.0
    joint_path_final_hold_ms: float = 0.0
    # Physics settle after hard_reset_for_run (robot control + velocity cleared).
    reset_settle_steps: int = 280
    # Extra settle after yaw / open_gripper before the first motion primitive.
    run_start_settle_steps: int = 180
    post_perturb_settle_steps: int = 80
    # Grasp final descent: "position" is safer than velocity feedforward.
    grasp_descent_control_mode: str = "position"
    recording_fps: float = 60.0
    recording_camera_res: tuple[int, int] = (1280, 720)
    recording_camera_pos: tuple[float, float, float] | None = None
    recording_camera_lookat: tuple[float, float, float] | None = None
    recording_camera_fov: float | None = None
    # Add a scene recording camera (add_scene_camera) only when explicitly requested.
    add_recording_camera: bool = False
    dataset_recorder_backend: str = "lerobot"
    dataset_output_dir: str = "outputs"
    dataset_repo_id: str = "unisis/cube_demo"
    dataset_task: str = "Observe the cube in the scene"
    dataset_fps: int = 30
    dataset_record_hz: float | None = None
    dataset_action_mode: str = "libero_eef_delta"
    dataset_camera_key: str = "front"
    dataset_camera_configs: list[dict[str, Any]] = field(default_factory=list)


class UnisisBaseEnv(_BaseEnvRecordingMixin):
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
        self._is_dataset_recording = False
        self._dataset_recorder_registered = False
        self._dataset_recorder_finalized = False
        self._dataset_recording_dataset_path: str | None = None
        self._dataset_action_previous_state: dict[str, np.ndarray] | None = None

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
            show_fps_console=self.config.show_fps_console,
            enable_unity_sync=self.config.enable_unity_sync,
            **{**self._genesis_scene_option_kwargs(), **self.config.scene_kwargs},
        )
        if self.config.add_recording_camera:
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
                resolved_file = resolve_entity_mesh_file(bundle_dir, file_path)
                if resolved_file is not None:
                    resolved["file"] = str(resolved_file)
        resolve_entity_surface_texture_files(bundle_dir, resolved)
        if resolved.get("type") == "mjcf" and "file" not in resolved:
            raise ValueError(
                f"Entity {resolved.get('id') or resolved.get('name')}: "
                "mjcf needs file or file_preset"
            )
        eid = str(resolved.get("id") or resolved.get("name") or "")
        resolve_position_in_entity_config(resolved, entity_id=eid, episode_index=0)
        return resolved

    def _strip_yaml_only_entity_fields(self, config: dict[str, Any]) -> dict[str, Any]:
        yaml_only_keys = {
            "robot",
            "robot_adapter",
            "robot_adapter_kwargs",
            "initial_joints",
            "joint_positions",
        }
        return {k: v for k, v in config.items() if k not in yaml_only_keys}

    def _apply_yaml_initial_joints(
        self, entity: Any, entity_config: dict[str, Any]
    ) -> None:
        initial_joints = entity_config.get("initial_joints")
        if initial_joints is None:
            initial_joints = entity_config.get("joint_positions")
        if initial_joints is None:
            return
        if not isinstance(initial_joints, dict):
            raise ValueError(
                "initial_joints must be a mapping from joint name to position."
            )

        for joint_name, joint_config in initial_joints.items():
            if isinstance(joint_config, dict):
                if "position" not in joint_config:
                    raise ValueError(
                        f"initial_joints[{joint_name!r}] must contain "
                        "a 'position' value."
                    )
                joint_position = joint_config["position"]
            else:
                joint_position = joint_config
            entity.set_joint_position(str(joint_name), float(joint_position))

    def _resolve_robot_adapter_cls(self, config: dict[str, Any]) -> Type[Any]:
        from ..adapters import (
            GenesisFrankaAdapter,
            GenesisR5aAdapter,
            GenesisRealbot29Adapter,
            GenesisRizon4Adapter,
            GenesisUmiAdapter,
            NewtonFrankaAdapter,
        )

        def _resolve_genesis_adapter(
            adapter_cls: Type[Any],
            robot_name: str,
        ) -> Type[Any]:
            if self.config.backend == "genesis":
                return adapter_cls
            if self.config.backend == "newton" and adapter_cls is GenesisFrankaAdapter:
                return NewtonFrankaAdapter
            raise ValueError(
                f"Backend {self.config.backend!r} does not have a {robot_name} synthesis adapter."
            )

        adapter_name = config.get("robot_adapter")
        if adapter_name is not None:
            adapter_key = str(adapter_name).strip().lower()
            if adapter_key in {"franka", "panda", "genesis_franka", "genesis_panda"}:
                return _resolve_genesis_adapter(GenesisFrankaAdapter, "Franka")
            if adapter_key in {"r5a", "genesis_r5a"}:
                return _resolve_genesis_adapter(GenesisR5aAdapter, "R5a")
            if adapter_key in {"realbot29", "realbots29", "genesis_realbot29"}:
                return _resolve_genesis_adapter(GenesisRealbot29Adapter, "Realbot29")
            if adapter_key in {"rizon", "rizon4", "genesis_rizon", "genesis_rizon4"}:
                return _resolve_genesis_adapter(GenesisRizon4Adapter, "Rizon4")
            if adapter_key in {"umi", "umi_gripper", "genesis_umi"}:
                return _resolve_genesis_adapter(GenesisUmiAdapter, "UMI")
            raise ValueError(
                f"Unsupported robot_adapter {adapter_name!r} for "
                f"{config.get('id') or config.get('name')!r}"
            )

        asset_marker = " ".join(
            [
                str(config.get("file", "")),
                str(config.get("file_preset", "")),
            ]
        ).lower()
        if "umi_gripper" in asset_marker or "umi" in asset_marker:
            return _resolve_genesis_adapter(GenesisUmiAdapter, "UMI")
        if "r5a" in asset_marker:
            return _resolve_genesis_adapter(GenesisR5aAdapter, "R5a")
        if "realbot29" in asset_marker or "realbots29" in asset_marker:
            return _resolve_genesis_adapter(GenesisRealbot29Adapter, "Realbot29")
        if "rizon4" in asset_marker or "rizon" in asset_marker:
            return _resolve_genesis_adapter(GenesisRizon4Adapter, "Rizon4")
        if "franka" in asset_marker or "panda" in asset_marker:
            return _resolve_genesis_adapter(GenesisFrankaAdapter, "Franka")

        identity_marker = " ".join(
            [
                str(config.get("id", "")),
                str(config.get("name", "")),
            ]
        ).lower()
        if "r5a" in identity_marker:
            return _resolve_genesis_adapter(GenesisR5aAdapter, "R5a")
        if "realbot29" in identity_marker or "realbots29" in identity_marker:
            return _resolve_genesis_adapter(GenesisRealbot29Adapter, "Realbot29")
        if "rizon4" in identity_marker or "rizon" in identity_marker:
            return _resolve_genesis_adapter(GenesisRizon4Adapter, "Rizon4")
        if identity_marker.startswith("umi") or " umi" in identity_marker:
            return _resolve_genesis_adapter(GenesisUmiAdapter, "UMI")
        if "franka" in identity_marker or "panda" in identity_marker:
            return _resolve_genesis_adapter(GenesisFrankaAdapter, "Franka")

        raise ValueError(
            "robot: true requires a known adapter. "
            "Set robot_adapter to one of franka, r5a, realbot29, rizon4, or umi, "
            "or use an id/name/file containing a supported robot name."
        )

    def _register_yaml_entity(self, entity_config: dict[str, Any]) -> Any:
        if bool(entity_config.get("robot", False)):
            adapter_cls = self._resolve_robot_adapter_cls(entity_config)
            adapter_kwargs = entity_config.get("robot_adapter_kwargs")
            if adapter_kwargs is not None and not isinstance(adapter_kwargs, dict):
                raise ValueError("robot_adapter_kwargs must be a mapping when provided")
            robot_config = self._strip_yaml_only_entity_fields(entity_config)
            robot_config.setdefault("fixed", True)
            entity = self.add_robot(
                robot_config,
                adapter_cls=adapter_cls,
                adapter_kwargs=dict(adapter_kwargs or {}),
                set_as_default=self.robot_adapter is None,
            )
        else:
            entity = self.add_entity(self._strip_yaml_only_entity_fields(entity_config))
        self._apply_yaml_initial_joints(entity, entity_config)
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
        sim_cfg = dict_to_sim_options_config(sim_raw)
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
        return dict_to_rigid_options_config(raw.get("rigid_options"))

    def load_scene_from_yaml(
        self,
        yaml_path: str | Path,
        *,
        auto_build: bool = True,
        project_root: str | None = None,
        scene_offset: tuple[float, float, float] | None = None,
        load_sensors: bool = True,
        create_recording_camera: bool | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """
        Load a scene YAML, register entities, create the scene, attach sensors,
        and optionally build it.

        The YAML may be a pure scene document or a bundle containing a top-level
        ``scene:`` block. Existing relative entity ``file`` and surface-texture
        paths are resolved against the YAML file location. Unresolved mesh paths
        are preserved for backend asset lookup; ``file_preset`` is resolved with
        ``project_root``.

        ``create_recording_camera`` defaults to ``None``, which defers to
        ``self.config.add_recording_camera`` (default False): no recording camera
        is added unless explicitly requested.
        """
        if self._scene_created:
            raise RuntimeError("Scene has already been created for this env.")
        if not self._initialized:
            self.initialize()

        path = Path(yaml_path).expanduser().resolve()
        with open(path, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        if "scene" in doc:
            raw = dict(doc["scene"])
        else:
            raw = dict(doc)
        if raw.get("offset") is None and doc.get("offset") is not None:
            raw["offset"] = doc["offset"]
        if raw.get("sim_options") is None and doc.get("sim_options") is not None:
            raw["sim_options"] = doc["sim_options"]
        if raw.get("rigid_options") is None and doc.get("rigid_options") is not None:
            raw["rigid_options"] = doc["rigid_options"]
        if scene_offset is not None:
            raw["offset"] = [float(value) for value in scene_offset]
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
        create_kwargs.pop("show_viewer", None)
        create_kwargs = self._merge_genesis_scene_option_kwargs(create_kwargs)
        create_kwargs.update(self.config.scene_kwargs)
        yaml_enable_unity = bool(
            create_kwargs.pop("enable_unity_sync", self.config.enable_unity_sync)
        )

        apply_unity_scene_client_settings(self.sim, raw, scene_yaml_path=str(path))

        sim_options = self._sim_options_config_from_yaml(raw)
        self.sim.create_scene(
            auto_build=False,
            camera=self._camera_config_from_yaml(raw),
            sim_options=sim_options,
            rigid_options=self._rigid_options_config_from_yaml(raw),
            show_viewer=self.config.show_viewer,
            show_fps_console=self.config.show_fps_console,
            enable_unity_sync=yaml_enable_unity,
            **create_kwargs,
        )
        add_recording_camera = (
            self.config.add_recording_camera
            if create_recording_camera is None
            else create_recording_camera
        )
        if add_recording_camera:
            self._recording_camera_handle = self._try_add_recording_camera()
        else:
            self._recording_camera_handle = None
            self._recording_camera_config = None
        self._scene_created = True
        self._step_dt_seconds = float(sim_options.dt)

        sensor_handles: dict[str, str] = {}
        seen_aliases: set[str] = set()
        yaml_sensors = raw.get("sensors", []) if load_sensors else []
        for idx, sensor in enumerate(yaml_sensors):
            scope, entity_id, alias, cfg = normalize_scene_sensor_entry(sensor, idx)
            if alias is not None:
                if alias in seen_aliases:
                    raise ValueError(f"Duplicate sensor alias {alias!r} in scene.sensors")
                seen_aliases.add(alias)
            if scope == "scene":
                handle = self.sim.add_scene_camera(cfg)
                if alias is not None:
                    sensor_handles[alias] = handle
                    self.sensor_handles_by_name[alias] = handle
                continue
            assert entity_id is not None
            entity = self.sim.get_entity(entity_id)
            if entity is None:
                raise ValueError(f"Sensor references unknown entity_id {entity_id!r}")
            tactile_mode = str(cfg.get("mode", "auto")).lower()
            if (
                cfg.get("type") == "tactile"
                and tactile_mode not in ("contact", "contact_depth")
                and cfg.get("track_entity_idx") is None
                and cfg.get("track_entity_id") is None
            ):
                object_ids = (raw.get("metadata") or {}).get("object_ids")
                if object_ids:
                    cfg["track_entity_id"] = [str(x) for x in object_ids]
            try:
                handle = self.sim.add_entity_sensor(entity, cfg)
            except RuntimeError as exc:
                err_lower = str(exc).lower()
                if (
                    self.config.tactile_fallback
                    and cfg.get("type") == "tactile"
                    and ("tactile" in err_lower or "elastomer" in err_lower)
                ):
                    warnings.warn(
                        f"Tactile sensors skipped on backend {self.config.backend!r} ({exc}). "
                        "Scene still builds without tactile sensing.",
                        UserWarning,
                        stacklevel=2,
                    )
                    continue
                raise
            if alias is not None:
                sensor_handles[alias] = handle
                self.sensor_handles_by_name[alias] = handle

        if auto_build:
            self.build_scene(sync_entity_pose=bool(raw.get("sync_entity_pose", True)))

        if self.config.enable_unity_sync:
            # Unity may connect during long scene build; push scene.offset again after plugin is up.
            apply_unity_scene_client_settings(self.sim, raw, scene_yaml_path=str(path))

            try_export_offline_scene_manifest_after_materialize(
                self.sim, raw, entities_by_id, bundle_path=path
            )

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
        robot_config = dict(config)
        robot_config["robot"] = True
        tags = list(robot_config.get("tags") or [])
        if not any(str(t).lower() == "robot" for t in tags):
            tags.insert(0, "robot")
        robot_config["tags"] = tags
        robot_entity = self.add_entity(robot_config)
        name = str(
            config.get(
                "name",
                config.get("id", f"robot_{len(self.robots_by_name)}"),
            )
        )
        adapter = adapter_cls(robot_entity, **(adapter_kwargs or {}))
        if hasattr(adapter, "set_backend_state_manager"):
            adapter.set_backend_state_manager(
                self.sim.get_backend_state,
                self.sim.reset_backend_state,
            )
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

    def _genesis_scene_option_kwargs(self) -> dict[str, Any]:
        if (
            self.config.backend != "genesis"
            or not self.config.genesis_vis_options_kwargs
        ):
            return {}
        return {"vis_options": dict(self.config.genesis_vis_options_kwargs)}

    def _merge_genesis_scene_option_kwargs(
        self,
        create_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        option_kwargs = self._genesis_scene_option_kwargs()
        if not option_kwargs:
            return create_kwargs

        merged = dict(create_kwargs)
        if isinstance(merged.get("vis_options"), dict):
            vis_options = dict(option_kwargs["vis_options"])
            vis_options.update(merged["vis_options"])
            merged["vis_options"] = vis_options
        else:
            merged.setdefault("vis_options", option_kwargs["vis_options"])
        return merged

    def build_scene(self, **kwargs: Any) -> None:
        """Build the scene and then run adapter-specific robot configuration."""
        if not self._scene_created:
            raise RuntimeError("Scene has not been created yet.")
        self.sim.build_scene(**kwargs)
        self.configure_robots()
        # Re-snapshot so reset_scene restores post-configure robot pose/controls.
        for entity in self.sim.get_entity_manager().get_all_entities():
            entity.update_from_backend()
            entity.save_initial_state()
        save_reset_baseline = getattr(self.sim.get_scene(), "save_reset_baseline", None)
        if callable(save_reset_baseline):
            save_reset_baseline()
        self._scene_built = True

    def hard_reset_for_run(
        self,
        *,
        settle_steps: int | None = None,
    ) -> None:
        """Reset scene entities and clear robot residual control/velocity before a run."""
        if not self._scene_built:
            raise RuntimeError("Scene has not been built yet.")
        self.sim.reset_scene()
        for adapter in self.robot_adapters_by_name.values():
            if hasattr(adapter, "release_grasp_force"):
                adapter.release_grasp_force()
            if hasattr(adapter, "reset_to_default_pose"):
                adapter.reset_to_default_pose()
        for robot_entity in self.robots_by_name.values():
            if hasattr(robot_entity, "zero_all_dofs_velocity"):
                robot_entity.zero_all_dofs_velocity()
        steps = (
            int(self.config.reset_settle_steps)
            if settle_steps is None
            else max(0, int(settle_steps))
        )
        self.settle_robot_at_default_pose(steps)

    def settle_robot_at_default_pose(
        self,
        steps: int,
        *,
        gripper_open: bool = False,
    ) -> None:
        """Hold default joint targets while stepping physics so the arm fully settles."""
        steps = max(0, int(steps))
        if steps <= 0:
            return
        pd_interval = pd_control_hz_to_steps(
            self.get_sim_dt_seconds(),
            self.config.pd_control_hz,
        )
        for i in range(steps):
            if i % pd_interval == 0:
                for adapter in self.robot_adapters_by_name.values():
                    if hasattr(adapter, "release_grasp_force"):
                        adapter.release_grasp_force()
                    if gripper_open and hasattr(adapter, "open_gripper"):
                        adapter.open_gripper()
                    elif hasattr(adapter, "reset_to_default_pose"):
                        adapter.reset_to_default_pose()
            self.step(1)

    def pump_interactive_ui(self) -> None:
        """Keep Genesis viewer / Unity sync responsive without stepping physics."""
        if self._scene_built and hasattr(self.sim, "pump_interactive_ui"):
            self.sim.pump_interactive_ui()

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
                if self._recording_step_counter % self._recording_render_interval == 0:
                    self.sim.get_sensor(self._recording_camera_handle).backend_obj.render()

    def reset(self) -> None:
        """Override to implement task-specific reset logic."""

    def close(self) -> None:
        """Close the active scene and stop sync if it is enabled."""
        self._is_recording = False
        self._is_dataset_recording = False
        self._dataset_action_previous_state = None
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


def __getattr__(name: str) -> Any:
    if name == "ReplayEnv":
        from unisis.synthesis.env.replay_env import ReplayEnv

        return ReplayEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
