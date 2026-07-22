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
    _dict_to_rigid_options_config,
    _dict_to_sim_options_config,
    load_default,
)
from unisis.utils import resolve_asset_path_preset
from unisis.validation.scene import _resolve_entity_mesh_file
from unisis.validation.scene_cache import (
    try_export_offline_scene_manifest_after_materialize,
)
from unisis.validation.scene_position import resolve_position_in_entity_config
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
    show_fps_console: bool = False
    show_viewer: bool = False
    enable_unity_sync: bool = True
    # Skip tactile sensors when Genesis lacks ElastomerDisplacement (scene still loads).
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
    dataset_recorder_backend: str = "lerobot"
    dataset_output_dir: str = "output"
    dataset_repo_id: str = "unisis/cube_demo"
    dataset_task: str = "Observe the cube in the scene"
    dataset_fps: int = 30
    dataset_record_hz: float | None = None
    dataset_action_mode: str = "libero_eef_delta"
    dataset_camera_key: str = "front"
    dataset_camera_configs: list[dict[str, Any]] = field(default_factory=list)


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
            **self._genesis_scene_option_kwargs(),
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
                resolved_file = _resolve_entity_mesh_file(bundle_dir, file_path)
                if resolved_file is not None:
                    resolved["file"] = str(resolved_file)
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
        from .adapter import (
            GenesisFrankaAdapter,
            GenesisR5aAdapter,
            GenesisRizon4Adapter,
            GenesisUmiAdapter,
        )

        def _resolve_genesis_adapter(
            adapter_cls: Type[Any],
            robot_name: str,
        ) -> Type[Any]:
            if self.config.backend == "genesis":
                return adapter_cls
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
        if "rizon4" in identity_marker or "rizon" in identity_marker:
            return _resolve_genesis_adapter(GenesisRizon4Adapter, "Rizon4")
        if identity_marker.startswith("umi") or " umi" in identity_marker:
            return _resolve_genesis_adapter(GenesisUmiAdapter, "UMI")
        if "franka" in identity_marker or "panda" in identity_marker:
            return _resolve_genesis_adapter(GenesisFrankaAdapter, "Franka")

        raise ValueError(
            "robot: true requires a known adapter. "
            "Set robot_adapter to one of franka, r5a, rizon4, or umi, or use an "
            "id/name/file containing 'franka', 'panda', 'r5a', 'rizon4', or 'umi'."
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
        scene_offset: tuple[float, float, float] | None = None,
        load_sensors: bool = True,
        create_recording_camera: bool = True,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """
        Load a scene YAML, register entities, create the scene, attach sensors,
        and optionally build it.

        The YAML may be a pure scene document or a bundle containing a top-level
        ``scene:`` block. Existing relative entity ``file`` paths are resolved
        against the YAML file location. Unresolved paths are preserved for backend
        asset lookup; ``file_preset`` is resolved with ``project_root``.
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
        if create_recording_camera:
            self._recording_camera_handle = self._try_add_recording_camera()
        else:
            self._recording_camera_handle = None
            self._recording_camera_config = None
        self._scene_created = True
        self._step_dt_seconds = float(sim_options.dt)

        sensor_handles: dict[str, str] = {}
        yaml_sensors = raw.get("sensors", []) if load_sensors else []
        for sensor in yaml_sensors:
            entity_id = str(sensor["entity_id"])
            entity = self.sim.get_entity(entity_id)
            if entity is None:
                raise ValueError(f"Sensor references unknown entity_id {entity_id!r}")
            cfg = dict(sensor["config"])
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
                err = str(exc)
                err_lower = err.lower()
                if (
                    self.config.tactile_fallback
                    and cfg.get("type") == "tactile"
                    and (
                        "Tactile" in err
                        or "Elastomer" in err
                        or "newton backend: tactile" in err_lower
                        or "tactile sensors are not implemented" in err_lower
                    )
                ):
                    warnings.warn(
                        "Tactile sensors skipped (Genesis: no ElastomerDisplacement in build, "
                        "or Newton: tactile not implemented). Scene still builds; install a "
                        "Genesis build with FLOT/elastomer tactile support for live tactile UI.",
                        UserWarning,
                        stacklevel=2,
                    )
                    continue
                raise
            alias = sensor.get("alias")
            if alias is not None:
                sensor_handles[str(alias)] = handle
                self.sensor_handles_by_name[str(alias)] = handle

        if auto_build:
            self.build_scene(sync_entity_pose=bool(raw.get("sync_entity_pose", True)))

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

    def get_dataset_recording_fps(self) -> int:
        """Return the target dataset FPS used by the registered recorder."""
        fps = int(self.config.dataset_fps)
        if fps <= 0:
            raise RuntimeError("Dataset recording FPS must be positive.")
        return fps

    def get_dataset_recording_hz(self) -> float:
        """Return the recorder sampling frequency for dataset frames."""
        hz = (
            float(self.config.dataset_record_hz)
            if self.config.dataset_record_hz is not None
            else float(self.config.target_update_hz)
        )
        if hz <= 0.0:
            raise RuntimeError("Dataset recording Hz must be positive.")
        return hz

    def _get_dataset_recording_camera_config(
        self,
        *,
        camera_key: str | None = None,
        camera_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        config = dict(self._get_recording_camera_config())
        config["key"] = camera_key or self.config.dataset_camera_key
        if camera_config:
            config.update(camera_config)
        return config

    @staticmethod
    def _camera_metadata_from_config(config: dict[str, Any]) -> dict[str, int]:
        res = config.get("res", (96, 96))
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            width, height = int(res[0]), int(res[1])
        else:
            width, height = 96, 96
        return {"width": width, "height": height, "channels": 3}

    def _get_dataset_camera_defaults(self, key: str, kind: str) -> dict[str, Any]:
        if kind == "entity":
            return {
                "type": "camera",
                "link": "auto",
                "pos": (0.05, 0.0, 0.0),
                "lookat": (0.05, 0.0, 0.2),
                "up": (1.0, 0.0, 0.0),
                "res": self.config.recording_camera_res,
                "fov": 75,
                "near": 0.01,
                "output": ("rgb",),
            }

        config = dict(self._get_recording_camera_config())
        if key == "top":
            config.update(
                {
                    "pos": (0.0, 0.0, 2.0),
                    "lookat": (0.0, 0.0, 0.3),
                    "up": (1.0, 0.0, 0.0),
                    "fov": 45,
                }
            )
        return config

    def _resolve_dataset_camera_recording_inputs(
        self,
        camera_configs: list[dict[str, Any]] | None,
        *,
        camera_key: str | None = None,
        camera_config: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, dict[str, int]]]:
        if camera_configs is not None and len(camera_configs) == 0:
            return [], {}, {}
        raw_configs = (
            camera_configs
            if camera_configs is not None
            else self.config.dataset_camera_configs
        )
        if not raw_configs:
            config = self._get_dataset_recording_camera_config(
                camera_key=camera_key,
                camera_config=camera_config,
            )
            key = str(config["key"])
            return [config], {}, {key: self._camera_metadata_from_config(config)}

        scene_camera_configs: list[dict[str, Any]] = []
        camera_handles: dict[str, str] = {}
        camera_metadata: dict[str, dict[str, int]] = {}
        seen_keys: set[str] = set()

        for index, raw_config in enumerate(raw_configs):
            if "key" not in raw_config:
                raise ValueError(
                    f"Dataset camera config at index {index} is missing 'key'."
                )
            key = str(raw_config["key"])
            if key in seen_keys:
                raise ValueError(f"Duplicate dataset camera key {key!r}.")
            seen_keys.add(key)

            kind = str(
                raw_config.get("kind", "entity" if key == "wrist" else "scene")
            ).lower()
            if kind not in {"scene", "entity"}:
                raise ValueError(
                    f"Unsupported dataset camera kind {kind!r} for camera {key!r}."
                )

            config = self._get_dataset_camera_defaults(key, kind)
            config.update(raw_config)
            config["key"] = key
            config["kind"] = kind
            camera_metadata[key] = self._camera_metadata_from_config(config)

            if kind == "scene":
                scene_camera_configs.append(config)
                continue

            robot_name = config.pop("robot", None)
            link = config.get("link", "auto")
            if link == "auto":
                adapter = (
                    self.require_robot_adapter()
                    if robot_name is None
                    else self.get_robot_adapter(str(robot_name))
                )
                if adapter is None:
                    raise KeyError(
                        f"Robot adapter {robot_name!r} was not found for dataset camera {key!r}."
                    )
                config["link"] = adapter.get_ee_link_name()

            robot = (
                self.require_robot()
                if robot_name is None
                else self.get_robot(str(robot_name))
            )
            if robot is None:
                raise KeyError(
                    f"Robot {robot_name!r} was not found for dataset camera {key!r}."
                )

            sensor_config = {
                k: v for k, v in config.items() if k not in {"key", "kind"}
            }
            camera_handles[key] = self.sim.add_entity_sensor(robot, sensor_config)

        return scene_camera_configs, camera_handles, camera_metadata

    @staticmethod
    def _quat_to_rotmat_wxyz(quat: Any) -> np.ndarray:
        q = np.asarray(quat, dtype=np.float64).reshape(-1)
        if q.shape != (4,):
            raise ValueError("Quaternion must have shape (4,) in WXYZ order.")
        norm = np.linalg.norm(q)
        if norm < 1e-12:
            return np.eye(3, dtype=np.float64)
        w, x, y, z = q / norm
        return np.array(
            [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ],
                [
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ],
                [
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _rotmat_to_axis_angle(rotmat: Any) -> np.ndarray:
        rot = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
        cos_theta = np.clip((float(np.trace(rot)) - 1.0) * 0.5, -1.0, 1.0)
        theta = float(np.arccos(cos_theta))
        if theta < 1e-8:
            return np.zeros(3, dtype=np.float64)

        axis = np.array(
            [
                rot[2, 1] - rot[1, 2],
                rot[0, 2] - rot[2, 0],
                rot[1, 0] - rot[0, 1],
            ],
            dtype=np.float64,
        )
        denom = 2.0 * np.sin(theta)
        if abs(denom) < 1e-8:
            return np.zeros(3, dtype=np.float64)
        return axis / denom * theta

    def _get_dataset_gripper_opening(self) -> float:
        adapter = self.require_robot_adapter()
        qpos = np.asarray(adapter.get_current_qpos(), dtype=np.float64).reshape(-1)
        if qpos.size == 0:
            return 0.0
        return float(qpos[-1])

    def get_libero_proprio_observation_state(self) -> list[float]:
        """Return LIBERO-style 8D robot proprioception state.

        Layout follows the official LeRobot LIBERO dataset convention:
        end-effector position (3), end-effector orientation axis-angle (3),
        and gripper qpos (2).
        """
        adapter = self.require_robot_adapter()
        ee_pos, ee_quat = adapter.get_ee_pose()
        ee_pos_np = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        ee_axis_angle = self._rotmat_to_axis_angle(self._quat_to_rotmat_wxyz(ee_quat))
        gripper_qpos = self._get_dataset_gripper_qpos(dim=2)
        return [
            *ee_pos_np.astype(float).tolist(),
            *ee_axis_angle.astype(float).tolist(),
            *gripper_qpos.astype(float).tolist(),
        ]

    def _get_dataset_gripper_qpos(self, *, dim: int) -> np.ndarray:
        adapter = self.require_robot_adapter()
        qpos = np.asarray(adapter.get_current_qpos(), dtype=np.float64).reshape(-1)
        fingers_dof = getattr(adapter, "fingers_dof", None)
        if fingers_dof:
            indices = [int(index) for index in fingers_dof]
            values = np.asarray(
                [qpos[index] for index in indices if 0 <= index < qpos.size],
                dtype=np.float64,
            )
        elif qpos.size >= dim:
            values = qpos[-dim:]
        else:
            values = qpos

        if values.size >= dim:
            return values[:dim].copy()
        if values.size == 0:
            return np.zeros(dim, dtype=np.float64)
        return np.pad(values, (0, dim - values.size), mode="edge")

    def _get_libero_gripper_action(
        self,
        previous_action: float | None,
    ) -> float:
        adapter = self.require_robot_adapter()
        fingers_dof = getattr(adapter, "fingers_dof", None)
        if fingers_dof is None:
            return -1.0 if previous_action is None else float(previous_action)

        backend_robot = (
            adapter.get_backend_robot()
            if hasattr(adapter, "get_backend_robot")
            else getattr(adapter, "robot_entity", None)
        )
        if backend_robot is None or not hasattr(
            backend_robot, "get_dofs_control_force"
        ):
            return -1.0 if previous_action is None else float(previous_action)

        control_force = backend_robot.get_dofs_control_force(list(fingers_dof))
        if hasattr(control_force, "detach"):
            control_force = control_force.detach()
        if hasattr(control_force, "cpu"):
            control_force = control_force.cpu()
        if hasattr(control_force, "numpy"):
            control_force = control_force.numpy()
        force = np.asarray(control_force, dtype=np.float64).reshape(-1)
        if force.size == 0:
            return -1.0 if previous_action is None else float(previous_action)

        mean_force = float(np.mean(force))
        if abs(mean_force) <= 1e-6:
            return -1.0 if previous_action is None else float(previous_action)
        # Official LIBERO convention: +1 closes and -1 opens the gripper.
        return -1.0 if mean_force > -0.5 else 1.0

    def _compute_libero_eef_delta_action(self) -> list[float]:
        adapter = self.require_robot_adapter()
        current_pos, current_quat = adapter.get_ee_pose()
        current_gripper_opening = self._get_dataset_gripper_opening()
        previous_state = self._dataset_action_previous_state
        previous_gripper_action = (
            None
            if previous_state is None
            else float(previous_state.get("gripper_action", -1.0))
        )
        gripper_action = self._get_libero_gripper_action(previous_gripper_action)
        current_state = {
            "pos": np.asarray(current_pos, dtype=np.float64).reshape(3),
            "quat": np.asarray(current_quat, dtype=np.float64).reshape(4),
            "gripper": np.asarray([current_gripper_opening], dtype=np.float64),
            "gripper_action": gripper_action,
        }

        self._dataset_action_previous_state = current_state
        if previous_state is None:
            return [
                *([0.0] * 6),
                gripper_action,
            ]

        delta_pos = current_state["pos"] - previous_state["pos"]
        prev_rot = self._quat_to_rotmat_wxyz(previous_state["quat"])
        current_rot = self._quat_to_rotmat_wxyz(current_state["quat"])
        delta_rot = current_rot @ prev_rot.T
        delta_rotvec = self._rotmat_to_axis_angle(delta_rot)
        return [
            *delta_pos.astype(float).tolist(),
            *delta_rotvec.astype(float).tolist(),
            gripper_action,
        ]

    def _get_dataset_action_provider(self, action_mode: str | None) -> Any | None:
        mode = (action_mode or self.config.dataset_action_mode).strip().lower()
        if mode == "manual":
            return None
        if mode == "libero_eef_delta":
            return lambda _sim, _step_index: self._compute_libero_eef_delta_action()
        raise ValueError(
            "Unsupported dataset_action_mode "
            f"{action_mode or self.config.dataset_action_mode!r}. "
            "Supported modes are 'libero_eef_delta' and 'manual'."
        )

    def start_dataset_recording(
        self,
        *,
        episode: int = 0,
        backend: str | None = None,
        output_dir: str | Path | None = None,
        repo_id: str | None = None,
        task: str | None = None,
        fps: int | None = None,
        record_hz: float | None = None,
        action_mode: str | None = None,
        camera_key: str | None = None,
        camera_config: dict[str, Any] | None = None,
        camera_configs: list[dict[str, Any]] | None = None,
        backend_config: dict[str, Any] | None = None,
        observation_state_provider: Any | None = None,
    ) -> None:
        """
        Register a dataset recorder, build the scene, and start an episode.

        Call this after ``create_scene(auto_build=False)`` or
        ``load_scene_from_yaml(..., auto_build=False)`` because recorder cameras
        must be attached before the scene is built.
        """
        if self._is_dataset_recording:
            raise RuntimeError("Dataset recording has already been started.")
        if self._dataset_recorder_registered:
            raise RuntimeError("Dataset recorder has already been registered.")
        if not self._scene_created:
            raise RuntimeError("Scene has not been created yet.")
        if self._scene_built:
            raise RuntimeError(
                "Dataset recording must be started before the scene is built. "
                "Create or load the scene with auto_build=False."
            )

        dataset_fps = int(fps if fps is not None else self.get_dataset_recording_fps())
        if dataset_fps <= 0:
            raise RuntimeError("Dataset recording FPS must be positive.")

        dataset_task = task if task is not None else self.config.dataset_task
        dataset_record_hz = (
            float(record_hz)
            if record_hz is not None
            else self.get_dataset_recording_hz()
        )
        if dataset_record_hz <= 0.0:
            raise RuntimeError("Dataset recording Hz must be positive.")
        scene_camera_configs, camera_handles, camera_metadata = (
            self._resolve_dataset_camera_recording_inputs(
                camera_configs,
                camera_key=camera_key,
                camera_config=camera_config,
            )
        )
        self.sim.register_recorder(
            backend=backend or self.config.dataset_recorder_backend,
            output_dir=str(output_dir or self.config.dataset_output_dir),
            repo_id=repo_id or self.config.dataset_repo_id,
            task=dataset_task,
            fps=dataset_fps,
            record_hz=dataset_record_hz,
            record_timing="after",
            camera_configs=scene_camera_configs,
            camera_handles=camera_handles,
            camera_metadata=camera_metadata,
            backend_config=backend_config,
            action_provider=self._get_dataset_action_provider(action_mode),
            observation_state_provider=observation_state_provider,
            align_action_with_previous_observation=(
                (action_mode or self.config.dataset_action_mode).strip().lower()
                == "libero_eef_delta"
            ),
        )
        self._dataset_recorder_registered = True
        self._dataset_recorder_finalized = False
        self._dataset_recording_dataset_path = None
        self.build_scene()
        self.start_dataset_recording_episode(episode=episode, task=dataset_task)

    def start_dataset_recording_episode(
        self,
        *,
        episode: int,
        task: str | None = None,
    ) -> None:
        """Start another episode on an already registered dataset recorder."""
        if not self._dataset_recorder_registered:
            raise RuntimeError(
                "Dataset recorder has not been registered. "
                "Call start_dataset_recording() first."
            )
        if self._dataset_recorder_finalized:
            raise RuntimeError("Dataset recorder has already been finalized.")
        if self._is_dataset_recording:
            raise RuntimeError("Dataset recording has already been started.")
        if not self._scene_built:
            raise RuntimeError("Scene has not been built yet.")

        self._dataset_action_previous_state = None
        self.sim.start_recording_episode(
            episode=episode,
            task=task if task is not None else self.config.dataset_task,
        )
        self._is_dataset_recording = True

    def stop_dataset_recording_episode(self) -> int:
        """Stop the active dataset recording episode without finalizing."""
        if not self._is_dataset_recording:
            raise RuntimeError("Dataset recording has not been started.")

        num_frames = self.sim.stop_recording_episode()
        self._is_dataset_recording = False
        self._dataset_action_previous_state = None
        return num_frames

    def finalize_dataset_recording(self) -> str:
        """Finalize the registered dataset recorder after all episodes finish."""
        if not self._dataset_recorder_registered:
            raise RuntimeError("Dataset recorder has not been registered.")
        if self._dataset_recorder_finalized:
            if self._dataset_recording_dataset_path is None:
                raise RuntimeError("Dataset recorder has already been finalized.")
            return self._dataset_recording_dataset_path

        if self._is_dataset_recording:
            self.stop_dataset_recording_episode()

        dataset_path = self.sim.finalize_recorder()
        self._dataset_recording_dataset_path = dataset_path
        self._dataset_recorder_finalized = True
        return dataset_path

    def stop_dataset_recording(self) -> tuple[int, str]:
        """Stop the active dataset recording episode and finalize the dataset."""
        num_frames = self.stop_dataset_recording_episode()
        dataset_path = self.finalize_dataset_recording()
        return num_frames, dataset_path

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
        # Re-snapshot so reset_scene restores post-configure robot pose/controls.
        for entity in self.sim.get_entity_manager().get_all_entities():
            entity.update_from_backend()
            entity.save_initial_state()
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


class ReplayEnv(UnisisBaseEnv):
    """Replay recorded 7D end-effector delta actions in a synthesis BaseEnv."""

    def __init__(
        self,
        config: BaseEnvConfig | None = None,
        *,
        scene_yaml_path: str | Path | None = None,
        libero_y_flip: bool = False,
        gripper_force_threshold: float = 0.012,
        hold_grasp_force: bool = True,
    ) -> None:
        super().__init__(config)
        self.scene_yaml_path = (
            Path(scene_yaml_path).resolve() if scene_yaml_path is not None else None
        )
        self.action_substeps = 1
        self.action_interpolation_steps = 1
        self.libero_y_flip = bool(libero_y_flip)
        if gripper_force_threshold < 0.0:
            raise ValueError("gripper_force_threshold must be non-negative.")
        self.gripper_force_threshold = float(gripper_force_threshold)
        self.hold_grasp_force = bool(hold_grasp_force)
        self._action_reference_ee_pos: np.ndarray | None = None
        self._action_reference_ee_quat: np.ndarray | None = None
        self._action_reference_gripper_opening: float | None = None

    def sync_action_state(self) -> None:
        adapter = self.require_robot_adapter()
        ee_pos, ee_quat = adapter.get_ee_pose()
        self._action_reference_ee_pos = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        self._action_reference_ee_quat = _normalize_quat_wxyz(ee_quat)
        self._action_reference_gripper_opening = _get_gripper_opening(adapter)

    def align_to_first_recorded_frame(self) -> None:
        """Match the recorder's first frame, which is captured after one sim step."""
        self.step()
        self.sync_action_state()

    def configure_action_frequency(
        self,
        *,
        replay_hz: float,
        target_update_hz: float | None = None,
    ) -> None:
        dt = self.get_sim_dt_seconds()
        if dt <= 0.0:
            raise RuntimeError("Simulation dt must be positive.")
        if replay_hz <= 0.0:
            raise RuntimeError("Replay Hz must be positive.")
        self.action_substeps = max(1, int(round(1.0 / (float(replay_hz) * dt))))
        target_hz = float(replay_hz if target_update_hz is None else target_update_hz)
        if target_hz <= 0.0:
            raise RuntimeError("Target update frequency must be positive.")
        self.action_interpolation_steps = min(
            self.action_substeps,
            max(1, int(round(target_hz / float(replay_hz)))),
        )

    def step_action(
        self, action: Any, *, sync_reference: bool = False
    ) -> dict[str, Any]:
        """Execute one recorded action: [dx, dy, dz, d_rx, d_ry, d_rz, gripper]."""
        action_np = _to_numpy_action(action)
        if action_np.size < 6:
            raise ValueError(
                "Recorded action must have at least 6 values: "
                "[dx, dy, dz, d_rx, d_ry, d_rz]."
            )
        if sync_reference or (
            self._action_reference_ee_pos is None
            or self._action_reference_ee_quat is None
        ):
            self.sync_action_state()

        adapter = self.require_robot_adapter()
        delta_position = action_np[:3].astype(np.float64).copy()
        delta_axis_angle = action_np[3:6].astype(np.float64).copy()
        if self.libero_y_flip:
            delta_position[1] = -delta_position[1]
            delta_axis_angle[1] = -delta_axis_angle[1]

        current_pos = np.asarray(
            self._action_reference_ee_pos, dtype=np.float64
        ).reshape(3)
        current_quat = _normalize_quat_wxyz(self._action_reference_ee_quat)
        target_pos = current_pos + delta_position
        current_rot = _quat_to_rotmat_wxyz(current_quat)
        target_rot = _axis_angle_to_rotmat(delta_axis_angle) @ current_rot
        target_quat = _rotmat_to_quat_wxyz(target_rot)

        if action_np.size >= 7:
            max_opening = _get_default_open_width(adapter)
            gripper_action = float(action_np[6])
            target_opening = 0.0 if gripper_action > 0.0 else max_opening
            self._control_gripper(
                adapter,
                target_opening,
                gripper_action=gripper_action,
            )
            self._action_reference_gripper_opening = target_opening

        interpolation_steps = self.action_interpolation_steps
        if not np.any(delta_position) and not np.any(delta_axis_angle):
            interpolation_steps = 1
        base_substeps, extra_substeps = divmod(
            self.action_substeps,
            interpolation_steps,
        )
        qpos_seed = adapter.get_current_qpos()
        for interpolation_index in range(interpolation_steps):
            alpha = float(interpolation_index + 1) / float(interpolation_steps)
            waypoint_pos = current_pos + alpha * delta_position
            waypoint_rot = _axis_angle_to_rotmat(alpha * delta_axis_angle) @ current_rot
            waypoint_quat = _rotmat_to_quat_wxyz(waypoint_rot)
            qpos_seed = adapter.solve_ik_to_pose(
                target_pos=waypoint_pos,
                target_quat=waypoint_quat,
                init_qpos=qpos_seed,
            )
            adapter.control_motion_qpos(qpos_seed)
            waypoint_substeps = base_substeps + (
                1 if interpolation_index < extra_substeps else 0
            )
            for _ in range(waypoint_substeps):
                self.step()

        self._action_reference_ee_pos = target_pos
        self._action_reference_ee_quat = target_quat

        actual_ee_pos, actual_ee_quat = adapter.get_ee_pose()
        return {
            "target_ee_pos": target_pos.copy(),
            "target_ee_quat": target_quat.copy(),
            "actual_ee_pos": np.asarray(actual_ee_pos, dtype=np.float64).reshape(3),
            "actual_ee_quat": _normalize_quat_wxyz(actual_ee_quat),
            "target_gripper_opening": float(
                self._action_reference_gripper_opening or 0.0
            ),
            "actual_gripper_opening": _get_gripper_opening(adapter),
        }

    def _control_gripper(
        self,
        adapter: Any,
        target_opening: float,
        *,
        gripper_action: float = -1.0,
    ) -> None:
        if gripper_action > 0.0 or target_opening <= self.gripper_force_threshold:
            adapter.close_gripper()
            if self.hold_grasp_force and hasattr(adapter, "apply_grasp_force"):
                adapter.apply_grasp_force()
            return
        adapter.open_gripper(target_opening)


def _to_numpy_action(action: Any) -> np.ndarray:
    if hasattr(action, "detach"):
        action = action.detach().cpu().numpy()
    return np.asarray(action, dtype=np.float64).reshape(-1)


def _get_gripper_opening(adapter: Any) -> float:
    qpos = np.asarray(adapter.get_current_qpos(), dtype=np.float64).reshape(-1)
    if qpos.size == 0:
        return 0.0
    return float(qpos[-1])


def _get_default_open_width(adapter: Any) -> float:
    if hasattr(adapter, "get_default_open_width"):
        return float(adapter.get_default_open_width())
    return 0.04


def _normalize_quat_wxyz(quat: Any) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(-1)
    if q.shape != (4,):
        raise ValueError("Quaternion must have shape (4,) in WXYZ order.")
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def _quat_to_rotmat_wxyz(quat: Any) -> np.ndarray:
    w, x, y, z = _normalize_quat_wxyz(quat)
    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def _rotmat_to_quat_wxyz(rotmat: Any) -> np.ndarray:
    rot = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(rot))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [
                0.25 * scale,
                (rot[2, 1] - rot[1, 2]) / scale,
                (rot[0, 2] - rot[2, 0]) / scale,
                (rot[1, 0] - rot[0, 1]) / scale,
            ],
            dtype=np.float64,
        )
        return _normalize_quat_wxyz(quat)

    axis = int(np.argmax(np.diag(rot)))
    if axis == 0:
        scale = np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        quat = np.array(
            [
                (rot[2, 1] - rot[1, 2]) / scale,
                0.25 * scale,
                (rot[0, 1] + rot[1, 0]) / scale,
                (rot[0, 2] + rot[2, 0]) / scale,
            ],
            dtype=np.float64,
        )
    elif axis == 1:
        scale = np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        quat = np.array(
            [
                (rot[0, 2] - rot[2, 0]) / scale,
                (rot[0, 1] + rot[1, 0]) / scale,
                0.25 * scale,
                (rot[1, 2] + rot[2, 1]) / scale,
            ],
            dtype=np.float64,
        )
    else:
        scale = np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        quat = np.array(
            [
                (rot[1, 0] - rot[0, 1]) / scale,
                (rot[0, 2] + rot[2, 0]) / scale,
                (rot[1, 2] + rot[2, 1]) / scale,
                0.25 * scale,
            ],
            dtype=np.float64,
        )
    return _normalize_quat_wxyz(quat)


def _axis_angle_to_rotmat(axis_angle: Any) -> np.ndarray:
    vec = np.asarray(axis_angle, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)

    axis = vec / angle
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return (
        np.eye(3, dtype=np.float64)
        + np.sin(angle) * skew
        + (1.0 - np.cos(angle)) * (skew @ skew)
    )
