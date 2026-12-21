from __future__ import annotations

"""
Unisis main class: physics engine platform, backend service, Unity bidirectional sync, step hooks.
Public API uses only Unisis enums and config; no exposure of the underlying engine.
"""

import logging
import os
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Union

from unisis.engine import recording_runtime, sensor_runtime
from unisis.engine.backend_state import (
    ensure_default_ground_entity,
    get_backend_state_impl,
    load_checkpoint_impl,
    register_unity_scene_meshes,
    reset_backend_state_impl,
    reset_scene_impl,
    save_checkpoint_impl,
)
from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import (
    CameraConfig,
    Device,
    FrameSource,
    RigidOptionsConfig,
    SimOptionsConfig,
)
from unisis.engine.data.recording import (  # noqa: F401
    LeRobotDatasetBackend,
    RecorderController,
)
from unisis.engine.registry import SUPPORTED_ENGINES, get_engine_class, get_entity_class
from unisis.engine.sync import facade_bridge
from unisis.engine.trajectory import TrajectoryConfig, TrajectoryRecorder
from unisis.scene.entities import BaseEntity
from unisis.scene.manager import EntityManager, SceneManager
from unisis.sensors.base import SensorRecord

logger = logging.getLogger(__name__)

# ``service`` ctor arg omitted → load ``service`` from :func:`~unisis.engine.config.load_default`
# (``unisis/config.yaml`` or ``UNISIS_CONFIG``). Set env ``UNISIS_DISABLE_UNITY=1`` to force no service.
_SERVICE_UNSPECIFIED = object()


class Unisis:
    """
    Unisis unified simulation platform.

    - Physics engine is pluggable (Genesis, Newton, MuJoCo, etc.).
    - Run device is chosen via Device enum (CPU/GPU); no engine import in user code.
    - Service config (host, port, mesh URL) and built-in Unity sync (plugin logic internal).
    - Scene, entities, camera are Unisis-level abstractions; backend adapts.
    - Step callbacks (before/after) and Unity command handling supported.
    """

    def __init__(
        self,
        backend: str = "genesis",
        service: Any = _SERVICE_UNSPECIFIED,
        device: Device = Device.CPU,
    ):
        """
        Args:
            backend: Physics engine name, e.g. ``genesis``, ``newton``, ``mujoco``.
            service: If omitted, loads from ``load_default()`` (Unity host/port from config).
                Pass ``None`` explicitly to disable Unity sync. Env ``UNISIS_DISABLE_UNITY=1`` treats
                omitted service as ``None`` (CI / headless).
            device: Run device via Unisis enum; mapped to engine cpu/gpu internally.
        """
        self._backend_name = backend
        self._backend: Optional[BaseEngine] = None
        self._initialized = False
        self._device = device
        if service is _SERVICE_UNSPECIFIED:
            if os.environ.get("UNISIS_DISABLE_UNITY", "").strip().lower() in (
                "1",
                "true",
                "yes",
            ):
                self._service = None
            else:
                from unisis.engine.config import load_default

                self._service = load_default().get("service")
        else:
            self._service = service

        engine_class = get_engine_class(backend)
        entity_class = get_entity_class(backend)
        self._backend = engine_class()
        self._entity_manager = EntityManager(entity_class=entity_class)
        self._scene_manager = SceneManager()

        # Unity sync: internal plugin; no genesis in user API
        self._unity_plugin = None
        self._unity_started = False
        self._pending_unity_visual_scene_offset: Optional[Any] = None
        self._unity_callbacks: Dict[str, Callable] = {}
        self._unity_sync_interval = 1
        self._unity_sync_hz = 5.0
        self._step_count = 0
        self._sim_dt_seconds: Optional[float] = None
        self._before_step_callbacks: List[Callable[["Unisis", int], None]] = []
        self._after_step_callbacks: List[Callable[["Unisis", int], None]] = []
        self._reset_callbacks: List[Callable[[], None]] = []
        self._entities_for_mesh: List[BaseEntity] = []
        self._entity_creator: Optional[Any] = None
        self._ee_tracking_config: Optional[tuple] = (
            None  # (robot_entity, target_entity, ee_link_name, motors_dof_idx)
        )
        self._sensor_handles: dict[str, SensorRecord] = {}
        self._sensor_counter = 0

        self._trajectory_recorder: Optional[TrajectoryRecorder] = None
        # ViewerGL can report False before its first ready frame.
        self._newton_viewer_was_running: bool = False

        self._recorder_controller: Optional[RecorderController] = None
        # Background fetch for Unity-rendered camera frames (TCP wait; does not touch physics scene).
        self._sensor_io_executor: Optional[ThreadPoolExecutor] = None

    def _ensure_sensor_io_executor(self) -> ThreadPoolExecutor:
        if self._sensor_io_executor is None:
            self._sensor_io_executor = ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="unisis_sensor_io"
            )
        return self._sensor_io_executor

    def initialize(self, **kwargs) -> None:
        """Initialize the engine. Device is set at construction; pass other engine kwargs here."""
        if not self._backend:
            raise RuntimeError("Backend not set")
        if not self._backend.is_available():
            extra = SUPPORTED_ENGINES.get(self._backend_name, {}).get("uv_extra")
            hint = f" Try: uv sync --extra {extra}" if extra else ""
            raise RuntimeError(
                f"Backend '{self._backend_name}' is not available.{hint}"
            )
        self._backend.initialize(device=self._device, **kwargs)
        self._initialized = True

    def _to_backend_scene_kwargs(
        self,
        camera: Optional[CameraConfig] = None,
        sim_options: Optional[SimOptionsConfig] = None,
        rigid_options: Optional[RigidOptionsConfig] = None,
        show_viewer: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Convert Unisis camera/sim config to backend create_scene kwargs via backend.to_scene_kwargs."""
        if self._backend is None:
            return dict(kwargs, show_viewer=show_viewer)
        return self._backend.to_scene_kwargs(
            camera=camera,
            sim_options=sim_options,
            rigid_options=rigid_options,
            show_viewer=show_viewer,
            **kwargs,
        )

    def start_sync(self) -> None:
        """Start sync before scene creation; fail explicitly if a configured service cannot start."""
        facade_bridge.start_sync_impl(self)

    def set_unity_visual_scene_offset(self, offset: Optional[Any]) -> None:
        """
        Optional ``[x, y, z]`` translation sent to Unity for the synced scene root only; physics is unchanged.

        Typical source: ``scene.offset`` in validation YAML. Pass ``None`` to clear.
        """
        self._pending_unity_visual_scene_offset = offset
        if self._unity_plugin is None:
            return
        self._unity_plugin.server.set_unity_visual_scene_offset(offset)

    def set_unity_scene_cache_meta(
        self,
        *,
        cache_profile: Optional[str] = None,
        sync_port: Optional[int] = None,
    ) -> None:
        if self._unity_plugin is None:
            return
        self._unity_plugin.server.set_unity_scene_cache_meta(
            cache_profile=cache_profile, sync_port=sync_port
        )

    def set_unity_click_god_view(self, enabled: bool) -> None:
        """
        When True, Unity treats clicks on this sync as god-view (no workstation focus / dim).

        Typical source: ``scene.unity.click_mode: god_view`` in validation YAML.
        """
        if self._unity_plugin is None:
            return
        self._unity_plugin.server.set_unity_click_god_view(bool(enabled))

    def stop_sync(self) -> None:
        """Stop sync service."""
        facade_bridge.stop_sync_impl(self)

    def _on_unity_client_connected(self) -> None:
        """Send sensor definitions when Unity connects without blocking simulation."""
        try:
            self.push_unity_sensor_definitions()
        except Exception as exc:
            logger.warning("push_unity_sensor_definitions on connect failed: %s", exc)

    def register_entity_for_mesh(self, entity: BaseEntity) -> None:
        """Register entity for mesh data sent to Unity (call after build_scene)."""
        if entity not in self._entities_for_mesh:
            self._entities_for_mesh.append(entity)
        if self._unity_plugin is not None and entity.get_backend_index() is not None:
            self._unity_plugin.register_entity_for_mesh(entity)

    def register_entity_tags(self, entity: BaseEntity, tags: List[str]) -> None:
        """Set entity's Unisis tags and sync to Unity with state."""
        entity.set_tags(tags)
        if self._unity_plugin is not None and entity.get_backend_index() is not None:
            self._unity_plugin.register_entity_tags(entity, tags)

    def set_link_color(
        self, entity: BaseEntity, link_name: str, color: List[float]
    ) -> None:
        """Override color by link, takes effect next time mesh is sent. color is [r,g,b,a], 0~1. Must be called after build_scene and before mesh is sent."""
        if self._unity_plugin is not None and entity.get_backend_index() is not None:
            self._unity_plugin.register_link_color(entity, link_name, color)

    def register_entity_name(self, entity: BaseEntity, name: str) -> None:
        """Set entity display name; sent to Unity with state."""
        if self._unity_plugin is not None and entity.get_backend_index() is not None:
            self._unity_plugin.register_entity_name(entity, name)

    def register_entity_color(self, entity: BaseEntity, color: List[float]) -> None:
        """Set preferred entity color for Unity primitive rendering."""
        if self._unity_plugin is not None and entity.get_backend_index() is not None:
            self._unity_plugin.register_entity_color(entity, color)

    def register_unity_command_handler(self, handler: Any) -> None:
        """Register a custom Unity command handler."""
        if self._unity_plugin is not None:
            self._unity_plugin.register_command_handler(handler)

    def set_unity_callbacks(self, **callbacks: Callable) -> None:
        """Set Unity command callbacks (e.g. on_create_entity, on_action_command, on_entity_command)."""
        self._unity_callbacks.update(callbacks)

    def set_ee_tracking(
        self,
        robot_entity: BaseEntity,
        target_entity: BaseEntity,
        ee_link_name: str = "hand",
        motors_dof_idx: Optional[Any] = None,
    ) -> None:
        """Enable end-effector tracking: when the target entity is moved (e.g. dragged in client), the robot EE follows. Registered internally at build time; no app-level register_* needed."""
        self._ee_tracking_config = (
            robot_entity,
            target_entity,
            ee_link_name,
            motors_dof_idx,
        )

    def set_entity_creator(self, creator: Any) -> None:
        """Set entity pool creator for remote creation from Unity; sets transport/server and merges entity_map."""
        self._entity_creator = creator
        if self._unity_plugin is not None and hasattr(creator, "set_transport"):
            creator.set_transport(self._unity_plugin.server.transport)
        if self._unity_plugin is not None and hasattr(creator, "set_server"):
            creator.set_server(self._unity_plugin.server)

    def _build_entity_map(self) -> Dict[int, Any]:
        """Build backend entity idx -> backend entity for process_commands."""
        scene = self._scene_manager.get_scene()
        if scene is None:
            return {}
        entity_map = {}
        for entity in self._entity_manager.get_all_entities():
            be = self._scene_manager.get_backend_entity(entity.id)
            if be is not None and hasattr(be, "idx"):
                entity_map[be.idx] = be
        if self._entity_creator is not None and hasattr(
            self._entity_creator, "get_entity_map_update"
        ):
            entity_map.update(self._entity_creator.get_entity_map_update())
        return entity_map

    def _build_idx_to_unisis_entity(self) -> Dict[int, BaseEntity]:
        """Build backend entity idx -> Unisis entity for handlers (engine-agnostic control)."""
        idx_to_unisis = {}
        for entity in self._entity_manager.get_all_entities():
            be = entity.backend_entity
            if be is not None and hasattr(be, "idx"):
                idx_to_unisis[be.idx] = entity
        return idx_to_unisis

    def create_scene(
        self,
        auto_build: bool = True,
        camera: Optional[CameraConfig] = None,
        sim_options: Optional[SimOptionsConfig] = None,
        rigid_options: Optional[RigidOptionsConfig] = None,
        show_viewer: bool = False,
        enable_unity_sync: bool = True,
        add_default_ground: bool = False,
        **kwargs: Any,
    ) -> Any:
        """
        Create scene. camera/sim_options/rigid_options are converted to backend params.
        If service is set and enable_unity_sync is True, start_sync is called when not yet started.

        If ``add_default_ground`` is True and no entity has ``type=="plane"``, a default infinite
        plane at the origin is prepended (Genesis: explicit plane entity; Newton: matches an
        explicit plane so ``build()`` does not add a second ground).
        Defaults to False; set True when you want an implicit floor without a YAML plane entity.
        """
        if not self._backend:
            raise RuntimeError("Backend not initialized. Call initialize() first.")

        if self._service is not None and enable_unity_sync and not self._unity_started:
            self.start_sync()

        if sim_options is None:
            sim_options = SimOptionsConfig()

        if add_default_ground:
            ensure_default_ground_entity(self)

        backend_kwargs = self._to_backend_scene_kwargs(
            camera=camera,
            sim_options=sim_options,
            rigid_options=rigid_options,
            show_viewer=show_viewer,
            **kwargs,
        )
        entities = self._entity_manager.get_all_entities()
        scene = self._scene_manager.create_scene(
            self._backend, entities, **backend_kwargs
        )
        self._sim_dt_seconds = float(sim_options.dt)

        if self._unity_plugin is not None and scene is not None:
            self._unity_plugin.wrap_scene_step(
                scene, sync_interval=self._unity_sync_interval
            )
            register_unity_scene_meshes(self)

        if auto_build:
            self.build_scene()
        return scene

    def _sync_backend_entity_indices(self, scene: Any) -> None:
        entity_refs = getattr(scene, "entity_refs", None) if scene else None
        if entity_refs is None:
            return
        for i, be in enumerate(entity_refs):
            if hasattr(be, "_set_idx"):
                be._set_idx(i)
        for entity in self._entity_manager.get_all_entities():
            be = self._scene_manager.get_backend_entity(entity.id)
            if be is None:
                continue
            entity.set_backend_entity(be)
            if hasattr(entity, "_set_idx"):
                be_idx = getattr(be, "_idx", None)
                if be_idx is None:
                    try:
                        be_idx = entity_refs.index(be)
                    except ValueError:
                        be_idx = None
                if be_idx is not None and be_idx >= 0:
                    entity._set_idx(be_idx)

    def _apply_genesis_robot_adapter_defaults(self) -> None:
        if (
            self._backend is None
            or getattr(self._backend, "name", None) != "genesis"
        ):
            return
        from unisis.engine.genesis_engine import _apply_robot_adapter_defaults

        for entity in self._entity_manager.get_all_entities():
            if getattr(entity, "type", None) not in ("mjcf", "urdf"):
                continue
            be = getattr(entity, "_backend_entity", None)
            if be is not None:
                _apply_robot_adapter_defaults(be, dict(entity.config))

    def build_scene(self, sync_entity_pose: bool = True, **kwargs: Any) -> None:
        """Build scene, bind backend entity indices/poses, and attach Unity sync hooks."""
        self._scene_manager.build_scene(**kwargs)
        scene = self._scene_manager.get_scene()
        if scene is not None and self._unity_plugin is not None:
            self._unity_plugin.server._scene = scene
        self._sync_backend_entity_indices(scene)
        sensor_runtime.refresh_entity_sensors_after_build(self)
        self._apply_genesis_robot_adapter_defaults()
        facade_bridge.register_scene_entities_with_unity(self)
        if sync_entity_pose:
            for entity in self._entity_manager.get_all_entities():
                entity.sync_to_backend()
        facade_bridge.attach_ee_tracking_and_sensors_to_unity(self)
        for entity in self._entity_manager.get_all_entities():
            entity.update_from_backend()
            entity.save_initial_state()

    def reset_scene(self, reset_step_count: bool = True) -> None:
        """Reset all entities to their initial state and invoke reset callbacks."""
        reset_scene_impl(self, reset_step_count=reset_step_count)

    def save_checkpoint(self, path: Union[str, os.PathLike]) -> None:
        """Save full backend physics state to a checkpoint file."""
        save_checkpoint_impl(self, path)

    def load_checkpoint(
        self, path: Union[str, os.PathLike], *, sync_step_count: bool = True
    ) -> None:
        """Restore backend physics state from a checkpoint file and refresh entities."""
        load_checkpoint_impl(self, path, sync_step_count=sync_step_count)

    def get_backend_state(self) -> Any:
        """Capture the current in-memory backend physics state plus control overlay."""
        return get_backend_state_impl(self)

    def reset_backend_state(
        self,
        state: Any = None,
        *,
        envs_idx: Any = None,
        sync_step_count: bool = True,
        run_reset_callbacks: bool = False,
    ) -> None:
        """Reset backend physics state and refresh Unisis entities."""
        reset_backend_state_impl(
            self,
            state,
            envs_idx=envs_idx,
            sync_step_count=sync_step_count,
            run_reset_callbacks=run_reset_callbacks,
        )

    def register_reset_callback(self, callback: Callable[[], None]) -> None:
        """
        Register a callback to be run during reset_scene() (after entity state
        restore and backend residual state clear). Use for resetting policy state
        (e.g. LSTM hidden, last_actions, obs history, step count) so the next
        episode does not carry over control state from before reset.
        """
        self._reset_callbacks.append(callback)

    def register_step_callback(
        self,
        when: str,
        callback: Callable[["Unisis", int], None],
    ) -> None:
        """Register a step callback. when is 'before' or 'after'; callback(sim, step_index)."""
        if when == "before":
            self._before_step_callbacks.append(callback)
        elif when == "after":
            self._after_step_callbacks.append(callback)
        else:
            raise ValueError("when must be 'before' or 'after'")

    def register_recorder(
        self,
        backend: str = "lerobot",
        output_dir: str = "outputs",
        repo_id: Optional[str] = None,
        task: str = "",
        fps: int = 60,
        record_hz: Optional[float] = None,
        record_clock: str = "sim",
        record_timing: str = "after",
        camera_configs: Optional[List[Dict[str, Any]]] = None,
        camera_handles: Optional[Dict[str, str]] = None,
        backend_config: Optional[Dict[str, Any]] = None,
        collector: Optional[Any] = None,
        action_provider: Optional[Callable[["Unisis", int], Any]] = None,
        observation_state_provider: Optional[Callable[[], Any]] = None,
        align_action_with_previous_observation: bool = False,
    ) -> RecorderController:
        """Register a dataset recorder on this simulator instance."""
        return recording_runtime.register_recorder_impl(
            self,
            backend=backend,
            output_dir=output_dir,
            repo_id=repo_id,
            task=task,
            fps=fps,
            record_hz=record_hz,
            record_clock=record_clock,
            record_timing=record_timing,
            camera_configs=camera_configs,
            camera_handles=camera_handles,
            backend_config=backend_config,
            collector=collector,
            action_provider=action_provider,
            observation_state_provider=observation_state_provider,
            align_action_with_previous_observation=(
                align_action_with_previous_observation
            ),
        )

    def get_sim_dt_seconds(self) -> float:
        """Return the active simulation dt in seconds."""
        if self._sim_dt_seconds is None:
            raise RuntimeError(
                "Simulation dt is unknown. Pass sim_options with dt to create_scene() "
                "before using APIs that require a sampling frequency."
            )
        return float(self._sim_dt_seconds)

    def get_recorder(self) -> Optional[RecorderController]:
        """Return the currently registered recorder controller, if any."""
        return self._recorder_controller

    def start_recording_episode(
        self,
        episode: int = 0,
        task: Optional[str] = None,
    ) -> None:
        if self._recorder_controller is None:
            raise RuntimeError(
                "No recorder registered. Call register_recorder() first."
            )
        self._recorder_controller.start_episode(episode=episode, task=task)

    def stop_recording_episode(self) -> int:
        if self._recorder_controller is None:
            raise RuntimeError(
                "No recorder registered. Call register_recorder() first."
            )
        return self._recorder_controller.stop_episode()

    def discard_recording_episode(self) -> None:
        if self._recorder_controller is None:
            raise RuntimeError(
                "No recorder registered. Call register_recorder() first."
            )
        self._recorder_controller.discard_episode()

    def finalize_recorder(self) -> str:
        if self._recorder_controller is None:
            raise RuntimeError(
                "No recorder registered. Call register_recorder() first."
            )
        return self._recorder_controller.finalize()

    def set_recorder_action(
        self, action: Any, language_instruction: Optional[str] = None
    ) -> None:
        if self._recorder_controller is None:
            raise RuntimeError(
                "No recorder registered. Call register_recorder() first."
            )
        self._recorder_controller.set_pending_action(
            action=action,
            language_instruction=language_instruction,
        )

    def pump_interactive_ui(self) -> None:
        """Refresh viewer / Unity I/O without advancing simulation."""
        facade_bridge.pump_interactive_ui_impl(self)

    def step(self, **kwargs: Any) -> None:
        """Run one step: clear external forces -> process Unity commands -> before callbacks -> engine step -> after callbacks. State sync is done inside wrapped scene.step."""
        scene = self._scene_manager.get_scene()
        # Clear external forces every step so they are not carried over (avoids constraint NaN from repeated application)
        if (
            self._backend is not None
            and scene is not None
            and hasattr(self._backend, "clear_scene_residual_state")
        ):
            self._backend.clear_scene_residual_state(scene)
        facade_bridge.step_unity_sync_impl(self, scene)

        for cb in self._before_step_callbacks:
            cb(self, self._step_count)

        self._scene_manager.step_scene(**kwargs)

        self._step_count += 1
        for cb in self._after_step_callbacks:
            cb(self, self._step_count)
        if self._trajectory_recorder is not None:
            self._trajectory_recorder.record_after_step(self)

    def set_unity_sync_interval(self, interval: int) -> None:
        """Minimum sim steps between Unity sync attempts (server also caps Hz and pose delta)."""
        self._unity_sync_interval = max(1, interval)

    def set_unity_sync_hz(self, hz: float) -> None:
        """Cap Unity SceneState rate (default 5 Hz)."""
        self._unity_sync_hz = max(0.1, float(hz))
        if self._unity_plugin is not None and self._unity_plugin.server is not None:
            self._unity_plugin.server.set_state_sync_hz(self._unity_sync_hz)

    def add_entity_sensor(self, entity: BaseEntity, config: Dict[str, Any]) -> str:
        """Register an entity-attached camera or tactile sensor before build_scene."""
        return sensor_runtime.add_entity_sensor_impl(self, entity, config)

    def add_scene_camera(self, config: Dict[str, Any]) -> str:
        """Register a scene-level camera before build_scene."""
        return sensor_runtime.add_scene_camera_impl(self, config)

    def push_unity_sensor_definitions(self) -> bool:
        """Re-send camera and tactile sensor definitions to Unity."""
        return sensor_runtime.push_unity_sensor_definitions_impl(self)

    def send_ui_log(
        self,
        text: str,
        *,
        time: str | None = None,
        color: str | None = None,
        entries: list[dict[str, str]] | None = None,
    ) -> bool:
        """Append log line(s) to the Unity log panel."""
        return facade_bridge.send_ui_log_impl(
            self, text, time=time, color=color, entries=entries
        )

    def send_ui_robot_telemetry_schema(
        self,
        robot: str,
        end_effector: str,
        dimensions: list[str],
    ) -> bool:
        if self._unity_plugin is None:
            return False
        return self._unity_plugin.send_ui_robot_telemetry_schema(
            robot, end_effector, dimensions
        )

    def send_ui_robot_telemetry(
        self,
        robot: str,
        values: list[float],
        *,
        dimensions: list[str] | None = None,
    ) -> bool:
        if self._unity_plugin is None:
            return False
        return self._unity_plugin.send_ui_robot_telemetry(
            robot, values, dimensions=dimensions
        )

    def get_sensor(self, handle_id: str) -> SensorRecord:
        """Return a sensor registration; unknown or closed handles raise KeyError."""
        return self._sensor_handles[handle_id]

    def get_tactile_sensor_backend(self, handle_id: str) -> Any:
        """Return the backend tactile sensor object for the given handle_id."""
        return sensor_runtime.get_tactile_sensor_backend_impl(self, handle_id)

    def get_sensor_output(
        self,
        handle_id: str,
        *,
        source: FrameSource = FrameSource.PHYSICS,
        timeout_s: float = 0.5,
    ) -> Dict[str, Any]:
        """Read current output from an entity sensor or scene camera."""
        return sensor_runtime.get_sensor_output_impl(
            self, handle_id, source=source, timeout_s=timeout_s
        )

    def get_sensor_output_async(
        self,
        handle_id: str,
        *,
        source: FrameSource = FrameSource.UNITY,
        timeout_s: float = 0.5,
    ) -> Future[Dict[str, Any]]:
        """Fetch a Unity-rendered camera frame on a background thread."""
        return sensor_runtime.get_sensor_output_async_impl(
            self, handle_id, source=source, timeout_s=timeout_s
        )

    def add_entity(self, entity_config: Dict[str, Any]) -> BaseEntity:
        """Add entity to EntityManager (does not affect scene until next create_scene)."""
        return self._entity_manager.add_entity(entity_config)

    def remove_entity(self, entity_id: str) -> None:
        """Remove entity from EntityManager."""
        if not self._entity_manager.has_entity(entity_id):
            raise ValueError(f"Entity with id '{entity_id}' does not exist")
        self._entity_manager.remove_entity(entity_id)

    def get_entity(self, entity_id: str) -> Optional[BaseEntity]:
        """Get entity by id."""
        return self._entity_manager.get_entity(entity_id)

    def close_scene(self, sync_state: bool = True) -> None:
        """Close scene; optionally sync state from scene back to entities first."""
        if sync_state:
            self.sync_entities_from_scene()
        self._newton_viewer_was_running = False
        self._scene_manager.close_scene()
        if self._trajectory_recorder is not None:
            self._trajectory_recorder.clear()
        self._sensor_handles.clear()
        self._entities_for_mesh.clear()
        self._step_count = 0
        if self._unity_plugin is not None:
            self._unity_plugin.server.clear_scene_state()
            self._unity_plugin._step_count = 0
        for entity in self._entity_manager.get_all_entities():
            entity.set_backend_entity(None)
        if self._sensor_io_executor is not None:
            self._sensor_io_executor.shutdown(wait=False, cancel_futures=True)
            self._sensor_io_executor = None

    def get_scene(self) -> Optional[Any]:
        """Get current backend scene object."""
        return self._scene_manager.get_scene()

    def is_interactive_viewer_running(self) -> bool:
        """Return whether the backend interactive viewer window is still open."""
        return facade_bridge.is_interactive_viewer_running_impl(self)

    def is_scene_open(self) -> bool:
        return self._scene_manager.is_open()

    def is_scene_built(self) -> bool:
        return self._scene_manager.is_built()

    def is_initialized(self) -> bool:
        if not self._backend:
            return False
        return (
            self._backend.is_initialized()
            if hasattr(self._backend, "is_initialized")
            else self._initialized
        )

    def get_backend(self) -> Optional[BaseEngine]:
        return self._backend

    def get_entity_manager(self) -> EntityManager:
        return self._entity_manager

    def get_scene_manager(self) -> SceneManager:
        return self._scene_manager

    def get_step_count(self) -> int:
        """Current step index."""
        return self._step_count

    def enable_trajectory_recording(self, config: Optional[TrajectoryConfig] = None) -> None:
        """Enable per-step trajectory recording."""
        recording_runtime.enable_trajectory_recording_impl(self, config)

    def disable_trajectory_recording(self) -> None:
        """Stop recording and detach the recorder (does not delete saved files)."""
        self._trajectory_recorder = None

    def is_trajectory_recording_enabled(self) -> bool:
        return self._trajectory_recorder is not None

    def get_trajectory_steps(self) -> List[Dict[str, Any]]:
        """Return a copy of recorded steps, or empty list if recording is off."""
        if self._trajectory_recorder is None:
            return []
        return list(self._trajectory_recorder.get_steps())

    def clear_trajectory(self) -> None:
        """Clear in-memory trajectory buffer without disabling recording."""
        if self._trajectory_recorder is not None:
            self._trajectory_recorder.clear()

    def save_trajectory(self, path: Optional[str] = None) -> str:
        """Save recorded steps and return path to the JSON sidecar."""
        return recording_runtime.save_trajectory_impl(self, path)

    def sync_entities_from_scene(self) -> None:
        """Sync state from scene back to entities in EntityManager."""
        if not self._scene_manager.is_open():
            return
        for entity in self._entity_manager.get_all_entities():
            entity.update_from_backend()
