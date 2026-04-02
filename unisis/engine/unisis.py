"""
Unisis main class: physics engine platform, backend service, Unity bidirectional sync, step hooks.
Public API uses only Unisis enums and config; no exposure of the underlying engine.
"""

from typing import Any, Callable, Dict, List, Optional, Type

from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    ServiceConfig,
    SimOptionsConfig,
)
from unisis.engine.data.recording import (
    DefaultObservationCollector,
    LegacyRecordingBackend,
    LeRobotDatasetBackend,
    RecorderController,
)
from unisis.engine.registry import get_engine_class, get_entity_class
from unisis.scene.entities import BaseEntity
from unisis.scene.manager import EntityManager, SceneManager


class Unisis:
    """
    Unisis unified simulation platform.

    - Physics engine is pluggable (Genesis now; MuJoCo etc. later).
    - Run device is chosen via Device enum (CPU/GPU); no engine import in user code.
    - Service config (host, port, mesh URL) and built-in Unity sync (plugin logic internal).
    - Scene, entities, camera are Unisis-level abstractions; backend adapts.
    - Step callbacks (before/after) and Unity command handling supported.
    """

    def __init__(
        self,
        backend: str = "genesis",
        service: Optional[ServiceConfig] = None,
        device: Device = Device.CPU,
    ):
        """
        Args:
            backend: Physics engine name; currently 'genesis'.
            service: Optional. If set, enables Unity sync (address, mesh resources).
            device: Run device via Unisis enum; mapped to engine cpu/gpu internally.
        """
        self._backend_name = backend
        self._backend: Optional[BaseEngine] = None
        self._initialized = False
        self._device = device
        self._service = service

        engine_class = get_engine_class(backend)
        entity_class = get_entity_class(backend)
        self._backend = engine_class()
        self._entity_manager = EntityManager(entity_class=entity_class)
        self._scene_manager = SceneManager()

        # Unity sync: internal plugin; no genesis in user API
        self._unity_plugin = None
        self._unity_started = False
        self._unity_callbacks: Dict[str, Callable] = {}
        self._unity_sync_interval = 1
        self._step_count = 0
        self._before_step_callbacks: List[Callable[["Unisis", int], None]] = []
        self._after_step_callbacks: List[Callable[["Unisis", int], None]] = []
        self._reset_callbacks: List[Callable[[], None]] = []
        self._entities_for_mesh: List[BaseEntity] = []
        self._entity_creator: Optional[Any] = None
        self._ee_tracking_config: Optional[tuple] = (
            None  # (robot_entity, target_entity, ee_link_name, motors_dof_idx)
        )
        self._sensor_handles: Dict[
            str, tuple
        ] = {}  # handle_id -> (backend_obj, config, kind)
        self._sensor_counter = 0
        self._recorder_controller: Optional[RecorderController] = None

    def initialize(self, **kwargs) -> None:
        """Initialize the engine. Device is set at construction; pass other engine kwargs here."""
        if not self._backend:
            raise RuntimeError("Backend not set")
        if not self._backend.is_available():
            raise RuntimeError(f"Backend '{self._backend_name}' is not available")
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
        """Start sync service (call before create_scene). No-op if no service config or already started. On failure, clears sync state and returns without raising."""
        if self._service is None:
            return
        if self._unity_started:
            return
        try:
            from unisis.engine.sync.plugin import UnitySyncPlugin
            from unisis.engine.transports import TCP

            transport = TCP(host=self._service.host, port=self._service.port)
            state_collector = (
                self._backend.get_state_collector() if self._backend else None
            )
            mesh_collector = (
                self._backend.get_mesh_collector() if self._backend else None
            )
            self._unity_plugin = UnitySyncPlugin(
                transport=transport,
                mesh_http_port=self._service.mesh_http_port,
                mesh_url_host=self._service.mesh_url_host,
                state_collector=state_collector,
                mesh_collector=mesh_collector,
            )
            started = self._unity_plugin.start()
            if not started:
                self._unity_plugin = None
                self._unity_started = False
                return
            self._unity_started = True
            print(
                f"[Unity] Sync service started, listening on {self._service.host}:{self._service.port}. Start this process first, then run Unity."
            )
        except Exception as e:
            print(f"[WARNING] Sync connection failed: {e}")
            self._service = None
            self._unity_plugin = None
            self._unity_started = False

    def stop_sync(self) -> None:
        """Stop sync service."""
        if self._unity_plugin is not None:
            self._unity_plugin.stop()
            self._unity_plugin = None
        self._unity_started = False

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
        **kwargs: Any,
    ) -> Any:
        """
        Create scene. camera/sim_options/rigid_options are converted to backend params.
        If service is set and enable_unity_sync is True, start_sync is called when not yet started.
        """
        if not self._backend:
            raise RuntimeError("Backend not initialized. Call initialize() first.")

        if self._service is not None and enable_unity_sync and not self._unity_started:
            self.start_sync()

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

        if self._unity_plugin is not None and scene is not None:
            self._unity_plugin.wrap_scene_step(
                scene, sync_interval=self._unity_sync_interval
            )
            for entity in self._entities_for_mesh:
                if entity.get_backend_index() is not None:
                    self._unity_plugin.register_entity_for_mesh(entity)
            for entity in self._entity_manager.get_all_entities():
                if (
                    entity.type in ("mjcf", "urdf")
                    and entity.get_backend_index() is not None
                    and entity not in self._entities_for_mesh
                ):
                    self._unity_plugin.register_entity_for_mesh(entity)

        if auto_build:
            self.build_scene()
        return scene

    def build_scene(self, sync_entity_pose: bool = True, **kwargs: Any) -> None:
        """Build scene; optionally sync Entity poses to backend. Registers EE tracking handler if set_ee_tracking was called."""
        self._scene_manager.build_scene(**kwargs)
        # Keep scene reference so mesh collector can access model
        scene = self._scene_manager.get_scene()
        if scene is not None and self._unity_plugin is not None:
            self._unity_plugin.server._scene = scene
        # After build, entity_refs have idx; sync idx to entity_manager entities (get_backend_index returns _idx)
        scene = self._scene_manager.get_scene()
        entity_refs = getattr(scene, "entity_refs", None) if scene else None
        if entity_refs is not None:
            # Ensure each backend entity in entity_refs has correct idx
            for i, be in enumerate(entity_refs):
                if hasattr(be, "_set_idx"):
                    be._set_idx(i)
            # Sync to entity_manager entities: set _backend_entity and _idx
            for entity in self._entity_manager.get_all_entities():
                be = self._scene_manager.get_backend_entity(entity.id)
                if be is not None:
                    entity.set_backend_entity(be)
                    # get_backend_index() returns _idx; set entity._idx directly
                    if hasattr(entity, "_set_idx"):
                        be_idx = getattr(be, "_idx", None)
                        if be_idx is None:
                            # If be._idx not set yet, get from entity_refs position
                            try:
                                be_idx = entity_refs.index(be)
                            except ValueError:
                                be_idx = None
                        if be_idx is not None and be_idx >= 0:
                            entity._set_idx(be_idx)
        # Write config["tags"] from add_entity to entity and sync to Unity
        for entity in self._entity_manager.get_all_entities():
            t = entity.get_config_value("tags")
            if t:
                tag_list = list(t) if isinstance(t, (list, tuple)) else [t]
                entity.set_tags(tag_list)
                if (
                    self._unity_plugin is not None
                    and entity.get_backend_index() is not None
                ):
                    self._unity_plugin.register_entity_tags(entity, tag_list)
        # Register mjcf/urdf for mesh sync (same as Genesis)
        if self._unity_plugin is not None:
            all_entities = self._entity_manager.get_all_entities()
            n_mesh_type = 0
            n_with_idx = 0
            registered = 0
            for entity in all_entities:
                et = getattr(entity, "type", None) or getattr(
                    entity, "entity_type", None
                )
                if et not in ("mjcf", "urdf"):
                    continue
                n_mesh_type += 1
                idx = (
                    entity.get_backend_index()
                    if hasattr(entity, "get_backend_index")
                    else getattr(entity, "idx", None)
                )
                be = getattr(entity, "_backend_entity", None)
                be_idx_attr = getattr(be, "idx", None) if be is not None else None
                print(
                    f"[Unisis] build_scene: entity {entity.id} (type={et}), get_backend_index()={idx}, _backend_entity={be}, _backend_entity.idx={be_idx_attr}"
                )
                if idx is None or (isinstance(idx, int) and idx < 0):
                    print(
                        f"[Unisis] build_scene: entity {entity.id} skip registration (idx={idx})"
                    )
                    continue
                n_with_idx += 1
                if entity in self._entities_for_mesh:
                    print(
                        f"[Unisis] build_scene: entity {entity.id} already in _entities_for_mesh, skip"
                    )
                    continue
                print(
                    f"[Unisis] build_scene: registering entity {entity.id} (idx={idx}) for mesh sync"
                )
                self._unity_plugin.register_entity_for_mesh(entity)
                registered += 1
            if registered > 0:
                print(
                    f"[Unisis] build_scene: registered {registered} mjcf/urdf entities for mesh sync (backend_index set)"
                )
            elif all_entities and (n_mesh_type == 0 or n_with_idx == 0):
                print(
                    f"[Unisis] build_scene mesh not registered: {len(all_entities)} entities, "
                    f"mjcf/urdf={n_mesh_type}, with backend_index={n_with_idx} (no idx means no mesh sent)"
                )
        if sync_entity_pose:
            for entity in self._entity_manager.get_all_entities():
                entity.sync_to_backend()
        if self._unity_plugin is not None and self._ee_tracking_config is not None:
            (
                robot_entity,
                target_entity,
                ee_link_name,
                motors_dof_idx,
            ) = self._ee_tracking_config
            self._ee_tracking_config = None
            tgt_be = target_entity.backend_entity
            if robot_entity.backend_entity is not None and tgt_be is not None:
                import numpy as np

                from unisis.engine.commands.handler.target_tracking import (
                    TargetTrackingHandler,
                )

                dofs = (
                    motors_dof_idx
                    if motors_dof_idx is not None
                    else np.arange(robot_entity.get_joint_count() - 2)
                )
                self._unity_plugin.register_command_handler(
                    TargetTrackingHandler(
                        target_entity_idx=tgt_be.idx,
                        robot_entity=robot_entity,
                        ee_link_name=ee_link_name,
                        motors_dof_idx=dofs,
                    )
                )
        # Send camera sensor definitions to Unity for left-side camera views
        if self._unity_plugin is not None and self._sensor_handles:
            sensors_list = self._get_camera_sensors_for_sync()
            if sensors_list:
                self._unity_plugin.send_camera_sensors(sensors_list)
            # Re-send camera_sensors after each mesh send so Unity gets it even when it connects after build_scene
            self._unity_plugin.set_on_mesh_sent(
                lambda: (
                    self._unity_plugin.send_camera_sensors(
                        self._get_camera_sensors_for_sync()
                    )
                    if self._sensor_handles
                    else None
                )
            )
        # Snapshot initial state for reset_scene (after backend has joints/links from build)
        for entity in self._entity_manager.get_all_entities():
            entity.update_from_backend()
            entity.save_initial_state()

    def reset_scene(self, reset_step_count: bool = True) -> None:
        """
        Reset all entities to their initial state (as of the end of build_scene).
        Does not restart the network or re-send mesh: state is restored in the backend
        (e.g. Genesis) and the next step() will sync to Unity as usual, for a smooth reset.

        Also:
        - Clears residual physics state in the backend (external forces/torques,
          and any other engine-specific buffers) so the next step does not apply
          leftover forces (avoids robot/objects being pushed or blown away after reset).
        - Calls all registered reset callbacks (e.g. policy reset: LSTM hidden state,
          last_actions, obs history, step count) so policy does not carry over
          state from before reset.
        """
        if not self._scene_manager.is_open() or not self._scene_manager.is_built():
            return
        for entity in self._entity_manager.get_all_entities():
            entity.restore_initial_state()
            entity.sync_to_backend()
        # Clear residual state in the backend (external forces, etc.) so the next
        # step does not apply leftover forces from before reset.
        scene = self._scene_manager.get_scene()
        if (
            scene is not None
            and self._backend is not None
            and hasattr(self._backend, "clear_scene_residual_state")
        ):
            try:
                self._backend.clear_scene_residual_state(scene)
            except Exception as e:
                print(f"[Unisis] reset_scene: clear_scene_residual_state failed: {e}")
        # Run user-registered reset callbacks (e.g. policy.reset() for LSTM/history).
        for cb in self._reset_callbacks:
            try:
                cb()
            except Exception as e:
                print(f"[Unisis] reset_scene: reset callback failed: {e}")
        if reset_step_count:
            self._step_count = 0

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
        backend: str = "legacy",
        output_dir: str = "outputs",
        repo_id: Optional[str] = None,
        task: str = "",
        fps: int = 60,
        record_timing: str = "after",
        camera_configs: Optional[List[Dict[str, Any]]] = None,
        camera_handles: Optional[Dict[str, str]] = None,
        include_entity_states: bool = True,
        include_flat_state: bool = True,
        backend_config: Optional[Dict[str, Any]] = None,
        collector: Optional[Any] = None,
    ) -> RecorderController:
        """
        Register a recorder on this simulator instance.

        Args:
            backend: Recording backend name: "legacy" or "lerobot".
            output_dir: Root output directory for the dataset.
            repo_id: Dataset repo-style name (e.g. "user/my_dataset").
            task: Default task / language instruction.
            fps: Dataset FPS used by backends that need it.
            record_timing: Hook timing, "before" or "after".
            camera_configs: Optional scene camera configs to create before build.
            camera_handles: Optional mapping of image_key -> existing sensor handle.
            include_entity_states: Whether to include raw entity states in observations.
            include_flat_state: Whether to build observation.state automatically.
            backend_config: Extra backend-specific kwargs.
            collector: Optional custom collector instance.
        """
        if repo_id is None:
            raise ValueError("register_recorder requires repo_id")
        if self._recorder_controller is not None:
            raise RuntimeError(
                "A recorder is already registered on this Unisis instance."
            )

        backend_config = dict(backend_config or {})
        camera_handle_map = dict(camera_handles or {})
        camera_config_map: Dict[str, Dict[str, Any]] = {}

        if camera_configs:
            if not self.is_scene_open():
                raise RuntimeError(
                    "camera_configs require an open scene; call create_scene() first."
                )
            if self.is_scene_built():
                raise RuntimeError(
                    "camera_configs must be registered before build_scene()."
                )
            for index, config in enumerate(camera_configs):
                image_key = config.get("key", f"camera_{index}")
                handle = self.add_scene_camera(config)
                camera_handle_map[image_key] = handle
                res = config.get("res", (96, 96))
                camera_config_map[image_key] = {
                    "width": res[0],
                    "height": res[1],
                    "channels": 3,
                }

        if collector is None:
            collector = DefaultObservationCollector(
                sim=self,
                camera_handles=camera_handle_map,
                include_entity_states=include_entity_states,
                include_flat_state=include_flat_state,
            )

        if backend == "legacy":
            recorder_backend = LegacyRecordingBackend(
                output_dir=output_dir,
                repo_id=repo_id,
                language_instruction=task,
                max_frames=backend_config.pop("max_frames", None),
            )
        elif backend == "lerobot":
            recorder_backend = LeRobotDatasetBackend(
                output_dir=output_dir,
                repo_id=repo_id,
                fps=fps,
                task=task,
                image_keys=list(camera_handle_map.keys()),
                **backend_config,
            )
        else:
            raise ValueError(f"Unsupported recorder backend: {backend}")

        controller = RecorderController(
            sim=self,
            backend=recorder_backend,
            collector=collector,
            record_timing=record_timing,
            camera_configs=camera_config_map,
        )
        self.register_step_callback(record_timing, controller.on_step)
        self._recorder_controller = controller
        return controller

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
        if self._unity_plugin is not None and scene is not None:
            entity_map = self._build_entity_map()
            idx_to_unisis_entity = self._build_idx_to_unisis_entity()
            self._unity_plugin.process_commands(
                scene,
                entity_map=entity_map,
                idx_to_unisis_entity=idx_to_unisis_entity,
                callbacks=self._unity_callbacks,
            )

        for cb in self._before_step_callbacks:
            cb(self, self._step_count)

        self._scene_manager.step_scene(**kwargs)

        self._step_count += 1
        for cb in self._after_step_callbacks:
            cb(self, self._step_count)

    def step_scene(self, **kwargs: Any) -> None:
        """Run one simulation step (alias for step; backward compatible)."""
        self.step(**kwargs)

    def set_unity_sync_interval(self, interval: int) -> None:
        """Set state sync to Unity every N steps."""
        self._unity_sync_interval = max(1, interval)

    def add_entity_sensor(self, entity: BaseEntity, config: Dict[str, Any]) -> str:
        """
        Add a sensor (e.g. camera) attached to an entity link. Must be called after create_scene and before build_scene.
        config: type="camera", link=<link_name>, pos, lookat, res, fov, near, far, output=("rgb",) or ("rgb", "depth").
        pos/lookat: 3 values are simulation (Genesis) x, y, z in link-local frame. Not Unity coordinates; Unity converts internally.
        When Unity sync is enabled, this sensor is shown as a sub-view on the left in Unity.
        Returns handle_id (str) for get_sensor_output(handle_id).
        """
        if not self._scene_manager.is_open():
            raise RuntimeError(
                "add_entity_sensor requires an open scene; call create_scene first"
            )
        if self._scene_manager.is_built():
            raise RuntimeError("add_entity_sensor must be called before build_scene")
        scene = self._scene_manager.get_scene()
        if scene is None:
            raise RuntimeError("Scene is not available")
        cfg = dict(config)
        if not cfg.get("link"):
            raise ValueError("config['link'] (link name on entity) is required")
        entity_idx = (
            entity.get_backend_index()
            if hasattr(entity, "get_backend_index")
            else getattr(entity, "idx", None)
        )
        link_info = (
            entity.get_link(cfg["link"]) if hasattr(entity, "get_link") else None
        )
        link_idx_local = None
        if link_info is not None:
            link_idx_local = (
                link_info.get("index_local")
                if isinstance(link_info, dict)
                else getattr(link_info, "idx_local", None)
            )
        backend_sensor = self._backend.add_entity_sensor(scene, entity, cfg)
        self._sensor_counter += 1
        handle_id = f"sensor_{self._sensor_counter}"
        self._sensor_handles[handle_id] = (
            backend_sensor,
            cfg,
            "entity_sensor",
            entity_idx,
            link_idx_local,
        )
        return handle_id

    def add_scene_camera(self, config: Dict[str, Any]) -> str:
        """
        Add a scene-level camera (headless, for real-time rendering). Must be called after create_scene and before build_scene.
        config: pos, lookat, res, fov, output=("rgb",) or ("rgb", "depth"), GUI=False.
        pos/lookat: 3 values are simulation (Genesis) world frame (x, y, z). Not Unity coordinates; Unity converts internally.
        When Unity sync is enabled, this camera is also shown as a sub-view on the left in Unity.
        Returns handle_id for get_sensor_output(handle_id).
        """
        if not self._scene_manager.is_open():
            raise RuntimeError(
                "add_scene_camera requires an open scene; call create_scene first"
            )
        if self._scene_manager.is_built():
            raise RuntimeError(
                "add_scene_camera must be called before build_scene (backend adds camera at build time)"
            )
        scene = self._scene_manager.get_scene()
        if scene is None:
            raise RuntimeError("Scene is not available")
        cfg = dict(config)
        backend_camera = self._backend.add_scene_camera(scene, cfg)
        self._sensor_counter += 1
        handle_id = f"scene_cam_{self._sensor_counter}"
        self._sensor_handles[handle_id] = (backend_camera, cfg, "scene_camera")
        if self._unity_plugin is not None:
            sensors_list = self._get_camera_sensors_for_sync()
            if sensors_list:
                self._unity_plugin.send_camera_sensors(sensors_list)
        return handle_id

    def get_sensor_output(self, handle_id: str) -> Dict[str, Any]:
        """
        Get current frame from an entity sensor or scene camera. Returns dict with "rgb" (H,W,3) and optionally "depth" (H,W).
        """
        if handle_id not in self._sensor_handles:
            raise KeyError(f"Unknown sensor handle: {handle_id}")
        scene = self._scene_manager.get_scene()
        if scene is None:
            raise RuntimeError("Scene is not open")
        stored = self._sensor_handles[handle_id]
        backend_obj, config = stored[0], stored[1]
        kind = stored[2] if len(stored) > 2 else "entity_sensor"
        if kind == "scene_camera":
            return self._backend.get_scene_camera_output(scene, backend_obj, config)
        return self._backend.get_sensor_output(scene, backend_obj, config)

    def _get_camera_sensors_for_sync(self) -> List[Dict[str, Any]]:
        """
        Build list of camera sensor descriptors for Unity sync (entity_sensor and scene_camera).
        Each entry: kind, entity_idx (optional), link_name (optional), link_idx_local (optional),
        pos [3], lookat [3], res [w,h], fov. Used to display camera views on the left in Unity.
        """
        out = []
        for handle_id, stored in self._sensor_handles.items():
            backend_obj, config = stored[0], stored[1]
            kind = stored[2] if len(stored) > 2 else "entity_sensor"
            pos = list(config.get("pos", (0.05, 0.0, 0.02)))[:3]
            lookat = list(config.get("lookat", (0.2, 0.0, 0.0)))[:3]
            res = config.get("res", (320, 240))
            if isinstance(res, (list, tuple)) and len(res) >= 2:
                res = [int(res[0]), int(res[1])]
            else:
                res = [320, 240]
            fov = float(config.get("fov", 60.0))
            if kind == "scene_camera":
                out.append(
                    {
                        "kind": "scene_camera",
                        "handle_id": handle_id,
                        "entity_idx": -1,
                        "link_idx_local": -1,
                        "pos": pos,
                        "lookat": lookat,
                        "res": res,
                        "fov": fov,
                    }
                )
            else:
                entity_idx = stored[3] if len(stored) > 3 else None
                link_idx_local = stored[4] if len(stored) > 4 else None
                link_name = config.get("link", "")
                out.append(
                    {
                        "kind": "entity_sensor",
                        "handle_id": handle_id,
                        "entity_idx": entity_idx if entity_idx is not None else -1,
                        "link_name": link_name,
                        "link_idx_local": int(link_idx_local)
                        if link_idx_local is not None
                        else -1,
                        "pos": pos,
                        "lookat": lookat,
                        "res": res,
                        "fov": fov,
                    }
                )
        return out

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
        self._scene_manager.close_scene()
        self._sensor_handles.clear()
        for entity in self._entity_manager.get_all_entities():
            entity.set_backend_entity(None)

    def get_scene(self) -> Optional[Any]:
        """Get current backend scene object."""
        return self._scene_manager.get_scene()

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

    def sync_entities_from_scene(self) -> None:
        """Sync state from scene back to entities in EntityManager."""
        if not self._scene_manager.is_open():
            return
        for entity in self._entity_manager.get_all_entities():
            entity.update_from_backend()
