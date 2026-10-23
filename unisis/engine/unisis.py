from __future__ import annotations

"""
Unisis main class: physics engine platform, backend service, Unity bidirectional sync, step hooks.
Public API uses only Unisis enums and config; no exposure of the underlying engine.
"""

import os
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union

from unisis.engine.backend_state import pack_backend_snapshot, unpack_backend_snapshot
from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import (
    CameraConfig,
    Device,
    FrameSource,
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
from unisis.engine.registry import SUPPORTED_ENGINES, get_engine_class, get_entity_class
from unisis.engine.sensor_compat import (
    UnisisNoopSensor,
    backend_supports_physics_cameras,
    backend_supports_tactile,
    empty_camera_output,
    empty_tactile_output,
    is_noop_sensor,
    log_backend_unsupported,
)
from unisis.engine.trajectory import TrajectoryConfig, TrajectoryRecorder
from unisis.scene.entities import BaseEntity
from unisis.scene.manager import EntityManager, SceneManager

# ``service`` ctor arg omitted → load ``service`` from :func:`~unisis.engine.config.load_default`
# (``unisis/config.yaml`` or ``UNISIS_CONFIG``). Set env ``UNISIS_DISABLE_UNITY=1`` to force no service.
_SERVICE_UNSPECIFIED = object()


class Unisis:
    """
    Unisis unified simulation platform.

    - Physics engine is pluggable (Genesis, Newton, MuJoCo, PyBullet, etc.).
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
            backend: Physics engine name, e.g. ``genesis``, ``newton``, ``mujoco``, ``pybullet``.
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
        self._sensor_handles: Dict[
            str, tuple
        ] = {}  # handle_id -> (backend_obj, config, kind)
        self._sensor_counter = 0

        self._trajectory_recorder: Optional[TrajectoryRecorder] = None
        # Newton ViewerGL: is_running() can be False briefly before the window is ready; only treat
        # False as "user closed" after we have seen True once (see is_interactive_viewer_running).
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
            if self._pending_unity_visual_scene_offset is not None:
                off = self._pending_unity_visual_scene_offset
                if isinstance(off, (list, tuple)) and len(off) >= 3:
                    self._unity_plugin.server._unity_visual_scene_offset = (
                        float(off[0]),
                        float(off[1]),
                        float(off[2]),
                    )
            # TCP accept thread: re-send camera/tactile JSON only (no physics, not tied to step()).
            self._unity_plugin.server.on_client_connected = (
                self._on_unity_client_connected
            )
            started = self._unity_plugin.start()
            if not started:
                self._unity_plugin = None
                self._unity_started = False
                return
            self._unity_started = True
            self._unity_plugin.server.set_state_sync_hz(self._unity_sync_hz)
            if self._pending_unity_visual_scene_offset is not None:
                self._unity_plugin.server.set_unity_visual_scene_offset(
                    self._pending_unity_visual_scene_offset
                )
            print(
                f"[Unity] Sync service started, listening on {self._service.host}:{self._service.port}. Start this process first, then run Unity."
            )
        except Exception as e:
            print(f"[WARNING] Sync connection failed: {e}")
            self._service = None
            self._unity_plugin = None
            self._unity_started = False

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
        if self._unity_plugin is not None:
            self._unity_plugin.server.on_client_connected = None
            self._unity_plugin.stop()
            self._unity_plugin = None
        self._unity_started = False

    def _on_unity_client_connected(self) -> None:
        """
        Invoked from the TCP transport thread when Unity connects.

        Only sends sensor-definition JSON so the client can create PiP RenderTextures; does not
        touch the physics backend or step().
        """
        try:
            self.push_unity_sensor_definitions()
        except Exception as e:
            print(
                f"[Unity] on_client_connected push_unity_sensor_definitions failed: {e}"
            )

    def export_mesh_compare_snapshot(
        self, entity: BaseEntity
    ) -> Optional[Tuple[str, str]]:
        """
        Write the same mesh JSON as Unity sync (plus a compact per-link summary) under
        ``<project_root>/unisis_mesh_compare/<backend>/``. Used to diff Newton vs Genesis exports.

        Set ``UNISIS_MESH_COMPARE=1`` and ``UNISIS_MESH_COMPARE_BACKEND=newton`` or ``genesis`` before
        :meth:`initialize` / :meth:`create_scene` (the g1_29dof demo sets these unless ``--no-mesh-compare``).
        Does not require a Unity connection.
        """
        import os

        if os.environ.get("UNISIS_MESH_COMPARE", "").lower() not in (
            "1",
            "true",
            "yes",
        ):
            return None
        if self._backend is None:
            return None
        collector = None
        overrides: Dict = {}
        if self._unity_plugin is not None:
            collector = self._unity_plugin.server.mesh_data_collector
            overrides = (
                getattr(self._unity_plugin.server, "link_color_overrides", None) or {}
            )
        else:
            collector = self._backend.get_mesh_collector()
        if collector is None:
            print("[Unisis] export_mesh_compare_snapshot: no mesh collector")
            return None
        be = getattr(entity, "_backend_entity", None)
        if be is None:
            print("[Unisis] export_mesh_compare_snapshot: no backend_entity")
            return None
        scene = self._scene_manager.get_scene()
        from unisis.engine.sync.server import (
            attach_scene_to_backend_for_mesh,
            export_mesh_compare_artifacts,
        )

        attach_scene_to_backend_for_mesh(scene, be)
        mesh_data = collector.collect_mesh_data(be, link_color_overrides=overrides)
        if (
            not mesh_data
            or not isinstance(mesh_data, dict)
            or not mesh_data.get("links")
        ):
            print("[Unisis] export_mesh_compare_snapshot: empty mesh_data")
            return None
        file_path, _rel = collector.save_to_file(mesh_data)
        if not file_path:
            print("[Unisis] export_mesh_compare_snapshot: save_to_file failed")
            return None
        tag = (os.environ.get("UNISIS_MESH_COMPARE_BACKEND") or "").strip()
        if not tag:
            cn = type(collector).__name__
            if "Newton" in cn:
                tag = "newton"
            elif "Genesis" in cn:
                tag = "genesis"
            else:
                tag = "other"
        root = getattr(collector, "project_root", None) or os.getcwd()
        return export_mesh_compare_artifacts(
            mesh_data, file_path, root, tag, be, collector
        )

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
            has_plane = any(
                getattr(e, "type", None) == "plane"
                for e in self._entity_manager.get_all_entities()
            )
            if not has_plane and not self._entity_manager.has_entity(
                "__unisis_default_ground"
            ):
                self._entity_manager.prepend_entity(
                    {
                        "id": "__unisis_default_ground",
                        "type": "plane",
                        "position": [0.0, 0.0, 0.0],
                    }
                )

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
            for entity in self._entities_for_mesh:
                if entity.get_backend_index() is not None:
                    self._unity_plugin.register_entity_for_mesh(entity)
            for entity in self._entity_manager.get_all_entities():
                if (
                    entity.type in ("mjcf", "urdf", "usd", "mesh")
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
        # robot_adapter_kwargs.default_qpos (YAML): apply after build when n_dofs is valid
        if (
            self._backend is not None
            and getattr(self._backend, "name", None) == "genesis"
        ):
            from unisis.engine.genesis_engine import _apply_robot_adapter_defaults

            for entity in self._entity_manager.get_all_entities():
                et = getattr(entity, "type", None)
                if et not in ("mjcf", "urdf"):
                    continue
                be = getattr(entity, "_backend_entity", None)
                if be is None:
                    continue
                _apply_robot_adapter_defaults(be, dict(entity.config))
        # Write config["tags"] from add_entity to entity and sync to Unity.
        # RobotScenePreviewUi requires an explicit "robot" tag when *any* tags are
        # present (entity names are also sent as tags). Mark robot=True entities.
        for entity in self._entity_manager.get_all_entities():
            t = entity.get_config_value("tags")
            tag_list: list = []
            if t:
                tag_list = list(t) if isinstance(t, (list, tuple)) else [t]
            if entity.get_config_value("robot"):
                if not any(str(x).lower() == "robot" for x in tag_list):
                    tag_list = ["robot", *tag_list]
            if tag_list:
                entity.set_tags(tag_list)
                if (
                    self._unity_plugin is not None
                    and entity.get_backend_index() is not None
                ):
                    self._unity_plugin.register_entity_tags(entity, tag_list)
            # Prefer scene-config color for Unity primitive rendering (e.g. surface_color from YAML walls).
            sc = entity.get_config_value("surface_color")
            if (
                sc is not None
                and isinstance(sc, (list, tuple))
                and len(sc) >= 3
                and self._unity_plugin is not None
                and entity.get_backend_index() is not None
            ):
                color = list(sc[:4]) if len(sc) >= 4 else list(sc[:3]) + [1.0]
                self._unity_plugin.register_entity_color(entity, color)
            if (
                self._unity_plugin is not None
                and entity.get_backend_index() is not None
                and getattr(entity, "id", None)
            ):
                self._unity_plugin.register_entity_name(entity, str(entity.id))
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
                if et not in ("mjcf", "urdf", "usd", "mesh"):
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
                    f"[Unisis] build_scene: registered {registered} mjcf/urdf/usd/mesh entities for mesh sync (backend_index set)"
                )
            elif all_entities and (n_mesh_type == 0 or n_with_idx == 0):
                print(
                    f"[Unisis] build_scene mesh not registered: {len(all_entities)} entities, "
                    f"mjcf/urdf/usd/mesh={n_mesh_type}, with backend_index={n_with_idx} (no idx means no mesh sent)"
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

            # Re-send camera_sensors (and tactile_sensors) after each mesh send
            def _reapply_sensors():
                if self._sensor_handles:
                    self._unity_plugin.send_camera_sensors(
                        self._get_camera_sensors_for_sync()
                    )
                tl = self._get_tactile_sensors_for_sync()
                if tl:
                    self._unity_plugin.send_tactile_sensors(tl)

            self._unity_plugin.set_on_mesh_sent(_reapply_sensors)
            # Tactile: send definitions for right-side overlay; inject displacement into state each sync
            tactile_list = self._get_tactile_sensors_for_sync()
            if tactile_list:
                self._unity_plugin.send_tactile_sensors(tactile_list)
                self._unity_plugin.set_state_enricher(self._enrich_state_with_tactile)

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
        self._position_random_episode = getattr(self, "_position_random_episode", 0) + 1
        episode_idx = self._position_random_episode

        from unisis.validation.scene_position import (
            sample_position_from_entity_config,
            should_randomize_position_on_reset,
        )

        for entity in self._entity_manager.get_all_entities():
            cfg = entity.config
            if should_randomize_position_on_reset(cfg):
                new_pos = sample_position_from_entity_config(
                    cfg,
                    entity_id=entity.id,
                    episode_index=episode_idx,
                )
                entity.restore_initial_state()
                entity.set_position(new_pos)
                entity.sync_to_backend()
                entity.save_initial_state()
            else:
                entity.restore_initial_state()
                entity.sync_to_backend()
        scene = self._scene_manager.get_scene()
        if (
            scene is not None
            and self._backend is not None
            and hasattr(self._backend, "on_reset_scene")
        ):
            try:
                self._backend.on_reset_scene(scene)
            except Exception as e:
                print(f"[Unisis] reset_scene: on_reset_scene failed: {e}")
        # Clear residual state in the backend (external forces, etc.) so the next
        # step does not apply leftover forces from before reset.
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
        if (
            self._trajectory_recorder is not None
            and self._trajectory_recorder.config.clear_on_reset
        ):
            self._trajectory_recorder.clear()

    def save_checkpoint(self, path: Union[str, os.PathLike]) -> None:
        """
        Save full backend physics state to a checkpoint file.

        Requires a built scene and a backend that implements checkpointing (e.g. Genesis).
        Unisis entity wrappers are not serialized; restore pose/joints via :meth:`load_checkpoint`.
        """
        if self._backend is None:
            raise RuntimeError("Backend is not initialized")
        if not self._scene_manager.is_open() or not self._scene_manager.is_built():
            raise RuntimeError("Scene must be built before save_checkpoint")
        scene = self._scene_manager.get_scene()
        self._backend.save_checkpoint(scene, path)

    def load_checkpoint(
        self, path: Union[str, os.PathLike], *, sync_step_count: bool = True
    ) -> None:
        """
        Restore backend physics state from a checkpoint file, then refresh all
        Unisis entities from the backend (:meth:`sync_entities_from_scene`).

        The checkpoint must have been produced by the same backend/scene layout
        (typically :meth:`save_checkpoint` on this simulator). Unity sync happens
        on the next :meth:`step` as usual.
        """
        if self._backend is None:
            raise RuntimeError("Backend is not initialized")
        if not self._scene_manager.is_open() or not self._scene_manager.is_built():
            raise RuntimeError("Scene must be built before load_checkpoint")
        scene = self._scene_manager.get_scene()
        self._backend.load_checkpoint(scene, path)
        self.sync_entities_from_scene()
        if sync_step_count and scene is not None:
            step_index = getattr(scene, "t", None)
            if step_index is not None:
                self._step_count = int(step_index)

    def get_backend_state(self) -> Any:
        """
        Capture the current in-memory backend physics state (Genesis: ``SimState``),
        plus optional per-robot control-force overlay on Genesis.

        The returned object is only valid for :meth:`reset_backend_state` on this
        simulator while the scene layout is unchanged. This is whole-scene state, not
        per-entity Unisis snapshots (see :meth:`reset_scene`).
        """
        if self._backend is None:
            raise RuntimeError("Backend is not initialized")
        if not self._scene_manager.is_open() or not self._scene_manager.is_built():
            raise RuntimeError("Scene must be built before get_backend_state")
        scene = self._scene_manager.get_scene()
        physics = self._backend.get_backend_state(scene)
        step_index = getattr(scene, "t", self._step_count)
        try:
            step_index = int(step_index)
        except (TypeError, ValueError):
            step_index = self._step_count
        control = self._backend.capture_control_snapshot(scene, self._entity_manager)
        return pack_backend_snapshot(
            physics,
            control=control,
            step_index=step_index,
        )

    def reset_backend_state(
        self,
        state: Any = None,
        *,
        envs_idx: Any = None,
        sync_step_count: bool = True,
        run_reset_callbacks: bool = False,
    ) -> None:
        """
        Reset backend physics (Genesis: ``scene.reset``), then refresh Unisis entities.

        With ``state=None``, restores the backend's registered initial state; Genesis
        sets ``scene.t`` to zero and :attr:`_step_count` follows when ``sync_step_count``
        is true. With a snapshot from :meth:`get_backend_state`, restores that
        physics snapshot; Genesis still sets ``scene.t`` to zero, but :attr:`_step_count`
        is restored to the step index recorded at capture. Passing *state* also updates
        Genesis's registered initial state (subsequent no-arg resets use that snapshot).
        Unlike :meth:`reset_scene`, this does not use per-entity ``save_initial_state``
        snapshots.

        Unity sync happens on the next :meth:`step` as usual.
        """
        if self._backend is None:
            raise RuntimeError("Backend is not initialized")
        if not self._scene_manager.is_open() or not self._scene_manager.is_built():
            raise RuntimeError("Scene must be built before reset_backend_state")
        scene = self._scene_manager.get_scene()
        physics, control, captured_step = unpack_backend_snapshot(state)
        self._backend.reset_backend_state(scene, physics, envs_idx=envs_idx)
        self._backend.restore_control_snapshot(scene, self._entity_manager, control)
        self.sync_entities_from_scene()
        if sync_step_count:
            if captured_step is not None:
                self._step_count = int(captured_step)
            elif scene is not None:
                step_index = getattr(scene, "t", None)
                if step_index is not None:
                    self._step_count = int(step_index)
        if run_reset_callbacks:
            for cb in self._reset_callbacks:
                try:
                    cb()
                except Exception as e:
                    print(f"[Unisis] reset_backend_state: reset callback failed: {e}")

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
        output_dir: str = "output",
        repo_id: Optional[str] = None,
        task: str = "",
        fps: int = 60,
        record_hz: Optional[float] = None,
        record_clock: str = "sim",
        record_timing: str = "after",
        camera_configs: Optional[List[Dict[str, Any]]] = None,
        camera_handles: Optional[Dict[str, str]] = None,
        camera_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
        backend_config: Optional[Dict[str, Any]] = None,
        collector: Optional[Any] = None,
        action_provider: Optional[Callable[["Unisis", int], Any]] = None,
        observation_state_provider: Optional[Callable[[], Any]] = None,
        align_action_with_previous_observation: bool = False,
    ) -> RecorderController:
        """
        Register a recorder on this simulator instance.

        For SmolVLA / LeRobotDataset v3 training data, prefer
        ``unisis.engine.data.recording.register_standard_recorder`` with a
        ``RecordingSpec`` (explicit features, camera short-keys, ``use_videos=True``).

        Args:
            backend: Recording backend name: "legacy" or "lerobot".
            output_dir: Root output directory for the dataset.
            repo_id: Dataset repo-style name (e.g. "local/my_dataset").
            task: Default task / language instruction.
            fps: Dataset FPS used by backends that need it (SmolVLA: typically 30).
            record_hz: Optional sampling frequency for recorder frames.
            record_clock: ``sim`` = every N physics steps from dt; ``wall`` =
                wall-clock Hz (needed for interactive teleop so LeRobot fps
                matches what the human saw).
            record_timing: Hook timing, "before" or "after".
            camera_configs: Optional scene camera configs to create before build.
            camera_handles: Optional mapping of image_key -> existing sensor handle.
                Keys must be short names (``top``, ``wrist``), not full
                ``observation.images.*`` feature paths.
            camera_metadata: Optional mapping of image_key -> width/height/channels.
            backend_config: Extra backend-specific kwargs (e.g. ``features``,
                ``use_videos``, ``robot_type``, ``resume``).
            collector: Optional custom collector instance.
            action_provider: Optional callable returning an action at sampled steps.
            observation_state_provider: Optional callable returning observation.state.
            align_action_with_previous_observation: Pair each provider action with the
                preceding sampled observation instead of the current observation.
        """
        if repo_id is None:
            raise ValueError("register_recorder requires repo_id")
        if self._recorder_controller is not None:
            raise RuntimeError(
                "A recorder is already registered on this Unisis instance."
            )

        backend_config = dict(backend_config or {})
        camera_handle_map = dict(camera_handles or {})
        camera_config_map: Dict[str, Dict[str, Any]] = dict(camera_metadata or {})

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
                    "width": int(res[0]),
                    "height": int(res[1]),
                    "channels": 3,
                }

        if collector is None:
            collector = DefaultObservationCollector(
                sim=self,
                camera_handles=camera_handle_map,
                observation_state_provider=observation_state_provider,
            )

        if backend == "legacy":
            recorder_backend = LegacyRecordingBackend(
                output_dir=output_dir,
                repo_id=repo_id,
                language_instruction=task,
                max_frames=backend_config.pop("max_frames", None),
            )
        elif backend == "lerobot":
            # Prefer live camera_handles; avoid clashing with backend_config['image_keys'].
            lerobot_kwargs = dict(backend_config)
            image_keys = list(
                lerobot_kwargs.pop("image_keys", None) or camera_handle_map.keys()
            )
            recorder_backend = LeRobotDatasetBackend(
                output_dir=output_dir,
                repo_id=repo_id,
                fps=fps,
                task=task,
                image_keys=image_keys,
                **lerobot_kwargs,
            )
        else:
            raise ValueError(f"Unsupported recorder backend: {backend}")

        controller = RecorderController(
            sim=self,
            backend=recorder_backend,
            collector=collector,
            record_timing=record_timing,
            camera_configs=camera_config_map,
            record_hz=record_hz,
            record_clock=record_clock,
            action_provider=action_provider,
            align_action_with_previous_observation=(
                align_action_with_previous_observation
            ),
        )
        self.register_step_callback(record_timing, controller.on_step)
        self._recorder_controller = controller
        return controller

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
        """Drop the in-progress episode without writing it (failed rollout)."""
        if self._recorder_controller is None:
            raise RuntimeError(
                "No recorder registered. Call register_recorder() first."
            )
        discard = getattr(self._recorder_controller, "discard_episode", None)
        if callable(discard):
            discard()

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
        """Refresh viewer / Unity I/O without advancing simulation (for long blocking waits)."""
        scene = self._scene_manager.get_scene()
        if scene is None:
            return
        if self._unity_plugin is not None:
            try:
                entity_map = self._build_entity_map()
                idx_to_unisis_entity = self._build_idx_to_unisis_entity()
                self._unity_plugin.process_commands(
                    scene,
                    entity_map=entity_map,
                    idx_to_unisis_entity=idx_to_unisis_entity,
                    callbacks=self._unity_callbacks,
                    unisis=self,
                )
            except Exception:
                pass
        if self._backend_name == "newton":
            pump = getattr(scene, "_viewer_pump_events_only", None)
            if callable(pump):
                try:
                    pump()
                except Exception:
                    pass
            return
        visualizer = getattr(scene, "visualizer", None)
        if visualizer is not None and getattr(visualizer, "is_built", False):
            try:
                lock = getattr(visualizer, "viewer_lock", None)
                if lock is not None:
                    with lock:
                        visualizer.update(force=False, auto=True)
                else:
                    visualizer.update(force=False, auto=True)
            except Exception:
                pass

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
                unisis=self,
            )
            spring_handler = getattr(
                self._unity_plugin.server, "spring_drag_handler", None
            )
            if spring_handler is not None:
                spring_handler.apply_active_forces(scene)
            server = self._unity_plugin.server
            if getattr(server, "_resync_after_connect", False):
                server._resync_after_connect = False
                if server.transport.is_connected():
                    print(
                        "[UnitySync] Post-connect resync: sending meshes and scene state to Unity"
                    )
                    server.send_state(scene)

        for cb in self._before_step_callbacks:
            cb(self, self._step_count)

        self._scene_manager.step_scene(**kwargs)

        self._step_count += 1
        for cb in self._after_step_callbacks:
            cb(self, self._step_count)
        if self._trajectory_recorder is not None:
            self._trajectory_recorder.record_after_step(self)

    def step_scene(self, **kwargs: Any) -> None:
        """Run one simulation step (alias for step; backward compatible)."""
        self.step(**kwargs)

    def set_unity_sync_interval(self, interval: int) -> None:
        """Minimum sim steps between Unity sync attempts (server also caps Hz and pose delta)."""
        self._unity_sync_interval = max(1, interval)

    def set_unity_sync_hz(self, hz: float) -> None:
        """Cap Unity SceneState rate (default 5 Hz)."""
        self._unity_sync_hz = max(0.1, float(hz))
        if self._unity_plugin is not None and self._unity_plugin.server is not None:
            self._unity_plugin.server.set_state_sync_hz(self._unity_sync_hz)

    def add_entity_sensor(self, entity: BaseEntity, config: Dict[str, Any]) -> str:
        """
        Add a sensor (camera or tactile) attached to an entity link. Must be called after create_scene and before build_scene.

        Camera: config type="camera", link=<link_name>, pos, lookat, res, fov, near, far,
        output=("rgb",) or ("rgb", "depth"). When Unity sync is enabled, shown as a sub-view on the left.

        Tactile (Genesis physics): config type="tactile", link=<link_name>, layout="grid_on_plane"|"hemisphere"|"points".
        For grid_on_plane: grid_lo, grid_hi, normal, nx, ny. For hemisphere: radius, n_theta, n_phi.
        For points: probe_local_pos (N,3), optional probe_local_normal. Optional: probe_radius, dilate_coefficient,
        shear_coefficient, twist_coefficient, draw_debug. Use get_sensor_output(handle_id) to get {"displacement": (N,3), "n_probes": N}.

        On backends without tactile / physics cameras, Unisis registers a no-op handle, logs an orange
        English warning, and continues (cameras still sync to Unity for PiP views).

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
        sensor_type = str(cfg.get("type", "camera")).strip().lower() or "camera"
        cfg["type"] = sensor_type
        backend_name = str(self._backend_name or "").strip().lower()

        if sensor_type == "tactile" and cfg.get("track_entity_id") is not None:
            track_idxs: list[int] = []
            for entity_id in cfg["track_entity_id"]:
                tracked = self.get_entity(str(entity_id))
                if tracked is None:
                    raise ValueError(
                        f"tactile track_entity_id references unknown entity {entity_id!r}"
                    )
                tracked_idx = tracked.get_backend_index()
                if tracked_idx is None:
                    raise ValueError(
                        f"tactile track_entity_id {entity_id!r} has no backend index yet"
                    )
                track_idxs.append(int(tracked_idx))
            cfg["track_entity_idx"] = track_idxs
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

        backend_sensor: Any
        if sensor_type == "tactile" and not backend_supports_tactile(backend_name):
            log_backend_unsupported(
                "Tactile / elastomer sensing",
                backend_name,
                detail=(
                    "YAML tactile sensors are registered as no-ops; live displacement "
                    "requires backend='genesis'. Scene load continues."
                ),
                once_key=f"{backend_name}:tactile",
            )
            backend_sensor = UnisisNoopSensor(
                kind="tactile",
                reason=f"unsupported on backend={backend_name}",
            )
        elif (
            sensor_type == "camera"
            and not backend_supports_physics_cameras(backend_name)
        ):
            log_backend_unsupported(
                "Physics-engine entity cameras (RGB/depth)",
                backend_name,
                detail=(
                    "Camera definitions are still registered for Unity PiP views; "
                    "get_sensor_output(..., source=PHYSICS) returns empty frames. "
                    "Use FrameSource.UNITY when the Unity client is connected."
                ),
                once_key=f"{backend_name}:entity_camera",
            )
            backend_sensor = UnisisNoopSensor(
                kind="entity_camera",
                reason=f"no physics camera on backend={backend_name}",
            )
        else:
            try:
                backend_sensor = self._backend.add_entity_sensor(scene, entity, cfg)
            except (NotImplementedError, RuntimeError) as exc:
                log_backend_unsupported(
                    f"Entity sensor type={sensor_type!r}",
                    backend_name,
                    detail=(
                        f"Backend refused sensor registration ({exc}). "
                        "A no-op handle is used so YAML load can continue."
                    ),
                    once_key=f"{backend_name}:entity_sensor:{sensor_type}:fallback",
                )
                backend_sensor = UnisisNoopSensor(
                    kind=sensor_type,
                    reason=str(exc),
                )

        self._sensor_counter += 1
        handle_id = f"sensor_{self._sensor_counter}"
        kind = "tactile" if sensor_type == "tactile" else "entity_sensor"
        self._sensor_handles[handle_id] = (
            backend_sensor,
            cfg,
            kind,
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

        On backends without physics cameras, registers a no-op handle and logs an orange warning;
        Unity camera-sensor sync still receives the definition.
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
        backend_name = str(self._backend_name or "").strip().lower()
        if not backend_supports_physics_cameras(backend_name):
            log_backend_unsupported(
                "Physics-engine scene cameras (RGB/depth)",
                backend_name,
                detail=(
                    "Scene camera definitions are still registered for Unity PiP views; "
                    "physics RGB/depth readback is unavailable. "
                    "Use FrameSource.UNITY when the Unity client is connected."
                ),
                once_key=f"{backend_name}:scene_camera",
            )
            backend_camera: Any = UnisisNoopSensor(
                kind="scene_camera",
                reason=f"no physics scene camera on backend={backend_name}",
            )
        else:
            try:
                backend_camera = self._backend.add_scene_camera(scene, cfg)
            except (NotImplementedError, RuntimeError) as exc:
                log_backend_unsupported(
                    "Physics-engine scene cameras (RGB/depth)",
                    backend_name,
                    detail=(
                        f"Backend refused scene camera ({exc}). "
                        "A no-op handle is registered so Unity sync / YAML load can continue."
                    ),
                    once_key=f"{backend_name}:scene_camera:fallback",
                )
                backend_camera = UnisisNoopSensor(
                    kind="scene_camera",
                    reason=str(exc),
                )
        self._sensor_counter += 1
        handle_id = f"scene_cam_{self._sensor_counter}"
        self._sensor_handles[handle_id] = (backend_camera, cfg, "scene_camera")
        if self._unity_plugin is not None:
            sensors_list = self._get_camera_sensors_for_sync()
            if sensors_list:
                self._unity_plugin.send_camera_sensors(sensors_list)
        return handle_id

    def push_unity_sensor_definitions(self) -> bool:
        """
        Re-send ``camera_sensors`` and ``tactile_sensors`` JSON to Unity.

        Registration happens in ``add_entity_sensor`` / ``add_scene_camera`` / ``build_scene``;
        those sends are skipped when Unity is not connected yet. Call this after the TCP client
        connects so JointVisualizer creates RenderTextures and PiP views (and tactile overlays).
        """
        if self._unity_plugin is None:
            return False
        sl = self._get_camera_sensors_for_sync()
        tl = self._get_tactile_sensors_for_sync()
        if not sl and not tl:
            return True
        ok = True
        if sl and not self._unity_plugin.send_camera_sensors(sl):
            ok = False
        if tl and not self._unity_plugin.send_tactile_sensors(tl):
            ok = False
        return ok

    def send_ui_log(
        self,
        text: str,
        *,
        time: str | None = None,
        color: str | None = None,
        entries: list[dict[str, str]] | None = None,
    ) -> bool:
        """
        Append log line(s) to the Unity log ScrollView (``UnisisLogScrollUi``).

        Pass ``text`` for one line, or ``entries`` as
        [{"time": "...", "text": "...", "color": "green"}, ...].
        ``color`` is optional (Unity default white): names ``green``/``red``/… or ``#RRGGBB``.
        """
        if self._unity_plugin is None:
            return False
        if entries is not None:
            batch = entries
        else:
            from datetime import datetime

            stamp = time if time is not None else datetime.now().strftime("%H:%M:%S")
            row: dict[str, str] = {"time": stamp, "text": str(text)}
            if color is not None and str(color).strip():
                row["color"] = str(color).strip()
            batch = [row]
        return self._unity_plugin.send_ui_log(batch)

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

    def get_tactile_sensor_backend(self, handle_id: str) -> Any:
        """
        Return the backend tactile sensor object for the given handle_id. Use this to call
        Genesis-specific APIs such as start_recording(rec_options=gs.recorders.MPLVectorFieldPlot(...))
        for live displacement plot windows. Raises if handle_id is not a tactile sensor.
        """
        if handle_id not in self._sensor_handles:
            raise KeyError(f"Unknown sensor handle: {handle_id}")
        stored = self._sensor_handles[handle_id]
        kind = stored[2] if len(stored) > 2 else "entity_sensor"
        if kind != "tactile":
            raise ValueError(
                f"Handle '{handle_id}' is not a tactile sensor (kind={kind}). "
                "get_tactile_sensor_backend is only for type='tactile' sensors."
            )
        return stored[0]

    def _fetch_unity_camera_frame_blocking(
        self, handle_id: str, timeout_s: float
    ) -> Dict[str, Any]:
        """
        Request and wait for a Unity-rendered RGB frame. Safe to run in a worker thread
        (uses only TCP transport + numpy decode; does not call Genesis/physics APIs).
        """
        if handle_id not in self._sensor_handles:
            raise KeyError(f"Unknown sensor handle: {handle_id}")
        stored = self._sensor_handles[handle_id]
        kind = stored[2] if len(stored) > 2 else "entity_sensor"
        if kind == "tactile":
            raise ValueError("Unity frame source is only supported for camera sensors.")
        if (
            self._unity_plugin is None
            or not getattr(
                self._unity_plugin.server.transport, "is_connected", lambda: False
            )()
        ):
            raise RuntimeError(
                "Unity is not connected; cannot fetch Unity-rendered frames."
            )
        import time
        import uuid

        request_id = str(uuid.uuid4())
        ok = self._unity_plugin.server.request_camera_frame(
            handle_id, request_id, format="rgb24"
        )
        if not ok:
            raise RuntimeError("Failed to request camera frame from Unity.")
        deadline = time.time() + max(0.0, float(timeout_s))
        srv = self._unity_plugin.server
        while time.time() < deadline:
            payload = srv.take_camera_frame_if_request_matches(handle_id, request_id)
            if payload is not None:
                err = payload.get("error")
                if err:
                    raise RuntimeError(f"Unity camera frame error: {err}")
                rgb, _wh = srv.decode_camera_frame_rgb24(payload)
                if rgb is None:
                    raise RuntimeError(
                        "Unity camera frame decode failed (unexpected payload)."
                    )
                return {"rgb": rgb}
            time.sleep(0.002)
        raise TimeoutError(
            f"Timed out waiting for Unity camera frame (handle_id={handle_id})."
        )

    def get_sensor_output(
        self,
        handle_id: str,
        *,
        source: FrameSource = FrameSource.PHYSICS,
        timeout_s: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Get current output from an entity sensor or scene camera. Call any time (e.g. after step()).
        Camera: returns dict with "rgb" (H,W,3) and optionally "depth" (H,W).
        Tactile: returns dict with "displacement" (N,3) and "n_probes" (int).
        """
        if handle_id not in self._sensor_handles:
            raise KeyError(f"Unknown sensor handle: {handle_id}")
        scene = self._scene_manager.get_scene()
        if scene is None:
            raise RuntimeError("Scene is not open")
        if isinstance(source, str):
            try:
                source = FrameSource(source.lower())
            except ValueError:
                source = FrameSource.PHYSICS
        elif not isinstance(source, FrameSource):
            source = FrameSource.PHYSICS
        stored = self._sensor_handles[handle_id]
        backend_obj, config = stored[0], stored[1]
        kind = stored[2] if len(stored) > 2 else "entity_sensor"
        if source == FrameSource.UNITY:
            return self._fetch_unity_camera_frame_blocking(handle_id, timeout_s)
        if is_noop_sensor(backend_obj):
            if kind == "tactile" or config.get("type") == "tactile":
                return empty_tactile_output()
            return empty_camera_output()
        if kind == "scene_camera":
            return self._backend.get_scene_camera_output(scene, backend_obj, config)
        return self._backend.get_sensor_output(scene, backend_obj, config)

    def list_rgb_camera_handles(self) -> List[str]:
        """Return handle_ids for RGB cameras (entity sensors and scene cameras, not tactile)."""
        out: List[str] = []
        for handle_id, stored in self._sensor_handles.items():
            config = stored[1] if len(stored) > 1 else {}
            kind = stored[2] if len(stored) > 2 else "entity_sensor"
            if kind == "tactile" or str(config.get("type", "")).strip().lower() == "tactile":
                continue
            if kind in ("entity_sensor", "scene_camera"):
                out.append(handle_id)
                continue
            if str(config.get("type", "camera")).strip().lower() == "camera":
                out.append(handle_id)
        return out

    def list_tactile_handles(self) -> List[str]:
        """Return handle_ids for tactile sensors."""
        out: List[str] = []
        for handle_id, stored in self._sensor_handles.items():
            config = stored[1] if len(stored) > 1 else {}
            kind = stored[2] if len(stored) > 2 else "entity_sensor"
            if kind == "tactile" or str(config.get("type", "")).strip().lower() == "tactile":
                out.append(handle_id)
        return out

    def collect_rgb_frames(
        self,
        handle_ids: Optional[List[str]] = None,
        *,
        source: FrameSource = FrameSource.PHYSICS,
    ) -> Dict[str, Any]:
        """Read RGB frames for multiple cameras.

        Returns ``{handle_id: rgb_ndarray_or_None}``. When ``handle_ids`` is None,
        uses :meth:`list_rgb_camera_handles`. Compatible with existing
        ``get_sensor_output`` / DefaultCollector flows.
        """
        ids = (
            list(handle_ids)
            if handle_ids is not None
            else self.list_rgb_camera_handles()
        )
        frames: Dict[str, Any] = {}
        for handle_id in ids:
            out = self.get_sensor_output(handle_id, source=source)
            frames[handle_id] = out.get("rgb") if isinstance(out, dict) else None
        return frames

    def collect_tactile_outputs(
        self,
        handle_ids: Optional[List[str]] = None,
        *,
        source: FrameSource = FrameSource.PHYSICS,
    ) -> Dict[str, Any]:
        """Read tactile outputs for multiple sensors.

        Returns ``{handle_id: {\"displacement\", \"n_probes\"}}``. When ``handle_ids``
        is None, uses :meth:`list_tactile_handles`.
        """
        ids = (
            list(handle_ids)
            if handle_ids is not None
            else self.list_tactile_handles()
        )
        outputs: Dict[str, Any] = {}
        for handle_id in ids:
            out = self.get_sensor_output(handle_id, source=source)
            outputs[handle_id] = out if isinstance(out, dict) else {}
        return outputs

    def get_sensor_output_async(
        self,
        handle_id: str,
        *,
        source: FrameSource = FrameSource.UNITY,
        timeout_s: float = 0.5,
    ) -> Future[Dict[str, Any]]:
        """
        Fetch a Unity-rendered camera frame on a **background thread** so the simulation loop
        is not blocked by ``timeout_s`` waiting.

        Only ``source=FrameSource.UNITY`` is supported. Physics-engine camera reads must stay on
        the main thread (backend APIs are generally not thread-safe).
        """
        if source != FrameSource.UNITY:
            raise ValueError(
                "get_sensor_output_async only supports source=FrameSource.UNITY; "
                "call get_sensor_output(..., source=FrameSource.PHYSICS) on the main thread."
            )
        ex = self._ensure_sensor_io_executor()
        return ex.submit(self._fetch_unity_camera_frame_blocking, handle_id, timeout_s)

    def apply_unity_camera_sensor_pose(self, cmd: Dict[str, Any]) -> bool:
        """
        Apply a live camera pose edit from Unity into this Unisis instance's sensor config.

        Expected cmd keys: type=camera_sensor_pose, handle_id, pos[3], lookat[3], optional fov/up.
        Mutates the same dict registered at add_scene_camera / add_entity_sensor so subsequent
        dataset metadata and re-sync use the calibrated pose without restart.
        """
        if not isinstance(cmd, dict):
            return False
        handle_id = cmd.get("handle_id")
        if not isinstance(handle_id, str) or not handle_id:
            return False
        if handle_id not in self._sensor_handles:
            return False
        stored = self._sensor_handles[handle_id]
        config = stored[1] if len(stored) > 1 else None
        if not isinstance(config, dict):
            return False

        pos = cmd.get("pos")
        lookat = cmd.get("lookat")
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            config["pos"] = [float(pos[0]), float(pos[1]), float(pos[2])]
        if isinstance(lookat, (list, tuple)) and len(lookat) >= 3:
            config["lookat"] = [float(lookat[0]), float(lookat[1]), float(lookat[2])]
        if "fov" in cmd and cmd.get("fov") is not None:
            try:
                fov = float(cmd["fov"])
                if fov > 1e-3:
                    config["fov"] = fov
            except (TypeError, ValueError):
                pass
        up = cmd.get("up")
        if isinstance(up, (list, tuple)) and len(up) >= 3:
            config["up"] = [float(up[0]), float(up[1]), float(up[2])]
        unity_euler = cmd.get("unity_euler")
        if isinstance(unity_euler, (list, tuple)) and len(unity_euler) >= 3:
            config["unity_euler"] = [
                float(unity_euler[0]),
                float(unity_euler[1]),
                float(unity_euler[2]),
            ]

        backend_obj = stored[0]
        self._try_update_backend_camera_pose(backend_obj, config)
        return True

    @staticmethod
    def _try_update_backend_camera_pose(backend_obj: Any, config: Dict[str, Any]) -> None:
        """Best-effort: update Genesis/etc. camera pose when the backend object supports it."""
        if backend_obj is None or is_noop_sensor(backend_obj):
            return
        pos = config.get("pos")
        lookat = config.get("lookat")
        if not (
            isinstance(pos, (list, tuple))
            and len(pos) >= 3
            and isinstance(lookat, (list, tuple))
            and len(lookat) >= 3
        ):
            return
        up = config.get("up")
        set_pose = getattr(backend_obj, "set_pose", None)
        if not callable(set_pose):
            return
        try:
            kwargs: Dict[str, Any] = {
                "pos": tuple(float(x) for x in pos[:3]),
                "lookat": tuple(float(x) for x in lookat[:3]),
            }
            if isinstance(up, (list, tuple)) and len(up) >= 3:
                kwargs["up"] = tuple(float(x) for x in up[:3])
            set_pose(**kwargs)
        except TypeError:
            try:
                set_pose(tuple(pos[:3]), tuple(lookat[:3]))
            except Exception:
                pass
        except Exception:
            pass

    def _get_camera_sensors_for_sync(self) -> List[Dict[str, Any]]:
        """
        Build list of camera sensor descriptors for Unity sync (entity_sensor and scene_camera).
        Tactile sensors are skipped. Each entry: kind, entity_idx (optional), link_name (optional),
        link_idx_local (optional), pos [3], lookat [3], res [w,h], fov.
        """
        out = []
        for handle_id, stored in self._sensor_handles.items():
            backend_obj, config = stored[0], stored[1]
            kind = stored[2] if len(stored) > 2 else "entity_sensor"
            if kind == "tactile":
                continue
            pos = list(config.get("pos", (0.05, 0.0, 0.02)))[:3]
            lookat = list(config.get("lookat", (0.2, 0.0, 0.0)))[:3]
            up_raw = config.get("up", (0.0, 0.0, 1.0))
            if isinstance(up_raw, (list, tuple)) and len(up_raw) >= 3:
                up = [float(up_raw[0]), float(up_raw[1]), float(up_raw[2])]
            else:
                up = [0.0, 0.0, 1.0]
            unity_euler = None
            ue_raw = config.get("unity_euler")
            if isinstance(ue_raw, (list, tuple)) and len(ue_raw) >= 3:
                unity_euler = [float(ue_raw[0]), float(ue_raw[1]), float(ue_raw[2])]
            res = config.get("res", (320, 240))
            if isinstance(res, (list, tuple)) and len(res) >= 2:
                res = [int(res[0]), int(res[1])]
            else:
                res = [320, 240]
            fov = float(config.get("fov", 60.0))
            # Optional Unity PiP feeds; omit → Unity keeps legacy rgb+depth+segment.
            outputs = config.get("outputs")
            if isinstance(outputs, str):
                outputs = [outputs]
            if isinstance(outputs, (list, tuple)):
                outputs = [
                    str(x).strip().lower()
                    for x in outputs
                    if str(x).strip()
                ]
            else:
                outputs = None

            entry: Dict[str, Any]
            if kind == "scene_camera":
                entry = {
                    "kind": "scene_camera",
                    "handle_id": handle_id,
                    "entity_idx": -1,
                    "link_idx_local": -1,
                    "pos": pos,
                    "lookat": lookat,
                    "up": up,
                    "res": res,
                    "fov": fov,
                }
            else:
                entity_idx = stored[3] if len(stored) > 3 else None
                link_idx_local = stored[4] if len(stored) > 4 else None
                link_name = config.get("link", "")
                entry = {
                    "kind": "entity_sensor",
                    "handle_id": handle_id,
                    "entity_idx": entity_idx if entity_idx is not None else -1,
                    "link_name": link_name,
                    "link_idx_local": int(link_idx_local)
                    if link_idx_local is not None
                    else -1,
                    "pos": pos,
                    "lookat": lookat,
                    "up": up,
                    "res": res,
                    "fov": fov,
                }
            if unity_euler is not None:
                entry["unity_euler"] = unity_euler
            if outputs:
                entry["outputs"] = outputs
            out.append(entry)
        return out

    def _get_tactile_sensors_for_sync(self) -> List[Dict[str, Any]]:
        """
        Build list of tactile sensor descriptors for Unity right-side overlay.
        Each entry: handle_id, entity_idx, link_name, link_idx_local, probe_positions (flat [x,y,z,...]),
        normal [3], max_magnitude, probe_radius, debug_sphere_color, debug_contact_color.
        """
        out = []
        for handle_id, stored in self._sensor_handles.items():
            kind = stored[2] if len(stored) > 2 else "entity_sensor"
            if kind != "tactile":
                continue
            if is_noop_sensor(stored[0]):
                # No live probes on this backend — skip Unity tactile overlay.
                continue
            config = stored[1]
            entity_idx = stored[3] if len(stored) > 3 else None
            link_idx_local = stored[4] if len(stored) > 4 else None
            link_name = config.get("link", "")
            layout = config.get("layout", "grid_on_plane")
            normal = list(config.get("normal", (0.0, 0.0, -1.0)))[:3]
            max_magnitude = float(config.get("max_magnitude", 1.0e-2))
            probe_radius = float(config.get("probe_radius", 0.005))
            debug_sphere_color = list(
                config.get("debug_sphere_color", (1.0, 0.5, 0.0, 0.4))
            )[:4]
            debug_contact_color = list(
                config.get("debug_contact_color", (1.0, 0.2, 0.0, 0.8))
            )[:4]
            try:
                import numpy as np

                from unisis.sensors.tactile import grid_on_plane, hemisphere

                if layout == "grid_on_plane":
                    grid_lo = tuple(config.get("grid_lo", (-0.01, -0.01, 0.0)))[:3]
                    grid_hi = tuple(config.get("grid_hi", (0.01, 0.01, 0.0)))[:3]
                    nx = int(config.get("nx", 8))
                    ny = int(config.get("ny", 8))
                    pos = grid_on_plane(grid_lo, grid_hi, normal, nx, ny)
                elif layout == "hemisphere":
                    radius = float(config.get("radius", 0.1))
                    n_theta = int(config.get("n_theta", 4))
                    n_phi = int(config.get("n_phi", 12))
                    pos = hemisphere(radius, n_theta, n_phi, lower=True)
                elif layout == "points":
                    pos = config.get("probe_local_pos")
                    if pos is not None:
                        pos = np.asarray(pos)
                        if pos.ndim == 1 and len(pos) == 3:
                            pos = pos.reshape(1, 3)
                    else:
                        continue
                else:
                    continue
                pos = np.asarray(pos)
                if pos.ndim == 3:
                    pos = pos.reshape(-1, 3)
                probe_positions = pos.flatten().tolist()
            except Exception:
                continue
            out.append(
                {
                    "handle_id": handle_id,
                    "entity_idx": int(entity_idx) if entity_idx is not None else -1,
                    "link_name": link_name,
                    "link_idx_local": int(link_idx_local)
                    if link_idx_local is not None
                    else -1,
                    "probe_positions": probe_positions,
                    "normal": normal,
                    "max_magnitude": max_magnitude,
                    "probe_radius": probe_radius,
                    "debug_sphere_color": debug_sphere_color,
                    "debug_contact_color": debug_contact_color,
                }
            )
        return out

    def _enrich_state_with_tactile(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Add tactile displacement data to state dict for Unity. Called by sync server before serialize."""
        scene = self._scene_manager.get_scene()
        if scene is None:
            return state
        tactile_list = []
        for handle_id, stored in self._sensor_handles.items():
            kind = stored[2] if len(stored) > 2 else "entity_sensor"
            if kind != "tactile":
                continue
            try:
                out = self.get_sensor_output(handle_id)
                disp = out.get("displacement")
                if disp is not None:
                    import numpy as np

                    disp = np.asarray(disp)
                    if disp.ndim == 3:
                        disp = disp.reshape(-1, 3)
                    tactile_list.append(
                        {
                            "handle_id": handle_id,
                            "displacement": disp.flatten().tolist(),
                        }
                    )
            except Exception:
                continue
        if tactile_list:
            state["tactile"] = tactile_list
        return state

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
        for entity in self._entity_manager.get_all_entities():
            entity.set_backend_entity(None)
        if self._sensor_io_executor is not None:
            self._sensor_io_executor.shutdown(wait=False, cancel_futures=True)
            self._sensor_io_executor = None

    def get_scene(self) -> Optional[Any]:
        """Get current backend scene object."""
        return self._scene_manager.get_scene()

    def is_interactive_viewer_running(self) -> bool:
        """
        Whether the backend's interactive window (if any) is still open.

        Non-Newton backends always return True. For Newton ViewerGL, ``is_running()`` may be
        False for the first frames while the window is opening; we only interpret False as
        "user closed the window" after ``is_running()`` has been True at least once.
        """
        if self._backend_name != "newton":
            return True
        scene = self._scene_manager.get_scene()
        if scene is None:
            return True
        v = getattr(scene, "_viewer", None)
        if v is None:
            self._newton_viewer_was_running = False
            return True
        if hasattr(v, "is_running"):
            running = bool(v.is_running())
            if running:
                self._newton_viewer_was_running = True
                return True
            if not self._newton_viewer_was_running:
                return True
            return False
        return True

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

    def enable_trajectory_recording(
        self, config: Optional[TrajectoryConfig] = None
    ) -> None:
        """
        Enable per-step trajectory recording (default off at construction).

        Each recorded step is a dict suitable for unisis.validation evaluation
        (object positions, optional tactile displacement, optional extra_fields_fn).

        Call disable_trajectory_recording() to stop and detach the recorder.
        """
        cfg = config or TrajectoryConfig()
        cfg.enabled = True
        self._trajectory_recorder = TrajectoryRecorder(cfg)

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
        """
        Save recorded steps. Returns path to the JSON sidecar with full data
        (.npz contains only a stub + meta filename; main payload is .meta.json).
        """
        if self._trajectory_recorder is None:
            raise RuntimeError("Trajectory recording is not enabled")
        steps = self._trajectory_recorder.get_steps()
        if not steps:
            raise RuntimeError("No trajectory steps recorded")
        out = path or self._trajectory_recorder.default_path()
        meta = self._trajectory_recorder.save_npz(out)
        return meta

    def sync_entities_from_scene(self) -> None:
        """Sync state from scene back to entities in EntityManager."""
        if not self._scene_manager.is_open():
            return
        for entity in self._entity_manager.get_all_entities():
            entity.update_from_backend()
