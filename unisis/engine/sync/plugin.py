"""
Unity Sync Plugin - Provides simple interface to add Unity sync functionality to existing code

This plugin extracts Unity sync functionality from control_franka_u3d_sync.py,
making it usable as a standalone plugin without modifying existing code.

Usage example:
    from unisis.engine.sync.plugin import UnitySyncPlugin
    from unisis.engine.transports import TCP

    # Create transport layer (default uses TCP)
    transport = TCPTransport(host='127.0.0.1', port=8888)

    # Create plugin
    plugin = UnitySyncPlugin(transport=transport)
    plugin.start()

    # Register entities that need mesh data sent after scene.build()
    plugin.register_entity_for_mesh(franka)

    # Wrap scene.step() method to automatically sync state
    plugin.wrap_scene_step(scene, sync_interval=1)

    # Process Unity commands in main loop
    for i in range(steps):
        plugin.process_commands(scene, entity_map, callbacks)
        # ... existing control code ...
        scene.step()

    plugin.stop()

    Or use convenience method (auto-create TCP transport):
    plugin = UnitySyncPlugin(host='127.0.0.1', port=8888)
    plugin.start()
"""

import time

from unisis.engine.exceptions import MeshExportError, SendDataError
from unisis.engine.transports import TCP, Transport

# Backward compatibility
UnitySyncTransport = Transport
TCPTransport = TCP

from unisis.engine.commands.handler.action import ActionHandler
from unisis.engine.sync.server import UnitySyncServer


class UnitySyncPlugin:
    """
    Unity Sync Plugin - Provides simple interface to add Unity sync functionality to existing code

    Usage (Method 1: Use default TCP transport):
        plugin = UnitySyncPlugin(host='127.0.0.1', port=8888)
        plugin.start()

    Usage (Method 2: Custom transport layer):
        from unisis.engine.transports import TCP, GRPCTransport
        transport = TCP(host='127.0.0.1', port=8888)
        # or transport = GRPCTransport(...)
        plugin = UnitySyncPlugin(transport=transport)
        plugin.start()

        # After scene.build()
        plugin.register_entity_for_mesh(robot_entity)

        # Wrap scene.step() to automatically sync state
        plugin.wrap_scene_step(scene, sync_interval=1)

        # Process Unity commands in main loop
        for i in range(steps):
            plugin.process_commands(scene, entity_map, callbacks)
            # ... existing control code ...
            scene.step()

        plugin.stop()
    """

    def __init__(
        self,
        transport: Transport = None,
        host="127.0.0.1",
        port=8888,
        mesh_http_port=8080,
        mesh_url_host=None,
        state_collector=None,
        mesh_collector=None,
    ):
        """
        Initialize plugin.

        Args:
            transport: Transport layer instance (optional, auto-creates TCPTransport if not provided).
            host: TCP server address (only used when transport is None).
            port: TCP server port (only used when transport is None).
            mesh_http_port: Port for HTTP server that serves mesh JSON at /mesh/<filename>.
                Default 8080 so Unity always receives mesh_url and loads via URL (works for both
                same-machine and server/client). Set to None to disable (Unity will use file paths only).
            mesh_url_host: Host used in mesh_url (e.g. server IP). Defaults to same as host.
            state_collector: Optional IStateCollector (e.g. from backend.get_state_collector()).
            mesh_collector: Optional IMeshCollector (e.g. from backend.get_mesh_collector()).
        """
        # If no transport provided, default to TCP transport (maintain backward compatibility)
        if transport is None:
            transport = TCP(host=host, port=port)

        from unisis.engine.config import resolve_mesh_url_host

        url_host = resolve_mesh_url_host(
            mesh_url_host if mesh_url_host is not None else host,
            bind_host=host,
        )
        self.server = UnitySyncServer(
            transport=transport,
            mesh_http_port=mesh_http_port,
            mesh_url_host=url_host,
            state_collector=state_collector,
            mesh_collector=mesh_collector,
        )
        for handler in self.server.command_router.handlers:
            if isinstance(handler, ActionHandler):
                handler.plugin = self
                break
        self._original_step = None
        self._step_count = 0
        self._sync_interval = 1

    def start(self):
        """Start Unity sync server"""
        started = self.server.start()
        if not started:
            print("[UnitySyncPlugin] Sync server failed to start")
            return False
        # Wait for Unity connection (max 10 seconds)
        print(
            "[UnitySyncPlugin] Waiting for Unity connection (please run scene in Unity)..."
        )
        for i in range(100):
            if self.server.transport.is_connected():
                break
            time.sleep(0.1)

        if not self.server.transport.is_connected():
            print(
                "[UnitySyncPlugin] Warning: Unity not connected, will continue running but won't sync data"
            )
        else:
            print("[UnitySyncPlugin] Unity connected, starting data sync")
        return True

    def stop(self):
        """Stop Unity sync server"""
        self.server.stop()

    def _entity_backend_idx(self, entity):
        """Backend entity index (Unisis entity or backend entity)."""
        if hasattr(entity, "get_backend_index") and callable(entity.get_backend_index):
            return entity.get_backend_index()
        return getattr(entity, "idx", None)

    def _try_send_mesh_data(self, entity) -> bool:
        """Send mesh on main thread; never raise on transport/export failure."""
        idx = self._entity_backend_idx(entity)
        try:
            success = self.server.send_mesh_data(entity)
        except SendDataError as e:
            print(
                f"[UnitySyncPlugin] Warning: Failed to send mesh data for entity {idx}: {e}"
            )
            return False
        except MeshExportError as e:
            print(
                f"[UnitySyncPlugin] Warning: Failed to export mesh data for entity {idx}: {e}"
            )
            return False

        if success:
            print(
                f"[UnitySyncPlugin] Mesh data for entity {idx} sent successfully, waiting for Unity to process..."
            )
        else:
            print(
                f"[UnitySyncPlugin] Warning: Failed to send mesh data for entity {idx}!"
            )
        return success

    def register_entity_for_mesh(self, entity):
        """Register entity that needs mesh data sent (Unisis or backend entity)."""
        idx = self._entity_backend_idx(entity)
        if idx is not None:
            try:
                eid = getattr(entity, "id", None)
                if eid:
                    self.server.register_entity_cache_key(idx, str(eid))
            except Exception:
                pass
        if entity not in self.server.entities_for_mesh:
            self.server.entities_for_mesh.append(entity)
            idx = self._entity_backend_idx(entity)
            print(
                f"[UnitySyncPlugin] Registered entity {idx} for mesh data transmission (total {len(self.server.entities_for_mesh)} entities)"
            )
        else:
            print(
                f"[UnitySyncPlugin] Entity {self._entity_backend_idx(entity)} already registered, skipping"
            )

        if self.server.transport.is_connected():
            idx = self._entity_backend_idx(entity)
            print(
                f"[UnitySyncPlugin] Unity connected, immediately sending mesh data for entity {idx}..."
            )
            time.sleep(0.2)
            if self._try_send_mesh_data(entity):
                time.sleep(0.5)

    def register_entity_tags(self, entity, tags):
        """Set tags for an entity; sent to Unity as EntityState.tags. Entity: Unisis or backend (must have .idx or get_backend_index())."""
        idx = self._entity_backend_idx(entity)
        if idx is not None:
            self.server.register_entity_tags(idx, list(tags))

    def register_link_color(self, entity, link_name: str, color):
        """Override color per link, takes effect when sending mesh data. Color should be [r,g,b,a] or (r,g,b,a), values 0-1."""
        idx = self._entity_backend_idx(entity)
        if idx is not None:
            self.server.register_link_color(idx, link_name, list(color))

    def register_entity_name(self, entity, name: str):
        """Set display name for an entity; sent to Unity as EntityState.name. Entity: Unisis or backend."""
        idx = self._entity_backend_idx(entity)
        if idx is not None:
            self.server.register_entity_name(idx, name)

    def register_entity_color(self, entity, color):
        """Set preferred entity color for Unity primitive rendering."""
        idx = self._entity_backend_idx(entity)
        if idx is not None:
            self.server.register_entity_color(idx, list(color))

    def wrap_scene_step(self, scene, sync_interval=1):
        """
        Wrap scene.step() to attempt Unity state sync after each call.

        Actual wire rate is capped on the server (default 5 Hz) and skips sends when
        poses change less than the configured delta threshold.
        """
        # Store scene reference so mesh collector can access model
        self.server._scene = scene

        self._sync_interval = sync_interval
        self._original_step = scene.step
        self._step_count = 0

        def wrapped_step(*args, **kwargs):
            """Wrapped step method"""
            ret = self._original_step(*args, **kwargs)
            self._step_count += 1

            if self._step_count % sync_interval == 0:
                self.server.send_state(scene)
            return ret

        scene.step = wrapped_step
        print(
            f"[UnitySyncPlugin] Wrapped scene.step(); attempt every {sync_interval} step(s), "
            f"server caps at {self.server._state_sync_hz:g} Hz with pose delta filter"
        )

    def set_state_sync_hz(self, hz: float) -> None:
        if self.server is not None:
            self.server.set_state_sync_hz(hz)

    def process_commands(
        self,
        scene,
        entity_map=None,
        idx_to_unisis_entity=None,
        callbacks=None,
        unisis=None,
    ):
        """
        Process commands from Unity

        Args:
            scene: Backend scene object (e.g. Genesis Scene)
            entity_map: Backend entity index -> backend entity (for force/entity ops)
            idx_to_unisis_entity: Backend entity index -> Unisis BaseEntity (for engine-agnostic control)
            callbacks: Callback function dictionary (on_force, on_entity_command, etc.)

        If callbacks are not provided, default handling logic will be used
        """
        if entity_map is None:
            # Auto-build entity_map from scene.entities when available (Genesis)
            entity_map = {}
            if hasattr(scene, "entities"):
                entity_map = {
                    entity.idx: entity
                    for entity in scene.entities
                    if hasattr(entity, "links") and len(entity.links) > 0
                }
        if idx_to_unisis_entity is None:
            idx_to_unisis_entity = {}

        # Check if mesh data needs to be sent (if Unity just connected)
        if (
            self.server.transport.is_connected()
            and len(self.server.entities_for_mesh) > 0
        ):
            unsent_entities = []
            for e in self.server.entities_for_mesh:
                idx = self._entity_backend_idx(e)
                if idx is not None and (
                    idx not in self.server.mesh_sent_map
                    or not self.server.mesh_sent_map[idx]
                ):
                    unsent_entities.append(e)
            if unsent_entities:
                print(
                    f"[UnitySyncPlugin] Detected Unity connected but {len(unsent_entities)} entities' mesh not sent, sending immediately..."
                )
                for entity in unsent_entities:
                    if not self.server.transport.is_connected():
                        break
                    if self._try_send_mesh_data(entity):
                        time.sleep(0.3)  # Small delay between entities
                    elif not self.server.transport.is_connected():
                        break

        # Build context and process commands through router
        context = {
            "scene": scene,
            "entity_map": entity_map,
            "idx_to_unisis_entity": idx_to_unisis_entity,
            "callbacks": callbacks,
            "server": self.server,
            "unisis": unisis,
        }
        self.server.command_router.process_pending(context)
        # Teleop / IK often sets arm targets before Unisis.step(); keep Unity joint
        # overrides winning until their persist window expires.
        try:
            from unisis.engine.commands.handler.joint import JointHandler

            JointHandler.reapply_pending_controls(entity_map)
        except Exception:
            pass

    def register_command_handler(self, handler):
        """
        Register custom command handler (extension point)

        Args:
            handler: CommandHandler instance
        """
        self.server.register_command_handler(handler)

    def send_command(self, command):
        """
        Send a command to Unity

        Args:
            command: Command dictionary to send
        """
        if self.server and hasattr(self.server, "transport"):
            try:
                import json

                json_str = json.dumps(command)
                self.server.transport.send(json_str.encode("utf-8"))
            except Exception as e:
                print(f"[UnitySyncPlugin] Failed to send command: {e}")

    def sync_state(self, scene, step_count=None):
        """Manually sync state to Unity (usually not needed if step is wrapped)"""
        if step_count is None:
            step_count = self._step_count
        if step_count % self._sync_interval == 0:
            self.server.send_state(scene)

    def send_camera_sensors(self, sensors_list: list) -> bool:
        """
        Send camera sensor definitions to Unity (for left-side camera views).
        sensors_list: from Unisis._get_camera_sensors_for_sync().
        """
        if not self.server:
            return False
        return self.server.send_camera_sensors(sensors_list)

    def send_tactile_sensors(self, sensors_list: list) -> bool:
        """
        Send tactile sensor definitions to Unity (for right-side overlay).
        sensors_list: from Unisis._get_tactile_sensors_for_sync().
        """
        if not self.server:
            return False
        return self.server.send_tactile_sensors(sensors_list)

    def send_ui_log(self, entries: list) -> bool:
        """Push log rows to Unity UnisisLogScrollUi. entries: list of {time, text}."""
        if not self.server:
            return False
        return self.server.send_ui_log(entries)

    def send_ui_robot_telemetry_schema(
        self,
        robot: str,
        end_effector: str,
        dimensions: list[str],
    ) -> bool:
        if not self.server:
            return False
        return self.server.send_ui_robot_telemetry_schema(
            robot, end_effector, dimensions
        )

    def send_ui_robot_telemetry(
        self,
        robot: str,
        values: list[float],
        *,
        dimensions: list[str] | None = None,
    ) -> bool:
        if not self.server:
            return False
        return self.server.send_ui_robot_telemetry(robot, values, dimensions=dimensions)

    def set_state_enricher(self, enricher):
        """
        Set callback to enrich state dict before sending (e.g. add tactile displacement).
        enricher: callable(state_dict) -> state_dict.
        """
        if self.server:
            self.server.set_state_enricher(enricher)

    def set_on_mesh_sent(self, callback):
        """
        Set callback to run after each successful mesh send (e.g. re-send camera_sensors so Unity gets it after mesh).
        Callback should take no args. Set to None to disable.
        """
        if self.server:
            self.server._on_mesh_sent_callback = callback
