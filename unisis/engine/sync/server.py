"""
Unity Sync Server - Business Logic Layer

Handles bidirectional communication with Unity (sending state + receiving commands),
using transport abstraction layer for network communication.
Optionally runs an HTTP server to serve mesh JSON files by URL for remote Unity clients.
"""
import base64
import errno
import json
import logging
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, List, Optional, Tuple


class _ReuseAddressHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with SO_REUSEADDR and daemon threads."""

    allow_reuse_address = True
    daemon_threads = True

    def server_bind(self):
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        super().server_bind()


from unisis.engine.commands.handler import (
    ActionHandler,
    CameraSensorPoseHandler,
    EntityHandler,
    ForceHandler,
    JointHandler,
    TeleopKeyHandler,
)
from unisis.engine.commands.handler.reset_scene import ResetSceneHandler
from unisis.engine.commands.handler.spring_drag import SpringDragHandler
from unisis.engine.commands.router import Router
from unisis.engine.data.collectors.mesh_cache import mesh_cache_dir
from unisis.engine.data.collectors.mesh_genesis import GenesisMeshCollector
from unisis.engine.data.collectors.state_genesis import GenesisStateCollector
from unisis.engine.entities.type import TypeRecognizer
from unisis.engine.exceptions import (
    ConnectionError,
    MeshExportError,
    SendDataError,
)
from unisis.engine.sync.server_mesh import _UnitySyncMeshMixin
from unisis.engine.sync.server_state import _UnitySyncStateMixin
from unisis.engine.transports import Transport

logger = logging.getLogger(__name__)


def _make_mesh_file_handler(mesh_dir: str):
    """Build a request handler class that serves mesh JSON under /mesh/ and textures under /textures/."""
    mesh_dir_abs = os.path.abspath(mesh_dir)
    textures_dir_abs = os.path.join(mesh_dir_abs, "textures")

    def _texture_content_type(name: str) -> str:
        lower = name.lower()
        if lower.endswith(".jpg") or lower.endswith(".jpeg"):
            return "image/jpeg"
        if lower.endswith(".webp"):
            return "image/webp"
        return "image/png"

    class MeshFileHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/mesh/"):
                self._serve_mesh_json()
                return
            if self.path.startswith("/textures/"):
                self._serve_texture()
                return
            self.send_error(404, "Not Found")

        def _serve_mesh_json(self):
            name = self.path[len("/mesh/") :].lstrip("/")
            if ".." in name or "/" in name or "\\" in name:
                self.send_error(403, "Forbidden")
                return
            path = os.path.join(mesh_dir_abs, name)
            if not os.path.isfile(path):
                self.send_error(404, "Not Found")
                return
            try:
                with open(path, "rb") as f:
                    data = f.read()
            except OSError:
                self.send_error(500, "Internal Server Error")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _serve_texture(self):
            name = self.path[len("/textures/") :].lstrip("/")
            if ".." in name or "/" in name or "\\" in name:
                self.send_error(403, "Forbidden")
                return
            path = os.path.join(textures_dir_abs, name)
            if not os.path.isfile(path):
                self.send_error(404, "Not Found")
                return
            try:
                with open(path, "rb") as f:
                    data = f.read()
            except OSError:
                self.send_error(500, "Internal Server Error")
                return
            self.send_response(200)
            self.send_header("Content-Type", _texture_content_type(name))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            # Suppress default per-request log; optional: use print if needed
            pass

    return MeshFileHandler


class UnitySyncServer(_UnitySyncMeshMixin, _UnitySyncStateMixin):
    """
    Business logic layer for bidirectional communication with Unity (sending state + receiving commands)

    Uses transport abstraction layer (Transport) for network communication,
    independent of specific transport implementation (TCP, gRPC, etc.)
    """

    def __init__(
        self,
        transport: Transport,
        mesh_http_port: Optional[int] = None,
        mesh_url_host: Optional[str] = None,
        state_collector=None,
        mesh_collector=None,
    ):
        """
        Initialize server.

        Args:
            transport: Transport layer instance (TCP, GRPCTransport, etc.)
            mesh_http_port: If set, start HTTP server to serve mesh JSON files at /mesh/<filename>.
                Unity can then load mesh via URL (for server/client setups).
            mesh_url_host: Host used in mesh_url (e.g. server IP or hostname). Defaults to the transport host.
                Only used when mesh_http_port is set.
            state_collector: Optional IStateCollector implementation (e.g. from backend).
                If None, defaults to GenesisStateCollector.
            mesh_collector: Optional IMeshCollector implementation (e.g. from backend).
                If None, defaults to GenesisMeshCollector.
        """
        self.transport = transport
        self.mesh_http_port = mesh_http_port
        bind_host = getattr(transport, "host", None) or "127.0.0.1"
        self._mesh_bind_host = bind_host
        from unisis.engine.config import resolve_mesh_url_host

        self.mesh_url_host = resolve_mesh_url_host(mesh_url_host, bind_host=bind_host)
        self.mesh_base_url = None  # Set in start() when HTTP server is used
        self._mesh_http_server = None
        self._mesh_http_thread = None

        # Business logic related state
        self.mesh_sent_map = {}  # Per entity_idx: TCP mesh path delivered to current Unity connection
        self.mesh_sending_map = {}  # Track whether mesh data is being sent per backend entity index
        self._resync_after_connect = (
            False  # Set on Unity connect; flushed after forced state bursts
        )
        # Unity wake/mesh settle often misses the first forced SceneState; keep forcing
        # for several steps so poses are not lost to one-shot + throttle.
        self._resync_force_remaining = 0
        self.entities_for_mesh = []  # Store entity references that need mesh data sent
        self.mesh_send_lock = threading.Lock()  # Lock for mesh sending
        self.entity_tags = {}  # entity_idx -> list of tag strings, sent to Unity as EntityState.tags
        self.entity_names = {}  # entity_idx -> display name string, sent to Unity as EntityState.name
        self.entity_colors = {}  # entity_idx -> [r,g,b,a], prefer scene-config color (e.g. surface_color)
        self.link_color_overrides = {}  # (entity_idx, link_name) -> [r,g,b,a] RGBA 0-1, override link colors when sending mesh
        self.entity_cache_keys = {}  # backend entity_idx -> stable mesh cache key (YAML id, etc.)
        self._scene = None  # Save scene reference for mesh collector to get model
        # Optional [x,y,z]: forwarded in state JSON for Unity only (does not affect physics).
        self._unity_visual_scene_offset: Optional[Tuple[float, float, float]] = None
        self._unity_click_god_view: bool = False
        self._unity_cache_profile: Optional[str] = None
        self._unity_sync_port: int = 0
        # scene_origin: monotonic seq + resend until Unity acks (avoids offset being wiped by SceneState defaults).
        self._scene_origin_seq_lock = threading.Lock()
        self._scene_origin_send_seq = 0
        self._scene_origin_acked_seq = 0
        self._scene_origin_resend_gen = 0
        self._on_mesh_sent_callback = (
            None  # Optional: call after mesh file sent (e.g. re-send camera_sensors)
        )
        # Optional: invoked from transport thread when a client connects (e.g. re-send sensor JSON).
        self.on_client_connected: Optional[Callable[[], None]] = None
        self._state_enricher = (
            None  # Optional: (state dict) -> state dict, e.g. add tactile data
        )
        self._wire_compare_state_count = (
            0  # UNISIS_WIRE_COMPARE: state snapshots written
        )
        from unisis.engine.sync.wire_state_throttle import (
            DEFAULT_POSE_DELTA_METERS,
            DEFAULT_QUAT_DELTA,
            DEFAULT_STATE_SYNC_HZ,
            state_sync_min_interval,
        )

        self._state_sync_hz = DEFAULT_STATE_SYNC_HZ
        self._state_sync_min_interval = state_sync_min_interval(DEFAULT_STATE_SYNC_HZ)
        self._last_state_send_time = 0.0
        self._last_sent_pose_snapshot = None
        self._last_sent_tactile_snapshot = None
        self._pose_delta_meters = DEFAULT_POSE_DELTA_METERS
        self._quat_delta = DEFAULT_QUAT_DELTA

        # Serializes background state serialization/sending so frames stay in order.
        self._state_send_lock = threading.Lock()
        # Camera frames pushed from Unity (on-demand). Keyed by handle_id.
        self._camera_frame_lock = threading.Lock()
        self._camera_frames = {}  # handle_id -> dict(payload)
        self._pending_ui_log_entries: list[dict[str, str | None]] = []

        # Create command router and register default handlers
        self.command_router = Router()
        self.spring_drag_handler = SpringDragHandler()
        self.command_router.register_handler(ForceHandler())
        self.command_router.register_handler(self.spring_drag_handler)
        self.command_router.register_handler(
            JointHandler()
        )  # Joint control has high priority
        self.command_router.register_handler(CameraSensorPoseHandler())
        self.command_router.register_handler(TeleopKeyHandler())
        self.command_router.register_handler(ActionHandler())
        self.command_router.register_handler(ResetSceneHandler())
        self.command_router.register_handler(EntityHandler())

        # Data collectors: use injected ones from backend or default Genesis collectors
        if state_collector is not None:
            self.state_data_collector = state_collector
        else:
            self.entity_type_recognizer = TypeRecognizer()
            self.state_data_collector = GenesisStateCollector(
                self.entity_type_recognizer
            )
        if mesh_collector is not None:
            self.mesh_data_collector = mesh_collector
        else:
            if not hasattr(self, "entity_type_recognizer"):
                self.entity_type_recognizer = TypeRecognizer()
            self.mesh_data_collector = GenesisMeshCollector(
                self.entity_type_recognizer
            )

        # Set transport layer callbacks
        self.transport.set_receive_callback(self._on_receive)
        self.transport.set_connected_callback(self._on_connected)
        self.transport.set_disconnected_callback(self._on_disconnected)

    def start(self):
        """Start server (via transport layer). Mesh JSON cache persists under outputs/render_mesh_data/.
        If mesh_http_port is set, starts HTTP server to serve mesh files by URL."""
        try:
            cache_dir = mesh_cache_dir(self.mesh_data_collector.project_root)
            os.makedirs(cache_dir, exist_ok=True)
            logger.info(f"[UnitySync] Mesh cache directory (persistent): {cache_dir}")
        except Exception as e:
            logger.warning(f"[UnitySync] Warning: could not resolve mesh cache directory: {e}")
        started = self.transport.start()
        if not started:
            return False
        if self.mesh_http_port is not None:
            self._start_mesh_http_server()
        return True

    def _start_mesh_http_server(self):
        """Start HTTP server in a daemon thread to serve outputs/render_mesh_data under /mesh/.
        If the port is in use, fall back to local file path mode instead of killing other processes.
        """
        mesh_dir = mesh_cache_dir(self.mesh_data_collector.project_root)
        os.makedirs(mesh_dir, exist_ok=True)
        handler = _make_mesh_file_handler(mesh_dir)
        port = self.mesh_http_port
        ready = threading.Event()

        def run():
            try:
                srv = _ReuseAddressHTTPServer((self._mesh_bind_host, port), handler)
                self._mesh_http_server = srv
                addr = getattr(srv, "server_address", None)
                bound_port = (
                    int(addr[1])
                    if isinstance(addr, (tuple, list))
                    and len(addr) >= 2
                    and isinstance(addr[1], int)
                    and addr[1] > 0
                    else port
                )
                self.mesh_base_url = f"http://{self.mesh_url_host}:{bound_port}"
                logger.info(
                    f"[UnitySync] Mesh HTTP server started: {self.mesh_base_url}/mesh/ "
                    f"(textures: {self.mesh_base_url}/textures/)"
                )
                ready.set()
                srv.serve_forever()
            except OSError as e:
                if e.errno == errno.EADDRINUSE:
                    self._mesh_http_server = None
                    self.mesh_base_url = None
                    logger.warning(
                        f"[UnitySync] Mesh HTTP port {port} is already in use; fallback to local file mode"
                    )
                    ready.set()
                    return
                ready.set()
                raise
            finally:
                ready.set()

        self._mesh_http_thread = threading.Thread(target=run, daemon=True)
        self._mesh_http_thread.start()
        ready.wait(timeout=2.0)

    def _on_connected(self):
        """
        Transport layer connection success callback

        Runs on the transport thread; exceptions are logged. The next simulation
        step collects and sends meshes on the main thread for backend thread safety.
        """
        logger.info("[UnitySync] Unity connected")
        self.mesh_sending_map.clear()
        # New TCP client (late connect or Unity restart): always resend mesh paths + state.
        if self.mesh_sent_map:
            logger.info(f"[UnitySync] Clearing mesh delivery flags for {len(self.mesh_sent_map)} "
                "entity(ies); will resend to this Unity connection.")
        self.mesh_sent_map.clear()
        self._resync_after_connect = True
        self._resync_force_remaining = 12
        # Allow forced resync even if poses look unchanged vs last TCP send.
        self._last_sent_pose_snapshot = None
        self._last_sent_tactile_snapshot = None

        pending = sum(
            1
            for e in self.entities_for_mesh
            if self._resolve_backend_entity(e)[1] is not None
        )
        if pending:
            logger.info(f"[UnitySync] {pending} entity mesh(es) queued for resync on next sim step "
                "(disk cache reused when available).")

        cb = self.on_client_connected
        if cb is not None:
            try:
                cb()
            except Exception as e:
                logger.warning(f"[UnitySync] on_client_connected callback failed: {e}")

        self._flush_pending_ui_logs()

        # Only push when YAML offset is already known. Avoid active=0 on connect before
        # apply_unity_scene_client_settings runs (that was zeroing UnisisScene every frame).
        if self._unity_visual_scene_offset is not None:
            self.push_scene_origin_to_unity()

    def _send_pending_meshes(self):
        """
        Send pending mesh data in background thread

        Note: This method runs in background thread, exceptions won't propagate, only logged
        """
        time.sleep(0.3)  # Wait for connection to stabilize
        logger.info("[UnitySync] Starting to send mesh data...")

        for entity in self.entities_for_mesh:
            _, idx = self._resolve_backend_entity(entity)
            if idx is None:
                continue
            if idx not in self.mesh_sent_map or not self.mesh_sent_map[idx]:
                logger.info(f"[UnitySync] Sending mesh data for entity {idx}...")
                try:
                    success = self.send_mesh_data(entity)
                    if success:
                        logger.info(f"[UnitySync] ✓ Mesh data for entity {idx} sent successfully!")
                    else:
                        logger.warning(f"[UnitySync] ✗ Failed to send mesh data for entity {idx}!")
                except ConnectionError as e:
                    logger.warning(f"[UnitySync] ✗ Failed to send mesh data for entity {idx}: {e}")
                except MeshExportError as e:
                    logger.warning(f"[UnitySync] ✗ Failed to export mesh data for entity {idx}: {e}")
                except SendDataError as e:
                    logger.warning(f"[UnitySync] ✗ Failed to send mesh data for entity {idx}: {e}")
                except Exception as e:
                    logger.error(f"[UnitySync] ✗ Unknown error while sending mesh data for entity {idx}: {e}")
                    import traceback

                    traceback.print_exc()
                # Delay so Unity can process first entity's mesh before receiving the next (multi-robot: G1 then Go2)
                time.sleep(0.8)

        logger.info("[UnitySync] All entity mesh data sending completed")

    def _on_disconnected(self):
        """Transport layer disconnection callback"""
        logger.info("[UnitySync] Unity connection disconnected")
        # Unity lost mesh state on disconnect/restart; allow path re-delivery without re-collect.
        if self.mesh_sent_map:
            logger.info(f"[UnitySync] Cleared mesh delivery flags for {len(self.mesh_sent_map)} "
                "entity(ies); disk cache preserved.")
        self.mesh_sent_map.clear()
        self.mesh_sending_map.clear()

    def _on_receive(self, cmd: dict):
        """
        Transport layer receive data callback

        Args:
            cmd: Parsed JSON dictionary
        """
        if isinstance(cmd, dict) and cmd.get("type") == "scene_origin_ack":
            try:
                s = int(cmd.get("seq", 0))
                if s > 0:
                    with self._scene_origin_seq_lock:
                        self._scene_origin_acked_seq = max(
                            self._scene_origin_acked_seq, s
                        )
            except (TypeError, ValueError):
                pass
            return
        # Unity -> Python: on-demand camera frame response
        if isinstance(cmd, dict) and cmd.get("type") == "camera_frame":
            handle_id = cmd.get("handle_id")
            if isinstance(handle_id, str) and handle_id:
                with self._camera_frame_lock:
                    self._camera_frames[handle_id] = cmd
            return
        # Route command using command router
        self.command_router.route(cmd)

    def request_camera_frame(
        self,
        handle_id: str,
        request_id: str,
        *,
        format: str = "rgb24",
    ) -> bool:
        """
        Ask Unity to capture and return the latest frame for a given camera sensor handle_id.

        Unity responds with {"type":"camera_frame", "handle_id":..., "request_id":..., ...}.
        """
        if not handle_id or not request_id or not self.transport.is_connected():
            return False
        msg = {
            "type": "camera_frame_request",
            "handle_id": handle_id,
            "request_id": request_id,
            "format": format,
        }
        json_str = json.dumps(msg) + "\n"
        send_fn = getattr(self.transport, "send_immediate", self.transport.send)
        return bool(send_fn(json_str))

    def pop_camera_frame(self, handle_id: str) -> Optional[dict]:
        """Return and remove the latest cached camera_frame payload for handle_id."""
        if not handle_id:
            return None
        with self._camera_frame_lock:
            return self._camera_frames.pop(handle_id, None)

    def take_camera_frame_if_request_matches(
        self, handle_id: str, request_id: str
    ) -> Optional[dict]:
        """
        If the cached camera_frame for handle_id matches request_id, pop and return it.
        If a cached frame exists but request_id does not match, remove it (stale) and return None
        so the waiter does not consume the wrong response.
        """
        if not handle_id or not request_id:
            return None
        with self._camera_frame_lock:
            p = self._camera_frames.get(handle_id)
            if not p:
                return None
            if p.get("request_id") == request_id:
                return self._camera_frames.pop(handle_id, None)
            # Drop stale payload (e.g. overwritten response or old request).
            self._camera_frames.pop(handle_id, None)
            return None

    @staticmethod
    def decode_camera_frame_rgb24(payload: dict):
        """
        Decode a Unity camera_frame payload in rgb24 base64 format.
        Returns (rgb_np_uint8, (w,h)) on success, or (None, None) on failure.
        """
        try:
            import numpy as np

            if not isinstance(payload, dict):
                return None, None
            if payload.get("format") != "rgb24":
                return None, None
            w = int(payload.get("width"))
            h = int(payload.get("height"))
            c = int(payload.get("channels"))
            if w <= 0 or h <= 0 or c != 3:
                return None, None
            data_b64 = payload.get("data_b64")
            if not isinstance(data_b64, str) or not data_b64:
                return None, None
            raw = base64.b64decode(data_b64.encode("utf-8"), validate=False)
            arr = np.frombuffer(raw, dtype=np.uint8)
            if arr.size != (w * h * 3):
                return None, None
            # Sync.cs sends Texture2D.ReadPixels/GetRawTextureData: rows start
            # at the bottom left. Public camera arrays use top-left row zero.
            rgb = arr.reshape((h, w, 3))[::-1].copy()
            return rgb, (w, h)
        except Exception:
            return None, None

    def register_command_handler(self, handler):
        """
        Register custom command handler (extension point)

        Args:
            handler: CommandHandler instance
        """
        self.command_router.register_handler(handler)

    def register_entity_tags(self, entity_idx: int, tags: List[str]):
        """
        Set tags for an entity; these are sent to Unity as EntityState.tags (string array).
        Call after adding the entity to the scene (e.g. after add_entity / scene.build).

        Args:
            entity_idx: Entity index (entity.idx)
            tags: List of tag strings (e.g. ["robot", "g1"])
        """
        self.entity_tags[entity_idx] = list(tags)

    def register_link_color(self, entity_idx: int, link_name: str, color: List[float]):
        """Override color by link, takes effect when sending mesh. color is [r,g,b,a], range 0-1."""
        c = list(color)
        if len(c) < 4:
            c = (c + [1.0, 1.0, 1.0, 1.0])[:4]
        self.link_color_overrides[(entity_idx, link_name)] = c[:4]

    def register_entity_name(self, entity_idx: int, name: str):
        """
        Set display name for an entity; sent to Unity as EntityState.name (used in GameObject name etc.).
        Call after adding the entity to the scene (e.g. after add_entity / scene.build).

        Args:
            entity_idx: Entity index (entity.idx)
            name: Display name string (e.g. "cube1", "franka2")
        """
        self.entity_names[entity_idx] = str(name)

    def register_entity_color(self, entity_idx: int, color: List[float]):
        """Set preferred entity color (RGBA 0-1) for state sync; used by Unity primitive rendering."""
        c = list(color or [])
        if len(c) < 3:
            return
        if len(c) < 4:
            c = c[:3] + [1.0]
        self.entity_colors[entity_idx] = [
            float(c[0]),
            float(c[1]),
            float(c[2]),
            float(c[3]),
        ]

    def _scene_origin_json_line(self, seq: int) -> str:
        """One JSON line for Unity: dedicated message (not only SceneState) so offset applies on connect."""
        if self._unity_visual_scene_offset is None:
            d = {
                "type": "scene_origin",
                "seq": int(seq),
                "active": 0,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
            }
        else:
            ox, oy, oz = self._unity_visual_scene_offset
            d = {
                "type": "scene_origin",
                "seq": int(seq),
                "active": 1,
                "x": float(ox),
                "y": float(oy),
                "z": float(oz),
            }
        d["click_god_view"] = 1 if self._unity_click_god_view else 0
        if self._unity_cache_profile:
            d["cache_profile"] = self._unity_cache_profile
        if self._unity_sync_port > 0:
            d["sync_port"] = int(self._unity_sync_port)
        return json.dumps(d, separators=(",", ":")) + "\n"

    def _scene_origin_resend_worker(self, seq: int, line: str, my_gen: int) -> None:
        """Re-send the same scene_origin line until acked or superseded (Unity JsonUtility often leaves origin at 0 in SceneState)."""
        for _ in range(36):
            time.sleep(0.1)
            try:
                with self._scene_origin_seq_lock:
                    if self._scene_origin_resend_gen != my_gen:
                        return
                    if self._scene_origin_acked_seq >= seq:
                        return
                if not self.transport.is_connected():
                    return
                send_fn = getattr(self.transport, "send_immediate", None)
                if send_fn is not None:
                    send_fn(line)
                else:
                    self.transport.send(line)
            except Exception:
                return

    def push_scene_origin_to_unity(self, *, force: bool = False) -> None:
        """Send current visual scene offset immediately (main thread or accept thread; TCP send is locked)."""
        try:
            if not self.transport.is_connected():
                return
            if self._unity_visual_scene_offset is None and not force:
                return
            with self._scene_origin_seq_lock:
                self._scene_origin_send_seq += 1
                seq = self._scene_origin_send_seq
                self._scene_origin_resend_gen += 1
                my_gen = self._scene_origin_resend_gen
            line = self._scene_origin_json_line(seq)
            send_fn = getattr(self.transport, "send_immediate", None)
            if send_fn is not None:
                ok = bool(send_fn(line))
            else:
                ok = bool(self.transport.send(line))
            if self._unity_visual_scene_offset is not None:
                ox, oy, oz = self._unity_visual_scene_offset
                logger.info(f"[UnitySync] scene.offset -> Unity: ({ox}, {oy}, {oz})")
            if ok:
                threading.Thread(
                    target=self._scene_origin_resend_worker,
                    args=(seq, line, my_gen),
                    daemon=True,
                ).start()
        except Exception as e:
            logger.warning(f"[UnitySync] push_scene_origin_to_unity failed: {e}")

    def set_unity_visual_scene_offset(self, offset: Optional[Any]) -> None:
        """
        Set a world-space translation applied on the Unity client (UnisisScene root), not in Python physics.

        Pass None to omit ``scene_origin_*`` in state JSON (Unity uses Inspector only).
        """
        if offset is None:
            self._unity_visual_scene_offset = None
            self.push_scene_origin_to_unity(force=True)
            return
        try:
            if isinstance(offset, (list, tuple)) and len(offset) >= 3:
                self._unity_visual_scene_offset = (
                    float(offset[0]),
                    float(offset[1]),
                    float(offset[2]),
                )
                logger.info(f"[UnitySync] set scene.offset on server: {self._unity_visual_scene_offset}")
                self.push_scene_origin_to_unity(force=True)
                return
        except (TypeError, ValueError):
            pass
        self._unity_visual_scene_offset = None
        self.push_scene_origin_to_unity(force=True)

    def set_unity_click_god_view(self, enabled: bool) -> None:
        """Unity: clicking this sync opens god view instead of workstation focus / scene dim."""
        self._unity_click_god_view = bool(enabled)
        self.push_scene_origin_to_unity()

    def set_unity_scene_cache_meta(
        self,
        *,
        cache_profile: Optional[str] = None,
        sync_port: Optional[int] = None,
    ) -> None:
        from unisis.engine.data.collectors.mesh_cache import sanitize_cache_key

        if cache_profile:
            self._unity_cache_profile = sanitize_cache_key(str(cache_profile))
        if sync_port is not None:
            try:
                self._unity_sync_port = int(sync_port)
            except (TypeError, ValueError):
                self._unity_sync_port = 0
        self.push_scene_origin_to_unity()

    def set_state_sync_hz(self, hz: float) -> None:
        """Cap SceneState JSON rate to Unity (default 5 Hz)."""
        from unisis.engine.sync.wire_state_throttle import state_sync_min_interval

        self._state_sync_hz = max(0.1, float(hz))
        self._state_sync_min_interval = state_sync_min_interval(self._state_sync_hz)

    def set_pose_delta_threshold(
        self,
        position_meters: float,
        quaternion_radians: float | None = None,
    ) -> None:
        """Skip wire send when all poses moved less than this since last successful send."""
        self._pose_delta_meters = max(0.0, float(position_meters))
        if quaternion_radians is not None:
            self._quat_delta = max(0.0, float(quaternion_radians))

    def clear_scene_state(self) -> None:
        """Clear per-scene caches and pending mesh tracking when a scene closes."""
        with self.mesh_send_lock:
            self.mesh_sent_map.clear()
            self.mesh_sending_map.clear()
        self.entities_for_mesh.clear()
        self.entity_tags.clear()
        self.entity_names.clear()
        self.entity_colors.clear()
        self.link_color_overrides.clear()
        self.entity_cache_keys.clear()
        self._scene = None
        self._last_sent_pose_snapshot = None
        self._last_sent_tactile_snapshot = None
        with self._camera_frame_lock:
            self._camera_frames.clear()
        self._pending_camera_sensors = None
        if hasattr(self, "_pending_tactile_sensors"):
            self._pending_tactile_sensors = None

    def stop(self):
        """Stop server (via transport layer and mesh HTTP server if running)."""
        if self._mesh_http_server is not None:
            try:
                self._mesh_http_server.shutdown()
            except (OSError, RuntimeError) as exc:
                logger.debug("Mesh HTTP server shutdown ignored: %s", exc)
            try:
                self._mesh_http_server.server_close()
            except (OSError, RuntimeError) as exc:
                logger.debug("Mesh HTTP server close ignored: %s", exc)
            self._mesh_http_server = None
        if self._mesh_http_thread is not None and self._mesh_http_thread.is_alive():
            self._mesh_http_thread.join(timeout=0.5)
        self.transport.stop()
        logger.info("[UnitySync] Server stopped")
