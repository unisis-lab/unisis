"""
Unity Sync Server - Business Logic Layer

Handles bidirectional communication with Unity (sending state + receiving commands),
using transport abstraction layer for network communication.
Optionally runs an HTTP server to serve mesh JSON files by URL for remote Unity clients.
"""

import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable, List, Optional, Tuple


def _kill_processes_on_port(port: int) -> bool:
    """Kill any process listening on the given port. Returns True if something was killed."""
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["netstat", "-ano"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            # Parse and find PID for port, then taskkill - not trivial; skip on Windows
            return False
        except Exception:
            return False
    try:
        out = subprocess.run(
            ["lsof", "-t", f"-i:{port}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return False
        pids = [p for p in out.stdout.strip().split() if p.isdigit()]
        if not pids:
            return False
        subprocess.run(
            ["kill", "-9"] + pids,
            capture_output=True,
            timeout=5,
        )
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        return False


class _ReuseAddressHTTPServer(HTTPServer):
    """HTTPServer that sets SO_REUSEADDR so we can bind immediately after previous process exits."""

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
from unisis.engine.data.collectors.mesh_genesis import MeshDataCollector
from unisis.engine.data.collectors.state_genesis import StateDataCollector
from unisis.engine.entities.type import TypeRecognizer
from unisis.engine.exceptions import (
    ConnectionError,
    FileOperationError,
    MeshExportError,
    SendDataError,
    StateCollectionError,
)
from unisis.engine.sync.wire_compare import (
    wire_compare_backend_tag,
    wire_compare_enabled,
    write_mesh_wire_capture,
    write_state_wire_capture,
)
from unisis.engine.transports import Transport


def _log_sync_error(msg: str):
    """Print sync error to both stdout and stderr and flush, so it's visible on servers (nohup, systemd, etc.)."""
    print(msg)
    sys.stdout.flush()
    try:
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def attach_scene_to_backend_for_mesh(scene: Any, backend_entity: Any) -> None:
    """Attach scene.model/data to backend entity (same as mesh send path; Newton USD MJ fallback)."""
    if scene is not None and hasattr(scene, "model"):
        backend_entity._model = scene.model
        backend_entity._data = getattr(scene, "data", None)


def build_mesh_compare_summary(
    mesh_data: dict,
    backend_entity: Any,
    backend_tag: str,
    mesh_collector: Any,
) -> dict:
    """Compact JSON for diffing Newton vs Genesis (per-link geom/vertex counts, backend link list)."""
    links_out: List[dict] = []
    for ld in mesh_data.get("links") or []:
        geoms = ld.get("geoms") or []
        n_verts = 0
        for g in geoms:
            v = g.get("vertices")
            if isinstance(v, list):
                n_verts += len(v) // 3
        links_out.append(
            {
                "link_name": ld.get("link_name"),
                "link_idx": ld.get("link_idx"),
                "link_idx_local": ld.get("link_idx_local"),
                "n_geoms": len(geoms),
                "n_vertices": n_verts,
            }
        )
    backend_links: List[dict] = []
    for link in getattr(backend_entity, "links", None) or []:
        backend_links.append(
            {
                "name": getattr(link, "name", None),
                "idx": getattr(link, "idx", None),
                "idx_local": getattr(link, "idx_local", None),
            }
        )
    total_geoms = sum(x["n_geoms"] for x in links_out)
    total_verts = sum(x["n_vertices"] for x in links_out)
    return {
        "backend_tag": backend_tag,
        "mesh_collector_class": type(mesh_collector).__name__,
        "entity_idx": mesh_data.get("entity_idx"),
        "entity_uid": mesh_data.get("entity_uid"),
        "entity_name": mesh_data.get("entity_name"),
        "total_links_mesh": len(links_out),
        "total_geoms": total_geoms,
        "total_vertices": total_verts,
        "links": links_out,
        "backend_entity_links": backend_links,
    }


def export_mesh_compare_artifacts(
    mesh_data: dict,
    src_file_path: str,
    project_root: str,
    backend_tag: str,
    backend_entity: Any,
    mesh_collector: Any,
) -> Tuple[str, str]:
    """
    Copy full mesh JSON to ``project_root/unisis_mesh_compare/<backend_tag>/`` and write a summary JSON
    for side-by-side Newton vs Genesis comparison (hands/feet = rows with n_vertices or n_geoms mismatch).
    """
    safe_tag = backend_tag.strip().replace(os.sep, "_") or "unknown"
    out_dir = os.path.join(project_root, "unisis_mesh_compare", safe_tag)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(src_file_path)
    dest_mesh = os.path.join(out_dir, base)
    shutil.copy2(src_file_path, dest_mesh)
    idx = mesh_data.get("entity_idx", 0)
    uid = mesh_data.get("entity_uid", "0")
    summary_name = f"mesh_summary_entity_{idx}_{uid}.json"
    dest_summary = os.path.join(out_dir, summary_name)
    summary = build_mesh_compare_summary(
        mesh_data, backend_entity, safe_tag, mesh_collector
    )
    with open(dest_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(
        f"[UnitySync] Mesh compare: copied full mesh → {dest_mesh}\n"
        f"[UnitySync] Mesh compare: summary → {dest_summary}"
    )
    return dest_mesh, dest_summary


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


class UnitySyncServer:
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
            mesh_url_host: Host used in mesh_url (e.g. server IP or hostname). Defaults to 0.0.0.0.
                Only used when mesh_http_port is set.
            state_collector: Optional IStateCollector implementation (e.g. from backend).
                If None, defaults to Genesis StateDataCollector for backward compatibility.
            mesh_collector: Optional IMeshCollector implementation (e.g. from backend).
                If None, defaults to Genesis MeshDataCollector for backward compatibility.
        """
        self.transport = transport
        self.mesh_http_port = mesh_http_port
        bind_host = getattr(transport, "host", None) or "127.0.0.1"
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
            extract_tactile_snapshot,
            state_sync_min_interval,
            tactile_snapshot_changed_enough,
        )

        self._state_sync_hz = DEFAULT_STATE_SYNC_HZ
        self._state_sync_min_interval = state_sync_min_interval(DEFAULT_STATE_SYNC_HZ)
        self._last_state_send_time = 0.0
        self._last_sent_pose_snapshot = None
        self._last_sent_tactile_snapshot = None
        self._pose_delta_meters = DEFAULT_POSE_DELTA_METERS
        self._quat_delta = DEFAULT_QUAT_DELTA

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
            self.state_data_collector = StateDataCollector(self.entity_type_recognizer)
        if mesh_collector is not None:
            self.mesh_data_collector = mesh_collector
        else:
            if not hasattr(self, "entity_type_recognizer"):
                self.entity_type_recognizer = TypeRecognizer()
            self.mesh_data_collector = MeshDataCollector(self.entity_type_recognizer)

        # Set transport layer callbacks
        self.transport.set_receive_callback(self._on_receive)
        self.transport.set_connected_callback(self._on_connected)
        self.transport.set_disconnected_callback(self._on_disconnected)

    def start(self):
        """Start server (via transport layer). Mesh JSON cache persists under unity_mesh_data/.
        If mesh_http_port is set, starts HTTP server to serve mesh files by URL."""
        try:
            from unisis.engine.data.collectors.mesh_cache import mesh_cache_dir

            cache_dir = mesh_cache_dir(self.mesh_data_collector.project_root)
            os.makedirs(cache_dir, exist_ok=True)
            print(f"[UnitySync] Mesh cache directory (persistent): {cache_dir}")
        except Exception as e:
            print(f"[UnitySync] Warning: could not resolve mesh cache directory: {e}")
        started = self.transport.start()
        if not started:
            return False
        if self.mesh_http_port is not None:
            self._start_mesh_http_server()
        return True

    def _start_mesh_http_server(self):
        """Start HTTP server in a daemon thread to serve unity_mesh_data under /mesh/.
        If the port is in use, fall back to local file path mode instead of killing other processes.
        """
        mesh_dir = os.path.join(
            self.mesh_data_collector.project_root, "unity_mesh_data"
        )
        os.makedirs(mesh_dir, exist_ok=True)
        handler = _make_mesh_file_handler(mesh_dir)
        port = self.mesh_http_port

        def run():
            try:
                self._mesh_http_server = _ReuseAddressHTTPServer(
                    ("0.0.0.0", port), handler
                )
                self.mesh_base_url = f"http://{self.mesh_url_host}:{port}"
                print(
                    f"[UnitySync] Mesh HTTP server started: {self.mesh_base_url}/mesh/ "
                    f"(textures: {self.mesh_base_url}/textures/)"
                )
                self._mesh_http_server.serve_forever()
            except OSError as e:
                if e.errno == 48:  # Address already in use
                    self._mesh_http_server = None
                    self.mesh_base_url = None
                    print(
                        f"[UnitySync] Mesh HTTP port {port} is already in use; fallback to local file mode"
                    )
                    return
                raise

        self._mesh_http_thread = threading.Thread(target=run, daemon=True)
        self._mesh_http_thread.start()

    def _clear_unity_mesh_data(self):
        """Clear unity_mesh_data directory so each run starts from a clean state."""
        try:
            unity_mesh_dir = os.path.join(
                self.mesh_data_collector.project_root, "unity_mesh_data"
            )
            if os.path.isdir(unity_mesh_dir):
                for name in os.listdir(unity_mesh_dir):
                    path = os.path.join(unity_mesh_dir, name)
                    if os.path.isfile(path):
                        os.remove(path)
                    elif os.path.isdir(path):
                        shutil.rmtree(path)
                print(f"[UnitySync] Cleared unity_mesh_data: {unity_mesh_dir}")
        except Exception as e:
            print(f"[UnitySync] Warning: could not clear unity_mesh_data: {e}")

    def _on_connected(self):
        """
        Transport layer connection success callback

        Note: This method runs in the transport layer thread, exceptions won't propagate, only logged.
        Mesh is NOT sent here in a background thread: PyBullet (and some other backends) are not
        thread-safe; mesh collection (e.g. getVisualShapeData) must run on the main thread.
        The step wrapper (plugin) will send mesh on the next sim step when it sees connected + unsent.
        """
        print(f"[UnitySync] Unity connected")
        self.mesh_sending_map.clear()
        # New TCP client (late connect or Unity restart): always resend mesh paths + state.
        if self.mesh_sent_map:
            print(
                f"[UnitySync] Clearing mesh delivery flags for {len(self.mesh_sent_map)} "
                "entity(ies); will resend to this Unity connection."
            )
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
            print(
                f"[UnitySync] {pending} entity mesh(es) queued for resync on next sim step "
                "(disk cache reused when available)."
            )

        cb = self.on_client_connected
        if cb is not None:
            try:
                cb()
            except Exception as e:
                print(f"[UnitySync] on_client_connected callback failed: {e}")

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
        print(f"[UnitySync] Starting to send mesh data...")

        for entity in self.entities_for_mesh:
            _, idx = self._resolve_backend_entity(entity)
            if idx is None:
                continue
            if idx not in self.mesh_sent_map or not self.mesh_sent_map[idx]:
                print(f"[UnitySync] Sending mesh data for entity {idx}...")
                try:
                    success = self.send_mesh_data(entity)
                    if success:
                        print(
                            f"[UnitySync] ✓ Mesh data for entity {idx} sent successfully!"
                        )
                    else:
                        print(
                            f"[UnitySync] ✗ Failed to send mesh data for entity {idx}!"
                        )
                except ConnectionError as e:
                    print(
                        f"[UnitySync] ✗ Failed to send mesh data for entity {idx}: {e}"
                    )
                except MeshExportError as e:
                    print(
                        f"[UnitySync] ✗ Failed to export mesh data for entity {idx}: {e}"
                    )
                except SendDataError as e:
                    print(
                        f"[UnitySync] ✗ Failed to send mesh data for entity {idx}: {e}"
                    )
                except Exception as e:
                    print(
                        f"[UnitySync] ✗ Unknown error while sending mesh data for entity {idx}: {e}"
                    )
                    import traceback

                    traceback.print_exc()
                # Delay so Unity can process first entity's mesh before receiving the next (multi-robot: G1 then Go2)
                time.sleep(0.8)

        print(f"[UnitySync] All entity mesh data sending completed")

    def _on_disconnected(self):
        """Transport layer disconnection callback"""
        print(f"[UnitySync] Unity connection disconnected")
        # Unity lost mesh state on disconnect/restart; allow path re-delivery without re-collect.
        if self.mesh_sent_map:
            print(
                f"[UnitySync] Cleared mesh delivery flags for {len(self.mesh_sent_map)} "
                "entity(ies); disk cache preserved."
            )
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
            rgb = arr.reshape((h, w, 3))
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
                print(f"[UnitySync] scene.offset -> Unity: ({ox}, {oy}, {oz})")
            if ok:
                threading.Thread(
                    target=self._scene_origin_resend_worker,
                    args=(seq, line, my_gen),
                    daemon=True,
                ).start()
        except Exception as e:
            print(f"[UnitySync] push_scene_origin_to_unity failed: {e}")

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
                print(
                    f"[UnitySync] set scene.offset on server: {self._unity_visual_scene_offset}"
                )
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

    def send_state(self, scene, *, force: bool = False):
        """
        Add scene state to send queue. State is collected on the main thread so that
        backends that are not thread-safe (e.g. PyBullet) are never called from a
        background thread; only serialize+send runs in a worker thread.

        Args:
            scene: Backend scene object (collector interprets it).

        Returns:
            bool: Whether successfully added to send queue (returns False when not connected, no exception thrown)
        """
        if not self.transport.is_connected():
            return False

        now = time.monotonic()
        force = (
            force
            or self._resync_after_connect
            or int(getattr(self, "_resync_force_remaining", 0) or 0) > 0
        )
        if (
            not force
            and self._last_state_send_time > 0.0
            and (now - self._last_state_send_time) < self._state_sync_min_interval
        ):
            return False

        # If Unity just connected, send mesh once on the main thread before state.
        # (Mesh collection is not thread-safe for some backends.)
        try:
            for entity in list(self.entities_for_mesh or []):
                be, idx = self._resolve_backend_entity(entity)
                if idx is None:
                    continue
                if self.mesh_sent_map.get(idx):
                    continue
                if self.mesh_sending_map.get(idx):
                    continue
                self.mesh_sending_map[idx] = True
                ok = False
                try:
                    ok = bool(self.send_mesh_data(entity))
                finally:
                    self.mesh_sent_map[idx] = bool(ok)
                    self.mesh_sending_map[idx] = False
        except Exception as e:
            print(f"[UnitySync] send_state pending mesh failed: {e}")

        # Save scene reference for mesh collector to get model
        self._scene = scene

        try:
            # Collect state on main thread (PyBullet/Genesis must not be called from worker thread)
            entities_refs = self.state_data_collector.get_entities_refs(scene)
            state = self.state_data_collector.collect_state(
                scene,
                entities_refs=entities_refs,
                entity_tags_map=self.entity_tags,
                entity_names_map=self.entity_names,
                entity_color_map=self.entity_colors,
            )
            if self._state_enricher is not None:
                state = self._state_enricher(state)
            # Flat keys only: Unity JsonUtility does not deserialize nested objects into custom types.
            if self._unity_visual_scene_offset is not None:
                ox, oy, oz = self._unity_visual_scene_offset
                state["scene_origin_active"] = 1
                state["scene_origin_x"] = float(ox)
                state["scene_origin_y"] = float(oy)
                state["scene_origin_z"] = float(oz)

            from unisis.engine.sync.wire_state_throttle import (
                extract_pose_snapshot,
                extract_tactile_snapshot,
                pose_snapshot_changed_enough,
                tactile_snapshot_changed_enough,
            )

            snapshot = extract_pose_snapshot(state)
            tactile_snapshot = extract_tactile_snapshot(state)
            pose_changed = pose_snapshot_changed_enough(
                self._last_sent_pose_snapshot,
                snapshot,
                position_eps=self._pose_delta_meters,
                quat_eps=self._quat_delta,
            )
            tactile_changed = tactile_snapshot_changed_enough(
                self._last_sent_tactile_snapshot,
                tactile_snapshot,
            )
            if not force and not pose_changed and not tactile_changed:
                self._last_state_send_time = now
                return False

            self._last_state_send_time = now
            self._last_sent_pose_snapshot = snapshot
            self._last_sent_tactile_snapshot = tactile_snapshot
            self._resync_after_connect = False
            remaining = int(getattr(self, "_resync_force_remaining", 0) or 0)
            if remaining > 0:
                self._resync_force_remaining = remaining - 1

            # Only serialize and send in background thread (no scene/backend access)
            threading.Thread(
                target=self._serialize_and_send, args=(state,), daemon=True
            ).start()
            return True

        except Exception as e:
            # Non-critical error, log but don't interrupt flow
            print(f"[UnitySync] Failed to add to send queue: {e}")
            return False

    def _serialize_and_send(self, state):
        """
        Serialize collected state and send. Runs in background thread; must not
        touch scene or backend (PyBullet etc. are not thread-safe).
        """
        try:
            json_str = self.state_data_collector.serialize(state)
            if wire_compare_enabled():
                try:
                    max_s = int(os.environ.get("UNISIS_WIRE_COMPARE_STATE_MAX", "5"))
                except ValueError:
                    max_s = 5
                if self._wire_compare_state_count < max_s:
                    root = (
                        getattr(self.mesh_data_collector, "project_root", None)
                        or os.getcwd()
                    )
                    write_state_wire_capture(
                        root,
                        wire_compare_backend_tag(self.mesh_data_collector),
                        json_str,
                        self._wire_compare_state_count,
                    )
                    self._wire_compare_state_count += 1
            if not self.transport.send(json_str):
                try:
                    reason = (
                        "Unity not connected or disconnected"
                        if not self.transport.is_connected()
                        else "send queue or transport rejected (unknown)"
                    )
                except Exception:
                    reason = "could not determine (is_connected check failed)"
                raise SendDataError(
                    "Failed to send state data",
                    data_size=len(json_str),
                    reason=reason,
                )
        except SendDataError as e:
            _log_sync_error(f"[UnitySync] Failed to send state data: {e}")
        except Exception as e:
            _log_sync_error(f"[UnitySync] Unknown error while sending state data: {e}")
            import traceback

            traceback.print_exc()
            try:
                sys.stderr.flush()
            except Exception:
                pass

    def _collect_and_send(self, state_data):
        """
        [Legacy] Collect data and send in background thread.
        Kept for compatibility; prefer send_state (collect on main thread) + _serialize_and_send.
        """
        try:
            state = self.state_data_collector.collect_state(
                state_data.get("scene"),
                entities_refs=state_data["entities_refs"],
                entity_tags_map=state_data.get("entity_tags_map"),
                entity_names_map=state_data.get("entity_names_map"),
                entity_color_map=state_data.get("entity_color_map")
                or getattr(self, "entity_colors", None),
            )
            self._serialize_and_send(state)
        except StateCollectionError as e:
            _log_sync_error(f"[UnitySync] Failed to collect state data: {e}")
        except Exception as e:
            _log_sync_error(
                f"[UnitySync] Unknown error while processing state data: {e}"
            )
            import traceback

            traceback.print_exc()
            try:
                sys.stderr.flush()
            except Exception:
                pass

    def set_state_enricher(self, enricher):
        """
        Set optional state enricher: callable(state_dict) -> state_dict.
        Called after collect_state before serialize (e.g. to add tactile displacement data).
        """
        self._state_enricher = enricher

    def send_camera_sensors(self, sensors_list: list) -> bool:
        """
        Send camera sensor definitions to Unity for left-side camera view display.
        sensors_list: list of dicts from Unisis._get_camera_sensors_for_sync() (entity_sensor and scene_camera).
        """
        if not sensors_list or not self.transport.is_connected():
            return False
        msg = {"type": "camera_sensors", "sensors": sensors_list}
        json_str = json.dumps(msg) + "\n"
        send_fn = getattr(self.transport, "send_immediate", self.transport.send)
        if not send_fn(json_str):
            return False
        print(f"[UnitySync] Sent {len(sensors_list)} camera sensor(s) to Unity")
        return True

    def send_tactile_sensors(self, sensors_list: list) -> bool:
        """
        Send tactile sensor definitions to Unity for right-side overlay (probe positions, normal, etc.).
        sensors_list: list of dicts from Unisis._get_tactile_sensors_for_sync().
        """
        if not sensors_list or not self.transport.is_connected():
            return False
        msg = {"type": "tactile_sensors", "sensors": sensors_list}
        json_str = json.dumps(msg) + "\n"
        send_fn = getattr(self.transport, "send_immediate", self.transport.send)
        if not send_fn(json_str):
            return False
        print(f"[UnitySync] Sent {len(sensors_list)} tactile sensor(s) to Unity")
        return True

    def send_ui_log(self, entries: list) -> bool:
        """
        Append log lines to Unity ScrollView (UnisisLogScrollUi).
        Each entry: {"time": "HH:mm:ss", "text": "message", "color": "green"} (color optional).

        If Unity is not connected yet, entries are queued and flushed on connect.
        """
        if not entries:
            return False
        normalized: list[dict[str, str | None]] = []
        for raw in entries:
            if not isinstance(raw, dict):
                continue
            entry: dict[str, str | None] = {
                "time": str(raw.get("time", "")),
                "text": str(raw.get("text", "")),
            }
            color = raw.get("color")
            if color is not None and str(color).strip():
                entry["color"] = str(color).strip()
            normalized.append(entry)
        if not normalized:
            return False
        if not self.transport.is_connected():
            self._pending_ui_log_entries.extend(normalized)
            print(
                f"[UnitySync] ui_log queued ({len(normalized)} line(s); "
                f"{len(self._pending_ui_log_entries)} pending — waiting for Unity)"
            )
            return True
        ok = True
        for entry in normalized:
            if not self._send_ui_log_line_immediate(entry):
                ok = False
        return ok

    def _send_ui_log_line_immediate(self, entry: dict[str, str | None]) -> bool:
        """One flat JSON object per line — reliable for Unity JsonUtility."""
        if not self.transport.is_connected():
            return False
        msg: dict[str, str] = {
            "type": "ui_log_line",
            "time": str(entry.get("time") or ""),
            "text": str(entry.get("text") or ""),
        }
        color = entry.get("color")
        if color:
            msg["color"] = str(color)
        json_str = json.dumps(msg, ensure_ascii=False) + "\n"
        send_fn = getattr(self.transport, "send_immediate", self.transport.send)
        return bool(send_fn(json_str))

    def send_ui_robot_telemetry_schema(
        self,
        robot: str,
        end_effector: str,
        dimensions: list[str],
    ) -> bool:
        if not self.transport.is_connected() or not dimensions:
            return False
        msg = {
            "type": "ui_robot_telemetry_schema",
            "robot": str(robot),
            "end_effector": str(end_effector),
            "dimensions": [str(d) for d in dimensions],
        }
        json_str = json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n"
        send_fn = getattr(self.transport, "send_immediate", self.transport.send)
        return bool(send_fn(json_str))

    def send_ui_robot_telemetry(
        self,
        robot: str,
        values: list[float],
        *,
        dimensions: list[str] | None = None,
    ) -> bool:
        if not self.transport.is_connected() or not values:
            return False
        msg: dict = {
            "type": "ui_robot_telemetry",
            "robot": str(robot),
            "values": [float(v) for v in values],
        }
        if dimensions:
            msg["dimensions"] = [str(d) for d in dimensions]
        json_str = json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n"
        send_fn = getattr(self.transport, "send_immediate", self.transport.send)
        return bool(send_fn(json_str))

    def _flush_pending_ui_logs(self) -> None:
        if not self._pending_ui_log_entries or not self.transport.is_connected():
            return
        pending = self._pending_ui_log_entries
        self._pending_ui_log_entries = []
        sent = 0
        for entry in pending:
            if self._send_ui_log_line_immediate(entry):
                sent += 1
        if sent > 0:
            print(f"[UnitySync] Flushed {sent} pending ui_log line(s) to Unity")

    def _is_mesh_entity(self, entity):
        """Check if entity is mesh type (MJCF/URDF/Drone, etc.), not primitive geometry"""
        return self.mesh_data_collector.is_mesh_entity(entity)

    def _resolve_backend_entity(self, entity):
        """Resolve backend entity and its index (entity may be Unisis or backend)."""
        be = getattr(entity, "backend_entity", None)
        if be is not None:
            return be, getattr(be, "idx", None)
        return entity, getattr(entity, "idx", None)

    def send_mesh_data(self, entity):
        """
        Send entity mesh data to Unity. Entity may be Unisis BaseEntity or backend entity.

        For mesh types (MJCF/URDF/Drone): save to JSON file, send file path.
        For primitive geometries: no mesh file needed.

        Returns:
            bool: Whether send was successful
        """
        be, idx = self._resolve_backend_entity(entity)
        if idx is None:
            return False
        with self.mesh_send_lock:
            if idx in self.mesh_sent_map and self.mesh_sent_map[idx]:
                return False
            if idx in self.mesh_sending_map and self.mesh_sending_map[idx]:
                return False
            if not self.transport.is_connected():
                return False
            self.mesh_sending_map[idx] = True

        try:
            # For mjcf/urdf/usd types, force sending mesh, remove all checks
            et = (
                getattr(be, "type", None) or getattr(be, "entity_type", None) or ""
            ).lower()
            if et in ("mjcf", "urdf", "robot", "usd"):
                return self._send_mesh_data_via_file(entity, be, idx)

            # Other types follow original logic
            is_mesh_entity = self._is_mesh_entity(be)
            if is_mesh_entity:
                return self._send_mesh_data_via_file(entity, be, idx)

            with self.mesh_send_lock:
                self.mesh_sent_map[idx] = True
            return True
        finally:
            with self.mesh_send_lock:
                self.mesh_sending_map[idx] = False

    def _resolve_mesh_cache_key(self, entity, backend_entity, entity_idx: int) -> str:
        from unisis.engine.data.collectors.mesh_cache import resolve_cache_key

        if entity_idx in self.entity_cache_keys:
            return self.entity_cache_keys[entity_idx]
        key = resolve_cache_key(
            entity,
            backend_entity,
            entity_idx,
            link_color_overrides=self.link_color_overrides,
        )
        self.entity_cache_keys[entity_idx] = key
        return key

    def register_entity_cache_key(self, entity_idx: int, cache_key: str) -> None:
        from unisis.engine.data.collectors.mesh_cache import sanitize_cache_key

        self.entity_cache_keys[int(entity_idx)] = sanitize_cache_key(cache_key)

    def _send_mesh_data_via_file(self, entity, backend_entity, entity_idx: int):
        """
        Mesh type: save to JSON file, send file path. Uses backend_entity for collector.
        """
        from unisis.engine.data.collectors.mesh_cache import (
            compute_mesh_content_hash,
            compute_source_fingerprint,
            save_mesh_cache,
            try_load_cached_mesh,
        )

        print(f"[UnitySync] ===== Sending mesh data via file =====")

        # Force getting model from scene (MuJoCo entity may not have _model)
        scene = self._scene
        if scene is None:
            scene = getattr(backend_entity, "_scene", None)
        if scene is None:
            scene = getattr(entity, "_scene", None)

        # If scene has model, force set it to backend_entity
        if scene is not None and hasattr(scene, "model"):
            backend_entity._model = scene.model
            backend_entity._data = getattr(scene, "data", None)

        project_root = self.mesh_data_collector.project_root
        cache_key = self._resolve_mesh_cache_key(entity, backend_entity, entity_idx)
        source_fingerprint = compute_source_fingerprint(
            backend_entity,
            entity_idx=entity_idx,
            link_color_overrides=self.link_color_overrides,
            project_root=project_root,
        )
        entity_uid = str(getattr(backend_entity, "uid", "0"))
        entity_name = (
            self.entity_names.get(entity_idx)
            or getattr(backend_entity, "name", None)
            or f"Entity_{entity_idx}"
        )

        cached = try_load_cached_mesh(
            project_root,
            cache_key,
            source_fingerprint=source_fingerprint,
            entity_idx=entity_idx,
            entity_uid=entity_uid,
            entity_name=str(entity_name),
        )
        if cached is not None:
            mesh_data, file_path, relative_path = cached
        else:
            mesh_data = self.mesh_data_collector.collect_mesh_data(
                backend_entity, link_color_overrides=self.link_color_overrides
            )
            if (
                not mesh_data
                or not isinstance(mesh_data, dict)
                or "type" not in mesh_data
                or not mesh_data.get("links")
            ):
                with self.mesh_send_lock:
                    self.mesh_sent_map[entity_idx] = True
                print(
                    f"[UnitySync] No mesh data for entity {entity_idx}, skip file send"
                )
                return True

            file_path, relative_path = save_mesh_cache(
                project_root,
                cache_key,
                mesh_data,
                source_fingerprint=source_fingerprint,
            )

        if not file_path:
            with self.mesh_send_lock:
                self.mesh_sent_map[entity_idx] = True
            return True

        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        print(f"[UnitySync] ✓ Mesh data ready: {file_path} ({file_size_mb:.2f} MB)")

        file_msg = self.mesh_data_collector.create_file_message(
            mesh_data, file_path, relative_path
        )
        file_msg["content_hash"] = compute_mesh_content_hash(mesh_data)
        if self.mesh_base_url:
            filename = os.path.basename(file_path)
            file_msg["mesh_url"] = f"{self.mesh_base_url}/mesh/{filename}"
            print(f"[UnitySync] Mesh URL: {file_msg['mesh_url']}")
        file_json = json.dumps(file_msg) + "\n"

        if wire_compare_enabled():
            root = (
                getattr(self.mesh_data_collector, "project_root", None) or os.getcwd()
            )
            write_mesh_wire_capture(
                root,
                wire_compare_backend_tag(self.mesh_data_collector),
                mesh_data,
                dict(file_msg),
                file_json,
            )

        if not self.transport.send(file_json):
            try:
                reason = (
                    "Unity not connected or disconnected"
                    if not self.transport.is_connected()
                    else "send queue or transport rejected (unknown)"
                )
            except Exception:
                reason = "could not determine (is_connected check failed)"
            raise SendDataError(
                "Failed to send mesh file path message",
                data_size=len(file_json),
                reason=reason,
            )

        with self.mesh_send_lock:
            self.mesh_sent_map[entity_idx] = True
        total_geoms = sum(len(link_data["geoms"]) for link_data in mesh_data["links"])
        print(
            f"[UnitySync] ✓✓✓ Mesh file path sent for entity {entity_idx}: {file_path}"
        )
        print(
            f"[UnitySync] ✓✓✓ Contains {len(mesh_data['links'])} links, {total_geoms} geoms"
        )
        if self._on_mesh_sent_callback:
            try:
                self._on_mesh_sent_callback()
            except Exception as e:
                print(f"[UnitySync] on_mesh_sent_callback error: {e}")

        return True

    def stop(self):
        """Stop server (via transport layer and mesh HTTP server if running)."""
        if self._mesh_http_server is not None:
            try:
                self._mesh_http_server.shutdown()
            except Exception:
                pass
            try:
                self._mesh_http_server.server_close()
            except Exception:
                pass
            self._mesh_http_server = None
        if self._mesh_http_thread is not None and self._mesh_http_thread.is_alive():
            self._mesh_http_thread.join(timeout=0.5)
        self.transport.stop()
        print("[UnitySync] Server stopped")
