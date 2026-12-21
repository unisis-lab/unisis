"""Sensor runtime helpers: Unity frame retrieval and sync descriptor assembly."""

from __future__ import annotations

import time
import uuid
from dataclasses import replace
from typing import Any, Dict, List, Mapping

from unisis.engine.config import FrameSource
from unisis.sensors.base import SensorRecord


def fetch_unity_camera_frame_blocking(
    sensor_handles: Mapping[str, SensorRecord],
    unity_plugin: Any,
    handle_id: str,
    timeout_s: float,
) -> Dict[str, Any]:
    """
    Request and wait for a Unity-rendered RGB frame.

    Safe to run in a worker thread (uses only TCP transport + numpy decode;
    does not call physics APIs).
    """
    if handle_id not in sensor_handles:
        raise KeyError(f"Unknown sensor handle: {handle_id}")
    stored = sensor_handles[handle_id]
    if stored.kind == "tactile":
        raise ValueError("Unity frame source is only supported for camera sensors.")
    if (
        unity_plugin is None
        or not getattr(
            unity_plugin.server.transport, "is_connected", lambda: False
        )()
    ):
        raise RuntimeError(
            "Unity is not connected; cannot fetch Unity-rendered frames."
        )

    request_id = str(uuid.uuid4())
    srv = unity_plugin.server
    ok = srv.request_camera_frame(handle_id, request_id, format="rgb24")
    if not ok:
        raise RuntimeError("Failed to request camera frame from Unity.")
    deadline = time.time() + max(0.0, float(timeout_s))
    while time.time() < deadline:
        payload = srv.take_camera_frame_if_request_matches(handle_id, request_id)
        if payload is not None:
            err = payload.get("error")
            if err == "scene_assets_not_ready":
                time.sleep(0.1)
                if not srv.request_camera_frame(handle_id, request_id, format="rgb24"):
                    raise RuntimeError("Unity disconnected while waiting for scene assets")
                continue
            if err:
                raise RuntimeError(f"Unity camera frame error: {err}")
            if payload.get("scene_ready") is not True:
                raise RuntimeError(
                    "UnisisRender does not confirm scene readiness. Rebuild/update the client "
                    "from UnisisRender; older clients can return a stale scene during loading."
                )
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


def get_camera_sensors_for_sync(
    sensor_handles: Mapping[str, SensorRecord],
) -> List[Dict[str, Any]]:
    """
    Build list of camera sensor descriptors for Unity sync.

    Covers entity_sensor and scene_camera; tactile sensors are skipped.
    """
    out: List[Dict[str, Any]] = []
    for handle_id, stored in sensor_handles.items():
        config = stored.config
        kind = stored.kind
        if kind == "tactile":
            continue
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
            entity_idx = stored.entity_idx
            link_idx_local = stored.link_idx_local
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


def get_tactile_sensors_for_sync(
    sensor_handles: Mapping[str, SensorRecord],
) -> List[Dict[str, Any]]:
    """Build list of tactile sensor descriptors for the Unity right-side overlay."""
    out: List[Dict[str, Any]] = []
    for handle_id, stored in sensor_handles.items():
        if stored.kind != "tactile":
            continue
        config = stored.config
        entity_idx = stored.entity_idx
        link_idx_local = stored.link_idx_local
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


def enrich_state_with_tactile(
    sim: Any,
    scene: Any,
    sensor_handles: Mapping[str, SensorRecord],
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """Add tactile displacement data to the state dict for Unity."""
    if scene is None:
        return state
    tactile_list = []
    for handle_id, stored in sensor_handles.items():
        if stored.kind != "tactile":
            continue
        try:
            out = sim.get_sensor_output(handle_id)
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


def add_entity_sensor_impl(sim: Any, entity: Any, config: Dict[str, Any]) -> str:
    """Register a camera or tactile sensor attached to an entity link."""
    if not sim._scene_manager.is_open():
        raise RuntimeError(
            "add_entity_sensor requires an open scene; call create_scene first"
        )
    if sim._scene_manager.is_built():
        raise RuntimeError("add_entity_sensor must be called before build_scene")
    scene = sim._scene_manager.get_scene()
    if scene is None:
        raise RuntimeError("Scene is not available")
    cfg = dict(config)
    if not cfg.get("link"):
        raise ValueError("config['link'] (link name on entity) is required")
    track_entity_ids: list[str] | None = None
    if cfg.get("type") == "tactile" and cfg.get("track_entity_id") is not None:
        track_entity_ids = [str(entity_id) for entity_id in cfg["track_entity_id"]]
        track_idxs: list[int] = []
        all_resolved = True
        for entity_id in track_entity_ids:
            tracked = sim.get_entity(entity_id)
            if tracked is None:
                raise ValueError(
                    f"tactile track_entity_id references unknown entity {entity_id!r}"
                )
            tracked_idx = tracked.get_backend_index()
            if tracked_idx is None:
                all_resolved = False
            else:
                track_idxs.append(int(tracked_idx))
        if all_resolved:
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
    backend_sensor = sim._backend.add_entity_sensor(scene, entity, cfg)
    sim._sensor_counter += 1
    handle_id = f"sensor_{sim._sensor_counter}"
    kind = "tactile" if cfg.get("type") == "tactile" else "entity_sensor"
    sim._sensor_handles[handle_id] = SensorRecord(
        backend_sensor,
        cfg,
        kind,
        entity_idx,
        link_idx_local,
    )
    pending = getattr(sim, "_pending_entity_sensors", None)
    if pending is None:
        pending = {}
        sim._pending_entity_sensors = pending
    pending[handle_id] = (entity, track_entity_ids)
    return handle_id


def refresh_entity_sensors_after_build(sim: Any) -> None:
    """Backfill backend entity/link indices for sensors added before ``build_scene()``."""
    pending = getattr(sim, "_pending_entity_sensors", None)
    if not pending:
        return
    for handle_id, (entity, track_entity_ids) in list(pending.items()):
        rec = sim._sensor_handles.get(handle_id)
        if rec is None:
            continue
        entity_idx = (
            entity.get_backend_index()
            if hasattr(entity, "get_backend_index")
            else getattr(entity, "idx", None)
        )
        link_idx_local = rec.link_idx_local
        link_name = rec.config.get("link")
        if link_idx_local is None and link_name and hasattr(entity, "get_link"):
            link_info = entity.get_link(link_name)
            if link_info is not None:
                link_idx_local = (
                    link_info.get("index_local")
                    if isinstance(link_info, dict)
                    else getattr(link_info, "idx_local", None)
                )
        if track_entity_ids is not None and "track_entity_idx" not in rec.config:
            resolved_tracks: list[int] = []
            for tid in track_entity_ids:
                tracked = sim.get_entity(tid)
                if tracked is None:
                    raise ValueError(
                        f"tactile track_entity_id references unknown entity {tid!r}"
                    )
                t_idx = tracked.get_backend_index()
                if t_idx is None:
                    raise ValueError(
                        f"tactile track_entity_id {tid!r} has no backend index yet"
                    )
                resolved_tracks.append(int(t_idx))
            rec.config["track_entity_idx"] = resolved_tracks
        sim._sensor_handles[handle_id] = replace(
            rec,
            entity_idx=entity_idx if entity_idx is not None else rec.entity_idx,
            link_idx_local=link_idx_local,
        )
    pending.clear()


def add_scene_camera_impl(sim: Any, config: Dict[str, Any]) -> str:
    """Register a scene-level camera on the open simulation scene."""
    if not sim._scene_manager.is_open():
        raise RuntimeError(
            "add_scene_camera requires an open scene; call create_scene first"
        )
    if sim._scene_manager.is_built():
        raise RuntimeError(
            "add_scene_camera must be called before build_scene (backend adds camera at build time)"
        )
    scene = sim._scene_manager.get_scene()
    if scene is None:
        raise RuntimeError("Scene is not available")
    cfg = dict(config)
    backend_camera = sim._backend.add_scene_camera(scene, cfg)
    sim._sensor_counter += 1
    handle_id = f"scene_cam_{sim._sensor_counter}"
    sim._sensor_handles[handle_id] = SensorRecord(backend_camera, cfg, "scene_camera")
    if sim._unity_plugin is not None:
        sensors_list = get_camera_sensors_for_sync(sim._sensor_handles)
        if sensors_list:
            sim._unity_plugin.send_camera_sensors(sensors_list)
    return handle_id


def push_unity_sensor_definitions_impl(sim: Any) -> bool:
    """Send camera and tactile sensor definitions to Unity if connected."""
    if sim._unity_plugin is None:
        return False
    sl = get_camera_sensors_for_sync(sim._sensor_handles)
    tl = get_tactile_sensors_for_sync(sim._sensor_handles)
    if not sl and not tl:
        return True
    ok = True
    if sl and not sim._unity_plugin.send_camera_sensors(sl):
        ok = False
    if tl and not sim._unity_plugin.send_tactile_sensors(tl):
        ok = False
    return ok


def get_tactile_sensor_backend_impl(sim: Any, handle_id: str) -> Any:
    if handle_id not in sim._sensor_handles:
        raise KeyError(f"Unknown sensor handle: {handle_id}")
    stored = sim._sensor_handles[handle_id]
    if stored.kind != "tactile":
        raise ValueError(
            f"Handle '{handle_id}' is not a tactile sensor (kind={stored.kind}). "
            "get_tactile_sensor_backend is only for type='tactile' sensors."
        )
    return stored.backend_obj


def get_sensor_output_impl(
    sim: Any,
    handle_id: str,
    *,
    source: FrameSource = FrameSource.PHYSICS,
    timeout_s: float = 0.5,
) -> Dict[str, Any]:
    if handle_id not in sim._sensor_handles:
        raise KeyError(f"Unknown sensor handle: {handle_id}")
    scene = sim._scene_manager.get_scene()
    if scene is None:
        raise RuntimeError("Scene is not open")
    resolved_source = FrameSource(
        source.lower() if isinstance(source, str) else source
    )
    stored = sim.get_sensor(handle_id)
    if resolved_source == FrameSource.UNITY:
        return fetch_unity_camera_frame_blocking(
            sim._sensor_handles,
            sim._unity_plugin,
            handle_id,
            timeout_s,
        )
    if stored.kind == "scene_camera":
        return sim._backend.get_scene_camera_output(
            scene, stored.backend_obj, stored.config
        )
    return sim._backend.get_sensor_output(scene, stored.backend_obj, stored.config)


def get_sensor_output_async_impl(
    sim: Any,
    handle_id: str,
    *,
    source: FrameSource = FrameSource.UNITY,
    timeout_s: float = 0.5,
) -> Any:
    if source != FrameSource.UNITY:
        raise ValueError(
            "get_sensor_output_async only supports source=FrameSource.UNITY; "
            "call get_sensor_output(..., source=FrameSource.PHYSICS) on the main thread."
        )
    ex = sim._ensure_sensor_io_executor()
    return ex.submit(
        fetch_unity_camera_frame_blocking,
        sim._sensor_handles,
        sim._unity_plugin,
        handle_id,
        timeout_s,
    )
