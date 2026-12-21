"""Unity sync bridge helpers extracted from the ``Unisis`` facade."""

from __future__ import annotations

import logging
from typing import Any, Optional

from unisis.engine import sensor_runtime

logger = logging.getLogger(__name__)


def start_sync_impl(sim: Any) -> None:
    """Start TCP/HTTP Unity sync server and push pending scene metadata."""
    if sim._service is None:
        return
    if sim._unity_started:
        return
    try:
        from unisis.engine.sync.plugin import UnitySyncPlugin
        from unisis.engine.transports import TCP

        transport = TCP(host=sim._service.host, port=sim._service.port)
        state_collector = sim._backend.get_state_collector() if sim._backend else None
        mesh_collector = sim._backend.get_mesh_collector() if sim._backend else None
        sim._unity_plugin = UnitySyncPlugin(
            transport=transport,
            mesh_http_port=sim._service.mesh_http_port,
            mesh_url_host=sim._service.mesh_url_host,
            state_collector=state_collector,
            mesh_collector=mesh_collector,
        )
        if sim._pending_unity_visual_scene_offset is not None:
            off = sim._pending_unity_visual_scene_offset
            if isinstance(off, (list, tuple)) and len(off) >= 3:
                sim._unity_plugin.server._unity_visual_scene_offset = (
                    float(off[0]),
                    float(off[1]),
                    float(off[2]),
                )
        sim._unity_plugin.server.on_client_connected = sim._on_unity_client_connected
        if not sim._unity_plugin.start():
            raise RuntimeError("Sync transport failed to start")
        sim._unity_started = True
        sim._unity_plugin.server.set_state_sync_hz(sim._unity_sync_hz)
        if sim._pending_unity_visual_scene_offset is not None:
            sim._unity_plugin.server.set_unity_visual_scene_offset(
                sim._pending_unity_visual_scene_offset
            )
        logger.info(
            "UnisisRender sync listening on %s:%s",
            sim._service.host,
            sim._service.port,
        )
    except Exception as exc:
        if sim._unity_plugin is not None:
            sim._unity_plugin.stop()
        sim._unity_plugin = None
        sim._unity_started = False
        raise RuntimeError(
            f"Could not start UnisisRender sync at {sim._service.host}:{sim._service.port}"
        ) from exc


def stop_sync_impl(sim: Any) -> None:
    """Stop active Unity sync server."""
    if sim._unity_plugin is not None:
        sim._unity_plugin.server.on_client_connected = None
        sim._unity_plugin.stop()
        sim._unity_plugin = None
    sim._unity_started = False


def register_scene_entities_with_unity(sim: Any) -> None:
    """Push entity tags, surface colors, names, and mesh registrations to Unity."""
    plugin = sim._unity_plugin
    if plugin is None:
        return
    all_entities = sim._entity_manager.get_all_entities()
    n_mesh_type = 0
    n_with_idx = 0
    registered = 0

    for entity in all_entities:
        idx = (
            entity.get_backend_index()
            if hasattr(entity, "get_backend_index")
            else getattr(entity, "idx", None)
        )
        tags = entity.get_config_value("tags")
        if tags:
            tag_list = list(tags) if isinstance(tags, (list, tuple)) else [tags]
            entity.set_tags(tag_list)
            if idx is not None:
                plugin.register_entity_tags(entity, tag_list)
        sc = entity.get_config_value("surface_color")
        if (
            sc is not None
            and isinstance(sc, (list, tuple))
            and len(sc) >= 3
            and idx is not None
        ):
            color = list(sc[:4]) if len(sc) >= 4 else list(sc[:3]) + [1.0]
            plugin.register_entity_color(entity, color)
        if idx is not None and getattr(entity, "id", None):
            plugin.register_entity_name(entity, str(entity.id))

        et = getattr(entity, "type", None) or getattr(entity, "entity_type", None)
        if et not in ("mjcf", "urdf", "usd", "mesh", "flex"):
            continue
        n_mesh_type += 1
        if idx is None or (isinstance(idx, int) and idx < 0):
            logger.debug("build_scene: skip mesh registration for %s (idx=%s)", entity.id, idx)
            continue
        n_with_idx += 1
        if entity in sim._entities_for_mesh:
            continue
        plugin.register_entity_for_mesh(entity)
        registered += 1

    if registered > 0:
        logger.debug("Registered %d mesh entities for Unity sync", registered)
    elif all_entities and (n_mesh_type == 0 or n_with_idx == 0):
        logger.debug(
            "build_scene mesh not registered: total=%d mesh_like=%d with_idx=%d",
            len(all_entities),
            n_mesh_type,
            n_with_idx,
        )


def attach_ee_tracking_and_sensors_to_unity(sim: Any) -> None:
    """Bind deferred EE tracking command handler and sensor definitions after build."""
    plugin = sim._unity_plugin
    if plugin is None:
        return
    if sim._ee_tracking_config is not None:
        robot_entity, target_entity, ee_link_name, motors_dof_idx = sim._ee_tracking_config
        sim._ee_tracking_config = None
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
            plugin.register_command_handler(
                TargetTrackingHandler(
                    target_entity_idx=tgt_be.idx,
                    robot_entity=robot_entity,
                    ee_link_name=ee_link_name,
                    motors_dof_idx=dofs,
                )
            )

    if not sim._sensor_handles:
        return
    sensors_list = sensor_runtime.get_camera_sensors_for_sync(sim._sensor_handles)
    if sensors_list:
        plugin.send_camera_sensors(sensors_list)

    def _reapply_sensors() -> None:
        if sim._sensor_handles:
            plugin.send_camera_sensors(
                sensor_runtime.get_camera_sensors_for_sync(sim._sensor_handles)
            )
        tl = sensor_runtime.get_tactile_sensors_for_sync(sim._sensor_handles)
        if tl:
            plugin.send_tactile_sensors(tl)

    plugin.set_on_mesh_sent(_reapply_sensors)
    tactile_list = sensor_runtime.get_tactile_sensors_for_sync(sim._sensor_handles)
    if tactile_list:
        plugin.send_tactile_sensors(tactile_list)
        plugin.set_state_enricher(
            lambda state: sensor_runtime.enrich_state_with_tactile(
                sim,
                sim._scene_manager.get_scene(),
                sim._sensor_handles,
                state,
            )
        )


def pump_interactive_ui_impl(sim: Any) -> None:
    """Refresh Unity I/O and local viewer events without advancing physics."""
    scene = sim._scene_manager.get_scene()
    if scene is None:
        return
    if sim._unity_plugin is not None:
        try:
            sim._unity_plugin.process_commands(
                scene,
                entity_map=sim._build_entity_map(),
                idx_to_unisis_entity=sim._build_idx_to_unisis_entity(),
                callbacks=sim._unity_callbacks,
                unisis=sim,
            )
        except Exception as exc:
            logger.debug("pump_interactive_ui process_commands ignored error: %s", exc)
    if sim._backend_name == "newton":
        pump = getattr(scene, "_viewer_pump_events_only", None)
        if callable(pump):
            try:
                pump()
            except Exception as exc:
                logger.debug("Newton viewer event pump error: %s", exc)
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
        except Exception as exc:
            logger.debug("Visualizer update error: %s", exc)


def step_unity_sync_impl(sim: Any, scene: Any) -> None:
    """Process inbound Unity commands, spring-drag forces, and post-connect resync."""
    if sim._unity_plugin is None or scene is None:
        return
    entity_map = sim._build_entity_map()
    idx_to_unisis_entity = sim._build_idx_to_unisis_entity()
    sim._unity_plugin.process_commands(
        scene,
        entity_map=entity_map,
        idx_to_unisis_entity=idx_to_unisis_entity,
        callbacks=sim._unity_callbacks,
        unisis=sim,
    )
    spring_handler = getattr(sim._unity_plugin.server, "spring_drag_handler", None)
    if spring_handler is not None:
        spring_handler.apply_active_forces(scene)
    server = sim._unity_plugin.server
    if getattr(server, "_resync_after_connect", False):
        server._resync_after_connect = False
        if server.transport.is_connected():
            logger.info(
                "Post-connect resync: sending meshes and scene state to Unity"
            )
            server.send_state(scene)


def send_ui_log_impl(
    sim: Any,
    text: str,
    *,
    time: Optional[str] = None,
    color: Optional[str] = None,
    entries: Optional[list[dict[str, str]]] = None,
) -> bool:
    if sim._unity_plugin is None:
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
    return sim._unity_plugin.send_ui_log(batch)


def is_interactive_viewer_running_impl(sim: Any) -> bool:
    """Return whether the backend interactive viewer window (if any) is still open."""
    if sim._backend_name not in ("newton", "mujoco"):
        return True
    scene = sim._scene_manager.get_scene()
    if scene is None:
        return True
    viewer = getattr(scene, "_viewer", None)
    if viewer is None:
        if sim._backend_name == "newton":
            sim._newton_viewer_was_running = False
        return True
    if hasattr(viewer, "is_running"):
        running = bool(viewer.is_running())
        if sim._backend_name == "mujoco":
            return running
        if running:
            sim._newton_viewer_was_running = True
            return True
        if not sim._newton_viewer_was_running:
            return True
        return False
    return True
