"""Mesh caching, serialization, and transport transmission mixin for UnitySyncServer."""

import json
import logging
import os

from unisis.engine.exceptions import SendDataError
from unisis.engine.sync.wire_compare import (
    wire_compare_backend_tag,
    wire_compare_enabled,
    write_mesh_wire_capture,
)

logger = logging.getLogger(__name__)


class _UnitySyncMeshMixin:
    """Entity mesh export, disk caching, HTTP URL tagging, and completion callbacks."""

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
            if self.mesh_sent_map.get(idx):
                return False
            if self.mesh_sending_map.get(idx):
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

        logger.info("[UnitySync] ===== Sending mesh data via file =====")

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
                logger.warning(f"[UnitySync] No mesh data for entity {entity_idx}, skip file send")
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
        logger.info(f"[UnitySync] ✓ Mesh data ready: {file_path} ({file_size_mb:.2f} MB)")

        file_msg = self.mesh_data_collector.create_file_message(
            mesh_data, file_path, relative_path
        )
        file_msg["content_hash"] = compute_mesh_content_hash(mesh_data)
        if self.mesh_base_url:
            filename = os.path.basename(file_path)
            file_msg["mesh_url"] = f"{self.mesh_base_url}/mesh/{filename}"
            logger.info(f"[UnitySync] Mesh URL: {file_msg['mesh_url']}")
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
        logger.info(f"[UnitySync] ✓✓✓ Mesh file path sent for entity {entity_idx}: {file_path}")
        logger.debug(f"[UnitySync] ✓✓✓ Contains {len(mesh_data['links'])} links, {total_geoms} geoms")
        if self._on_mesh_sent_callback:
            try:
                self._on_mesh_sent_callback()
            except Exception as e:
                logger.error(f"[UnitySync] on_mesh_sent_callback error: {e}")

        return True
