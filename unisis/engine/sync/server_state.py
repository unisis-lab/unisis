"""State, deformable vertex, sensor metadata, and UI log streaming mixin for UnitySyncServer."""

import json
import logging
import os
import sys
import threading
import time
from typing import Any

from unisis.engine.exceptions import SendDataError
from unisis.engine.sync.wire_compare import (
    wire_compare_backend_tag,
    wire_compare_enabled,
    write_state_wire_capture,
)

logger = logging.getLogger(__name__)


def _log_sync_error(msg: str) -> None:
    """Log sync error via module logger and flush stderr."""
    logger.error("%s", msg)
    try:
        sys.stderr.flush()
    except OSError:
        return


class _UnitySyncStateMixin:
    """State snapshot throttling, serialization, UI log streaming, and sensor descriptors."""

    def send_state(self, scene, *, force: bool = False):
        """
        Collect backend state on the main thread and enqueue it for serialization
        and transmission on a worker thread.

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
                _be, idx = self._resolve_backend_entity(entity)
                if idx is None:
                    continue
                if self.mesh_sent_map.get(idx):
                    continue
                if self.mesh_sending_map.get(idx):
                    continue
                self.send_mesh_data(entity)
        except Exception as e:
            logger.warning(f"[UnitySync] send_state pending mesh failed: {e}")

        # Save scene reference for mesh collector to get model
        self._scene = scene

        try:
            # Backend state collection stays on the main thread.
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
                self._scene = scene
                self.send_deformable_state(scene)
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
            self.send_deformable_state(scene)
            return True

        except Exception as e:
            logger.warning(f"[UnitySync] Failed to add to send queue: {e}")
            return False

    def send_deformable_state(self, scene) -> bool:
        """Push MuJoCo flex vertex positions to Unity (``deformable_state``)."""
        if not self.transport.is_connected():
            return False
        model = getattr(scene, "model", None)
        if model is None or int(getattr(model, "nflex", 0) or 0) <= 0:
            return False
        collector = self.mesh_data_collector
        if collector is None or not hasattr(collector, "collect_all_flex_vertex_state"):
            return False
        try:
            msg = collector.collect_all_flex_vertex_state(scene)
        except Exception as e:
            logger.warning(f"[UnitySync] collect deformable failed: {e}")
            return False
        if not msg or not msg.get("flexes"):
            return False
        flex_name_to_idx: dict[str, int] = {}
        preferred = None
        fallback = None
        for entity in list(self.entities_for_mesh or []):
            _be, idx = self._resolve_backend_entity(entity)
            if idx is None:
                continue
            idx_i = int(idx)
            if fallback is None:
                fallback = idx_i
            if collector.is_deformable_entity(entity):
                if preferred is None:
                    preferred = idx_i
                eid = str(
                    getattr(entity, "id", None)
                    or getattr(_be, "id", None)
                    or getattr(_be, "entity_id", None)
                    or ""
                )
                if eid:
                    flex_name_to_idx[eid] = idx_i
                    flex_name_to_idx[eid.split("__")[-1]] = idx_i
        if preferred is not None:
            entity_idx = preferred
        elif fallback is not None:
            entity_idx = fallback
        if len(flex_name_to_idx) > 1 and len(msg.get("flexes") or []) > 1:
            grouped: dict[int, list[dict[str, Any]]] = {}
            for flex_entry in msg["flexes"]:
                fname = str(flex_entry.get("name") or "")
                target_idx = flex_name_to_idx.get(fname, entity_idx)
                grouped.setdefault(target_idx, []).append(flex_entry)
            ok_all = True
            for target_idx, entries in grouped.items():
                sub_msg = {**msg, "entity_idx": target_idx, "flexes": entries}
                try:
                    json_str = json.dumps(sub_msg, ensure_ascii=False, separators=(",", ":")) + "\n"
                    send_fn = getattr(self.transport, "send_immediate", self.transport.send)
                    ok_all = bool(send_fn(json_str)) and ok_all
                except Exception as e:
                    logger.warning(f"[UnitySync] send deformable failed: {e}")
                    ok_all = False
            return ok_all
        msg["entity_idx"] = entity_idx
        try:
            json_str = json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n"
            send_fn = getattr(self.transport, "send_immediate", self.transport.send)
            return bool(send_fn(json_str))
        except Exception as e:
            logger.warning(f"[UnitySync] send deformable failed: {e}")
            return False

    def _serialize_and_send(self, state):
        """
        Serialize and send the collected snapshot on a worker thread.
        Scene and backend access remain on the main thread.
        """
        with self._state_send_lock:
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
                except OSError:
                    return

    def set_state_enricher(self, enricher):
        """
        Set optional state enricher: callable(state_dict) -> state_dict.
        Called after collect_state before serialize (e.g. to add tactile displacement data).
        """
        self._state_enricher = enricher

    def send_camera_sensors(self, sensors_list: list) -> bool:
        """
        Send camera sensor definitions to Unity for left-side camera view display.
        sensors_list: list of dicts from sensor_runtime.get_camera_sensors_for_sync() (entity_sensor and scene_camera).
        """
        if not sensors_list or not self.transport.is_connected():
            return False
        msg = {"type": "camera_sensors", "sensors": sensors_list}
        json_str = json.dumps(msg) + "\n"
        send_fn = getattr(self.transport, "send_immediate", self.transport.send)
        if not send_fn(json_str):
            return False
        logger.info(f"[UnitySync] Sent {len(sensors_list)} camera sensor(s) to Unity")
        return True

    def send_tactile_sensors(self, sensors_list: list) -> bool:
        """
        Send tactile sensor definitions to Unity for right-side overlay (probe positions, normal, etc.).
        sensors_list: list of dicts from sensor_runtime.get_tactile_sensors_for_sync().
        """
        if not sensors_list or not self.transport.is_connected():
            return False
        msg = {"type": "tactile_sensors", "sensors": sensors_list}
        json_str = json.dumps(msg) + "\n"
        send_fn = getattr(self.transport, "send_immediate", self.transport.send)
        if not send_fn(json_str):
            return False
        logger.info(f"[UnitySync] Sent {len(sensors_list)} tactile sensor(s) to Unity")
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
            logger.info(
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
            logger.info(f"[UnitySync] Flushed {sent} pending ui_log line(s) to Unity")
