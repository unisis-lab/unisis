"""Render requests must not silently accept a stale scene or failed service."""

import base64
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from unisis import Unisis
from unisis.engine import sensor_runtime
from unisis.engine.config import load_default
from unisis.engine.sync.server import UnitySyncServer
from unisis.sensors.base import SensorRecord


class RenderSyncTests(unittest.TestCase):
    def make_sim(self, payloads):
        sim = Unisis(service=None)
        sim._sensor_handles["camera"] = SensorRecord(None, {}, "scene_camera")
        server = Mock()
        server.transport.is_connected.return_value = True
        server.request_camera_frame.return_value = True
        server.take_camera_frame_if_request_matches.side_effect = payloads
        server.decode_camera_frame_rgb24 = UnitySyncServer.decode_camera_frame_rgb24
        sim._unity_plugin = SimpleNamespace(server=server)
        return sim, server

    def ready_frame(self):
        return {"format": "rgb24", "width": 1, "height": 1, "channels": 3,
                "data_b64": base64.b64encode(bytes([255, 0, 0])).decode(), "scene_ready": True}

    def test_old_client_cannot_silently_return_a_stale_scene(self):
        frame = self.ready_frame()
        del frame["scene_ready"]
        sim, _ = self.make_sim([frame])
        with self.assertRaisesRegex(RuntimeError, "Rebuild/update the client"):
            sensor_runtime.fetch_unity_camera_frame_blocking(
                sim._sensor_handles, sim._unity_plugin, "camera", 1
            )

    def test_loading_retries_then_returns_confirmed_scene(self):
        sim, server = self.make_sim([{"error": "scene_assets_not_ready"}, self.ready_frame()])
        with patch("time.sleep"):
            rgb = sensor_runtime.fetch_unity_camera_frame_blocking(
                sim._sensor_handles, sim._unity_plugin, "camera", 1
            )["rgb"]
        self.assertEqual(rgb.tolist(), [[[255, 0, 0]]])
        self.assertEqual(server.request_camera_frame.call_count, 2)

    def test_start_sync_without_service_is_a_noop(self):
        sim = Unisis(service=None)
        sim.start_sync()
        self.assertIsNone(sim._unity_plugin)
        self.assertFalse(sim._unity_started)

    def test_service_failure_is_explicit_and_preserves_configuration(self):
        service = load_default()["service"]
        sim = Unisis(service=service)
        with patch("unisis.engine.sync.plugin.UnitySyncPlugin") as factory:
            factory.return_value.start.return_value = False
            with self.assertRaisesRegex(RuntimeError, "Could not start UnisisRender"):
                sim.start_sync()
            factory.return_value.stop.assert_called_once()
        self.assertIs(sim._service, service)
        self.assertFalse(sim._unity_started)

    def test_unimplemented_tactile_is_not_an_empty_success(self):
        from unisis.sensors.adapters.mujoco import create_entity_tactile
        with self.assertRaisesRegex(NotImplementedError, "contact-depth"):
            create_entity_tactile(None, None, {})
