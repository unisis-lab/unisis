"""Failure cases found in the repository audit."""

import pickle
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from unisis.engine.data.recording.controller import RecorderController
from unisis.engine.sync.server import UnitySyncServer
from unisis.sensors.base import SensorRecord
from unisis.synthesis.agent.vision.capture import capture_views
from unisis.synthesis.agent.vision.types import VisionCaptureRequest, VisionViewSpec


class CaptureTests(unittest.TestCase):
    def capture(self, camera, **view_options):
        sensor = SensorRecord(camera, {"pos": (0, 0, 1), "res": (2, 2), "fov": 60}, "scene_camera")
        sim = Mock()
        sim.get_sensor.return_value = sensor
        sim.get_sensor_output.return_value = {"rgb": np.zeros((2, 2, 3), dtype=np.uint8)}
        env = SimpleNamespace(sim=sim, _recording_camera_handle="camera")
        with tempfile.TemporaryDirectory() as directory:
            manifest = capture_views(env, VisionCaptureRequest(
                run_id="test", phase="before", output_dir=Path(directory),
                views=[VisionViewSpec(view_id="front", view_kind="fixed", pos=(1, 2, 3), lookat=(0, 0, 0), **{"res": (2, 2), **view_options})],
            ))
            written = list(Path(directory).glob("*.png"))
        return sensor, sim, manifest, written

    def test_missing_pose_api_fails_without_reading_or_writing_an_image(self):
        sensor, sim, manifest, written = self.capture(object())
        self.assertFalse(manifest.captures[0].ok)
        self.assertTrue(manifest.errors)
        self.assertEqual(sensor.config, {"pos": (0, 0, 1), "res": (2, 2), "fov": 60})
        sim.get_sensor_output.assert_not_called()
        self.assertEqual(written, [])

    def test_backend_failure_does_not_retry_other_signatures(self):
        camera = Mock()
        camera.set_pose.side_effect = RuntimeError("camera failed")
        _, sim, manifest, _ = self.capture(camera)
        self.assertIn("camera failed", manifest.errors[0])
        camera.set_pose.assert_called_once()
        camera.set_transform.assert_not_called()
        camera.set_pos.assert_not_called()
        sim.get_sensor_output.assert_not_called()

    def test_unsupported_camera_settings_fail_without_mutating_the_camera(self):
        for options in ({"res": (320, 240)}, {"fov": 35}, {"gui": True}):
            with self.subTest(options=options):
                camera = Mock()
                sensor, sim, manifest, written = self.capture(camera, **options)
                self.assertFalse(manifest.captures[0].ok)
                self.assertIn("existing resolution", manifest.errors[0])
                self.assertEqual(sensor.config, {"pos": (0, 0, 1), "res": (2, 2), "fov": 60})
                camera.set_pose.assert_not_called()
                sim.get_sensor_output.assert_not_called()
                self.assertEqual(written, [])

    def test_image_dimensions_must_match_camera_config(self):
        with patch("unisis.synthesis.agent.vision.capture._capture_rgb_array",
                   return_value=np.zeros((3, 3, 3), dtype=np.uint8)):
            _, _, manifest, written = self.capture(Mock())
        self.assertFalse(manifest.captures[0].ok)
        self.assertIn("dimensions", manifest.errors[0])
        self.assertEqual(written, [])

    def test_successful_pose_change_keeps_capture_working(self):
        camera = Mock()
        sensor, _, manifest, written = self.capture(camera)
        camera.set_pose.assert_called_once_with(pos=(1., 2., 3.), lookat=(0., 0., 0.), up=(0., 0., 1.))
        self.assertTrue(manifest.captures[0].ok)
        self.assertEqual(manifest.errors, [])
        self.assertEqual(sensor.config["pos"], (1., 2., 3.))
        self.assertEqual(len(written), 1)


class RecordingClockTests(unittest.TestCase):
    def setUp(self):
        self.backend = Mock()
        self.collector = Mock()
        self.collector.collect.side_effect = lambda: {}
        self.recorder = RecorderController(
            None, self.backend, self.collector, record_hz=30, record_clock="wall",
        )
        with patch("unisis.engine.data.recording.controller.time.monotonic", return_value=0):
            self.recorder.start_episode()

    def test_large_gap_fails_without_claiming_unwritten_frames(self):
        with patch("unisis.engine.data.recording.controller.time.monotonic", return_value=3):
            with self.assertRaisesRegex(RuntimeError, "more than one second"):
                self.recorder.on_step(None, 1)
        self.assertEqual(self.recorder._wall_frames_committed, 0)
        self.backend.record_step.assert_not_called()

    def test_short_gap_preserves_the_frame_count(self):
        with patch("unisis.engine.data.recording.controller.time.monotonic", return_value=0.5):
            self.recorder.on_step(None, 1)
        self.assertEqual(self.backend.record_step.call_count, 16)
        self.assertEqual(self.recorder._wall_frames_committed, 16)


class MeshBindingTests(unittest.TestCase):
    def test_http_binding_follows_transport_not_advertised_url(self):
        with tempfile.TemporaryDirectory() as directory:
            for host in ("127.0.0.1", "0.0.0.0"):
                with self.subTest(host=host):
                    server = UnitySyncServer(
                        SimpleNamespace(host=host, set_receive_callback=Mock(),
                                        set_connected_callback=Mock(), set_disconnected_callback=Mock()),
                        mesh_http_port=0, mesh_url_host="renderer-host",
                        mesh_collector=SimpleNamespace(project_root=directory), state_collector=Mock(),
                    )
                    with patch("unisis.engine.sync.server._ReuseAddressHTTPServer") as http:
                        server._start_mesh_http_server()
                        server._mesh_http_thread.join(2)
                        self.assertFalse(server._mesh_http_thread.is_alive())
                        self.assertEqual(http.call_args.args[0], (host, 0))


class PolicyReceiverFailureTests(unittest.TestCase):
    def test_failed_receiver_wakes_consumers_and_surfaces_cause(self):
        from unisis.policies.lerobot_async.client import (
            AsyncPolicyClient,
            AsyncPolicyClientConfig,
        )
        from unisis.policies.lerobot_async.runtime import legacy_runtime_available

        if not legacy_runtime_available():
            self.skipTest("Run in profiles/lerobot-async (LeRobot 0.6.1 gRPC)")

        def _run_case(payload: bytes) -> None:
            client = AsyncPolicyClient(AsyncPolicyClientConfig(
                server_address="localhost:1", pretrained_name_or_path="unused",
            ))
            client._shutdown.clear()
            client._started = True
            client._stub = Mock()
            client._stub.GetActions.return_value = SimpleNamespace(data=payload)
            waiting = threading.Event()
            failures = []
            original_wait = client._action_ready.wait

            def wait(timeout=None):
                waiting.set()
                return original_wait(timeout)

            def consume():
                try:
                    client.get_action(block=True)
                except RuntimeError as exc:
                    failures.append(exc)

            thread = threading.Thread(target=consume, daemon=True)
            try:
                with patch.object(client._action_ready, "wait", side_effect=wait):
                    thread.start()
                    self.assertTrue(waiting.wait(2))
                    client.start_action_receiver()
                    client._receiver_thread.join(2)
                    thread.join(2)
                self.assertFalse(thread.is_alive())
                self.assertFalse(client.running)
                self.assertEqual(len(failures), 1)
                self.assertIsNotNone(failures[0].__cause__)
                for operation in (
                    client.get_action,
                    client.ready_to_send_observation,
                    client.actions_available,
                    client.queue_size,
                    lambda c=client: c.offer_observation({}),
                ):
                    with self.assertRaisesRegex(RuntimeError, "receiver failed"):
                        operation()
            finally:
                client.stop()
                thread.join(2)

        for payload in (b"invalid pickle", pickle.dumps(["not an action"])):
            with self.subTest(payload=payload):
                _run_case(payload)


if __name__ == "__main__":
    unittest.main()
