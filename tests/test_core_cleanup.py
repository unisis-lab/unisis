"""Regression checks for explicit failures, sensor records and command dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from unisis import Unisis
from unisis.engine import sensor_runtime
from unisis.engine.commands.router.router import Router
from unisis.engine.config import FrameSource
from unisis.engine.data.recording.api import RecordingSpec, register_standard_recorder
from unisis.sensors.base import SensorRecord
from unisis.synthesis.adapters.genesis_adapter import GenesisAdapter
from unisis.synthesis.env.base_env import BaseEnvConfig, UnisisBaseEnv


class SensorTests(unittest.TestCase):
    def setUp(self):
        self.sim = Unisis(backend="mujoco", service=None)
        self.sim._scene_manager = Mock()
        self.sim._scene_manager.is_built.return_value = False
        self.sim._backend = Mock()
        self.camera = self.sim.add_scene_camera({"pos": [1, 2, 3], "res": [64, 32]})
        self.robot = Mock()
        self.robot.get_backend_index.return_value = 7
        self.robot.get_link.return_value = {"index_local": 2}

    def test_invalid_source_never_falls_back_to_physics(self):
        for source in ("untiy", "", None, 5):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.sim.get_sensor_output(self.camera, source=source)
        self.sim._backend.get_scene_camera_output.assert_not_called()

    def test_valid_sources_keep_their_routing(self):
        for source in (FrameSource.PHYSICS, "PHYSICS"):
            self.sim.get_sensor_output(self.camera, source=source)
        self.assertEqual(self.sim._backend.get_scene_camera_output.call_count, 2)
        with patch("unisis.engine.sensor_runtime.fetch_unity_camera_frame_blocking") as fetch:
            for source in (FrameSource.UNITY, "UNITY"):
                self.sim.get_sensor_output(self.camera, source=source)
            self.assertEqual(fetch.call_count, 2)

    def test_sensor_records_preserve_sync_metadata_and_backend_routing(self):
        entity_camera = self.sim.add_entity_sensor(self.robot, {"link": "hand"})
        tactile = self.sim.add_entity_sensor(self.robot, {
            "type": "tactile", "link": "finger", "layout": "points",
            "probe_local_pos": [[0, 0, 0]],
        })
        record = self.sim.get_sensor(entity_camera)
        self.assertIsInstance(record, SensorRecord)
        self.assertEqual((record.kind, record.entity_idx, record.link_idx_local),
                         ("entity_sensor", 7, 2))
        self.assertIs(self.sim.get_tactile_sensor_backend(tactile),
                      self.sim.get_sensor(tactile).backend_obj)
        with self.assertRaises(ValueError):
            self.sim.get_tactile_sensor_backend(self.camera)
        self.sim.get_sensor_output(entity_camera)
        self.sim._backend.get_sensor_output.assert_called_once_with(
            self.sim.get_scene(), record.backend_obj, record.config)
        cameras = sensor_runtime.get_camera_sensors_for_sync(self.sim._sensor_handles)
        self.assertEqual([c["kind"] for c in cameras], ["scene_camera", "entity_sensor"])
        self.assertEqual(cameras[1]["entity_idx"], 7)
        self.assertEqual(cameras[0]["res"], [64, 32])
        touch = sensor_runtime.get_tactile_sensors_for_sync(self.sim._sensor_handles)[0]
        self.assertEqual(touch["probe_positions"], [0, 0, 0])
        self.assertEqual(touch["link_idx_local"], 2)
        self.sim.get_sensor(self.camera).config["pos"] = [4, 5, 6]
        self.assertEqual(
            sensor_runtime.get_camera_sensors_for_sync(self.sim._sensor_handles)[0]["pos"],
            [4, 5, 6],
        )

    def test_unknown_and_closed_handles_fail(self):
        with self.assertRaises(KeyError):
            self.sim.get_sensor("missing")
        self.sim.close_scene(sync_state=False)
        with self.assertRaises(KeyError):
            self.sim.get_sensor(self.camera)

    def test_recording_features_survive_metadata_removal(self):
        spec = RecordingSpec.so101_vla(repo_id="local/test", task="pick")
        with patch("unisis.engine.unisis.LeRobotDatasetBackend") as backend:
            controller = register_standard_recorder(
                self.sim, spec, camera_handles={"top": self.camera, "wrist": self.camera},
            )
        features = backend.call_args.kwargs["features"]
        self.assertEqual(features["observation.images.top"]["shape"], (480, 640, 3))
        self.assertIn(controller.on_step, self.sim._after_step_callbacks)
        self.assertEqual(controller.collector.camera_handles["top"], self.camera)
        with self.assertRaises(TypeError):
            self.sim.register_recorder(repo_id="local/test", camera_metadata={})

    def test_synthesis_camera_resolution_keeps_real_configs_and_handles(self):
        env = object.__new__(UnisisBaseEnv)
        env.config = BaseEnvConfig()
        env.sim = self.sim
        env.require_robot = lambda: self.robot
        self.assertEqual(env._resolve_dataset_camera_recording_inputs([]), ([], {}))
        configs, handles = env._resolve_dataset_camera_recording_inputs([
            {"key": "top", "kind": "scene", "res": (64, 32)},
            {"key": "wrist", "kind": "entity", "link": "hand"},
        ])
        self.assertEqual(configs[0]["res"], (64, 32))
        self.assertEqual(self.sim.get_sensor(handles["wrist"]).config["link"], "hand")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            env._resolve_dataset_camera_recording_inputs([{"key": "top"}, {"key": "top"}])

    def test_synthesis_video_uses_sensor_query(self):
        env = object.__new__(UnisisBaseEnv)
        env.sim = self.sim
        env._scene_built = True
        env._is_recording = False
        env._recording_camera_handle = self.camera
        env.get_sim_dt_seconds = lambda: 0.01
        env.get_recording_fps = lambda: 50
        camera = self.sim.get_sensor(self.camera).backend_obj
        env.start_recording()
        env.step()
        camera.render.assert_not_called()
        env.step()
        camera.render.assert_called_once()
        camera.start_recording.assert_called_once()


class ForceAndRouterTests(unittest.TestCase):
    def test_force_failures_are_not_swallowed(self):
        adapter = object.__new__(GenesisAdapter)
        robot = SimpleNamespace(backend_entity=object(), control_joint_forces=Mock())
        adapter.robot_entity = robot
        adapter._control_finger_forces([0], [0])
        robot.control_joint_forces.assert_not_called()
        adapter._control_finger_forces([1], [0])
        robot.control_joint_forces.assert_called_once_with([1.0], joint_indices=[0])
        robot.control_joint_forces.side_effect = ValueError("invalid joint")
        with self.assertRaisesRegex(ValueError, "invalid joint"):
            adapter._control_finger_forces([1], [0])
        del robot.control_joint_forces
        with self.assertRaises(NotImplementedError):
            adapter._control_finger_forces([1], [0])

    def test_router_dispatch_keeps_order_without_comparing_payloads(self):
        class Command(dict):
            def __eq__(self, other):
                raise AssertionError("Dispatch must not compare command payloads")

        router = Router()
        calls = []
        for name, priority in (("second", 2), ("first", 1)):
            router.register_handler(SimpleNamespace(
                command_type=name, priority=priority, can_handle=lambda cmd: True,
                handle=lambda cmd, ctx, name=name: calls.append((name, cmd["id"])) or True,
            ))
        for i in range(3):
            router.route(Command(id=i))
        router.process_pending({})
        self.assertEqual(calls, [(name, i) for i in range(3) for name in ("first", "second")])
        self.assertEqual(router.get_pending_count(), 0)


if __name__ == "__main__":
    unittest.main()
