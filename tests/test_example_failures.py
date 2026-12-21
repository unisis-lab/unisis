"""Examples fail visibly, release resources and require explicit hardware setup."""

import contextlib
import importlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


class ExampleFailureTests(unittest.TestCase):
    def test_ik_failure_is_not_replaced_by_a_pose_or_hidden_by_capture(self):
        from examples.robot.franka import ik

        for failure in (RuntimeError("solver failed"), (np.full(9, np.nan),)):
            with self.subTest(failure=type(failure)), patch.object(ik, "Unisis") as factory:
                sim = factory.return_value
                robot = Mock()
                robot.get_joint_indices.return_value = list(range(9))
                robot.get_dof_positions.return_value = np.zeros(9)
                robot.inverse_kinematics.side_effect = [failure]
                sim.add_entity.side_effect = [Mock(), robot, Mock()]
                with patch("sys.argv", ["ik", "--steps", "1"]), self.assertRaises(RuntimeError):
                    ik.main()
                robot.control_joint_positions.assert_not_called()
                sim.add_entity_sensor.assert_not_called()
                sim.stop_sync.assert_called_once()
                sim.close_scene.assert_called_once()

    def test_ik_setup_failure_also_closes_scene(self):
        from examples.robot.franka import ik

        with patch.object(ik, "Unisis") as factory, patch("sys.argv", ["ik"]):
            factory.return_value.create_scene.side_effect = RuntimeError("build failed")
            with self.assertRaisesRegex(RuntimeError, "build failed"):
                ik.main()
            factory.return_value.close_scene.assert_called_once()

    def test_trajectory_write_failure_cannot_skip_scene_cleanup(self):
        for name in ("franka", "so101"):
            module = importlib.import_module(f"examples.robot.{name}.pick_place_cube")
            with self.subTest(robot=name), tempfile.TemporaryDirectory() as folder:
                args = SimpleNamespace(backend="g", output=Path(folder) / "trace.json")
                with patch.object(module, "Unisis") as factory:
                    factory.return_value.initialize.side_effect = RuntimeError("init failed")
                    with patch.object(Path, "write_text", side_effect=OSError("disk full")):
                        with self.assertRaisesRegex(OSError, "disk full"):
                            module.run(args)
                    factory.return_value.close_scene.assert_called_once()

    def test_policy_rejects_missing_or_nonfinite_images(self):
        from examples.teleop.realsense._so101_die_policy import (
            So101LerobotAsyncInference,
        )

        for frame in ({}, {"rgb": np.full((2, 2, 3), np.nan)}, {"rgb": np.zeros((2, 2))}):
            with self.subTest(frame_shape=np.shape(frame.get("rgb"))):
                client, sim = Mock(), Mock()
                sim.get_sensor_output.return_value = frame
                driver = So101LerobotAsyncInference(client=client, camera_handles={"top": "sensor"}, image_hw=(2, 2))
                driver.bind(sim=sim, get_joint_state=lambda: [0.] * 6, apply_joint_qpos=Mock())
                with self.assertRaises((RuntimeError, ValueError)):
                    driver.tick()
                client.offer_observation.assert_not_called()
                client.get_action.assert_not_called()

    def test_policy_uses_observed_state_and_propagates_camera_errors(self):
        from examples.teleop.realsense._so101_die_policy import (
            So101LerobotAsyncInference,
        )

        client, sim = Mock(), Mock()
        client.get_action.return_value = None
        sim.get_sensor_output.return_value = {"rgb": np.zeros((2, 2, 3), dtype=np.uint8)}
        measured = [0.1, -0.2, 0.3, 0.4, 0.5, 0.6]
        driver = So101LerobotAsyncInference(client=client, camera_handles={"top": "sensor"}, image_hw=(2, 2))
        driver.bind(sim=sim, get_joint_state=lambda: measured, apply_joint_qpos=Mock())
        with patch("unisis.policies.lerobot_async.pack_so101_raw_observation") as pack:
            driver.tick()
            self.assertEqual(pack.call_args.kwargs["state"], measured)
        sim.get_sensor_output.side_effect = RuntimeError("camera disconnected")
        with self.assertRaisesRegex(RuntimeError, "camera disconnected"):
            driver._read_images()

    def test_joint_observations_are_measured_and_never_fabricated(self):
        from examples.teleop.realsense.realsense_so101_pcb_cylinder import (
            _measured_joint_state,
        )

        robot = Mock()
        indices = [1, 2, 3, 4, 5, 6]
        robot.get_dof_positions.return_value = np.arange(6.)
        self.assertEqual(_measured_joint_state(robot, indices), list(np.arange(6.)))
        robot.get_dof_positions.assert_called_once_with(indices)
        for bad in (np.zeros(5), np.full(6, np.nan)):
            robot.get_dof_positions.return_value = bad
            with self.assertRaises(RuntimeError):
                _measured_joint_state(robot, indices)
        robot.get_dof_positions.side_effect = RuntimeError("read failed")
        with self.assertRaisesRegex(RuntimeError, "read failed"):
            _measured_joint_state(robot, indices)

    def test_replay_rejects_bad_actions_rates_and_timestamps(self):
        from examples.datasets._so101_replay import So101LerobotDatasetReplay

        for bad in (np.zeros((1, 12)), np.zeros(6), np.zeros((0, 6)), np.full((2, 6), np.nan)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                So101LerobotDatasetReplay(actions=bad)
        for hz in (0, -1, float("nan"), float("inf")):
            with self.subTest(hz=hz), self.assertRaises(ValueError):
                So101LerobotDatasetReplay(actions=np.zeros((2, 6)), action_hz=hz)
        for times in ([0], [1, 0], [0, 0], [0, float("nan")]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                So101LerobotDatasetReplay(actions=np.zeros((2, 6)), timestamps_s=times)

    def test_failed_policy_connection_is_closed(self):
        from examples.policies.so101_purple_die_lerobot_async import _run_smoke

        with patch("unisis.policies.lerobot_async.AsyncPolicyClient") as factory:
            factory.return_value.start.return_value = False
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(_run_smoke("localhost:1", "checkpoint", "smolvla"), 1)
            factory.return_value.stop.assert_called_once()

    def test_policy_entrypoint_reuses_driver_without_a_teleop_input_source(self):
        from examples.policies.so101_purple_die_lerobot_async import _run_sim
        from examples.teleop.realsense._so101_die_policy import (
            So101LerobotAsyncInference,
        )

        with (
            patch("unisis.policies.lerobot_async.AsyncPolicyClient") as factory,
            patch("examples.teleop.realsense.realsense_so101_pcb_cylinder.run") as run,
        ):
            _run_sim(server_address="localhost:1", pretrained_path="checkpoint",
                     policy_type="smolvla", policy_device="cpu", actions_per_chunk=50,
                     chunk_size_threshold=0.5, task="pick", max_steps=1,
                     vis=False, renderer_client=False)
            args = run.call_args.kwargs
            self.assertIsInstance(args["teleop_extension"], So101LerobotAsyncInference)
            self.assertTrue(args["teleop_extension"].is_active())
            self.assertTrue(args["synthetic"])
            self.assertFalse(args["enable_keyboard_ee"])
            self.assertFalse(args["enable_unity_sync"])
            factory.return_value.stop.assert_called_once()

    def test_present_usb_device_does_not_enable_hardware(self):
        from examples.teleop.realsense import realsense_so101_purple_die as demo

        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(Path, "is_file", return_value=True),
            patch("os.path.exists", return_value=True),
            patch.object(demo, "run_so101_teleop"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            demo.run(8765, "right", show_viewer=False)
            self.assertNotIn("SO101_LOCAL_PORT", os.environ)
            self.assertNotIn("SO101_SIM2REAL_URL", os.environ)


if __name__ == "__main__":
    unittest.main()
