"""Recommended CLI defaults, shared scene wiring and extracted SO101 drivers."""

import argparse
import contextlib
import importlib
import io
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

RECOMMENDED = (
    "examples.robot.franka.pick_place_cube",
    "examples.robot.so101.pick_place_cube",
    "examples.robot.franka.ik",
    "examples.robot.so101.joint_control",
    "examples.sensors.camera.capture",
    "examples.sensors.camera.robot_views",
    "examples.sensors.tactile.grasp_sphere",
    "examples.teleop.keyboard.cartesian",
    "examples.datasets.lerobot_franka",
)


def example_parser(module_name):
    """Capture the real parser before main can initialize physics or hardware."""
    class ParserReady(Exception):
        pass

    def stop(parser, *args, **kwargs):
        raise ParserReady(parser)

    module = importlib.import_module(module_name)
    with patch.object(argparse.ArgumentParser, "parse_args", stop):
        try:
            module.main()
        except ParserReady as exc:
            return exc.args[0]
    raise AssertionError(f"No parser in {module_name}")


class RecommendedCliTests(unittest.TestCase):
    def test_defaults_are_cpu_headless_and_client_opt_in(self):
        for name in RECOMMENDED:
            with self.subTest(module=name):
                parser = example_parser(name)
                positional = ["record"] if name.endswith("lerobot_franka") else []
                args = parser.parse_args(positional)
                self.assertFalse(args.vis)
                self.assertFalse(getattr(args, "client", False))
                self.assertFalse(getattr(args, "gpu", False))
                self.assertEqual(args.backend, "g")
                self.assertTrue(parser.parse_args(positional + ["-v"]).vis)
                if hasattr(args, "client"):
                    self.assertTrue(parser.parse_args(positional + ["--client"]).client)
                    self.assertFalse(parser.parse_args(positional + ["--no-client"]).client)

    def test_unsupported_options_fail_instead_of_being_ignored(self):
        cases = (
            ("examples.robot.franka.pick_place_cube", ["--no-client"]),
            ("examples.robot.franka.pick_place_cube", ["--cpu"]),
            ("examples.robot.so101.pick_place_cube", ["--client"]),
            ("examples.sensors.camera.robot_views", ["-b", "m"]),
            ("examples.sensors.tactile.grasp_sphere", ["-b", "n"]),
        )
        for name, argv in cases:
            with self.subTest(module=name, argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    example_parser(name).parse_args(argv)
                self.assertEqual(exc.exception.code, 2)

    def test_ik_is_bounded_and_device_selection_is_exclusive(self):
        parser = example_parser("examples.robot.franka.ik")
        self.assertEqual(parser.parse_args([]).steps, 500)
        self.assertTrue(parser.parse_args(["--gpu"]).gpu)
        self.assertFalse(parser.parse_args(["--cpu"]).gpu)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--cpu", "--gpu"])

    def test_live_keyboard_requires_a_display_before_scene_creation(self):
        from examples.teleop.keyboard import cartesian
        with (
            patch("sys.argv", ["cartesian"]),
            patch("examples.robot.franka._scene.FrankaScene") as scene,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exc:
                cartesian.main()
            self.assertEqual(exc.exception.code, 2)
            scene.assert_not_called()

    def test_keep_open_requires_a_viewer_before_starting_physics(self):
        for name in RECOMMENDED[:2]:
            module = importlib.import_module(name)
            with (
                self.subTest(module=name),
                patch("sys.argv", [name, "--keep-open"]),
                patch.object(module, "run") as run,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as exc:
                    module.main()
                self.assertEqual(exc.exception.code, 2)
                run.assert_not_called()

    def test_shared_scene_passes_native_viewer_and_client_flags(self):
        from examples.robot.franka._scene import FrankaScene
        for vis, client in ((False, False), (True, False), (False, True)):
            with self.subTest(vis=vis, client=client), patch("examples.robot.franka._scene.Unisis") as sim:
                env = FrankaScene("genesis", vis=vis, client=client)
                config = sim.return_value.create_scene.call_args.kwargs
                self.assertEqual(config["show_viewer"], vis)
                self.assertEqual(config["enable_unity_sync"], client)
                env.close()
                sim.return_value.close_scene.assert_called_once()


class ExtractedSo101Tests(unittest.TestCase):
    def test_existing_direct_script_launchers_still_show_help(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("realsense_so101_purple_die", "realsense_so101_purple_die_body_record"):
            with self.subTest(script=name):
                script = root / "examples/teleop/realsense" / f"{name}.py"
                result = subprocess.run(
                    [sys.executable, str(script), "--help"], cwd=root,
                    capture_output=True, text=True, timeout=30,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--replay", result.stdout)

    def test_replay_interpolates_recorded_times_and_finishes(self):
        from examples.datasets._so101_replay import So101LerobotDatasetReplay
        replay = So101LerobotDatasetReplay(
            actions=np.array([[0.] * 6, [2.] * 6, [4.] * 6]),
            timestamps_s=np.array([10., 10.3, 10.9]),
            loop=False,
        )
        apply = Mock()
        replay.bind(apply_joint_qpos=apply)
        with patch("examples.datasets._so101_replay.time.monotonic", side_effect=[0., 0.15, 1.]), contextlib.redirect_stdout(io.StringIO()):
            replay.tick()
            replay.tick()
            replay.tick()
        np.testing.assert_allclose(apply.call_args_list[0].args[0], [0.] * 5)
        np.testing.assert_allclose(apply.call_args_list[1].args[0], [1.] * 5)
        self.assertAlmostEqual(apply.call_args_list[1].args[1], 1.)
        np.testing.assert_allclose(apply.call_args_list[2].args[0], [4.] * 5)
        self.assertTrue(replay.recording_finished())
        replay.tick()
        self.assertEqual(apply.call_count, 3)

    def test_cancelled_replay_never_commands_joints(self):
        from examples.datasets._so101_replay import So101LerobotDatasetReplay
        replay = So101LerobotDatasetReplay(actions=np.zeros((2, 6)))
        apply = Mock()
        replay.bind(apply_joint_qpos=apply)
        replay.cancel()
        replay.tick()
        apply.assert_not_called()

    def test_task_cancellation_releases_and_discards_recording(self):
        from examples.teleop.realsense._so101_die_task import So101DieAutoPickPlace
        task = So101DieAutoPickPlace(dice=[])
        opened, discarded, committed = Mock(), Mock(), Mock()
        task.bind(open_gripper=opened, record_discard=discarded, record_stop_success=committed)
        task._phase = "close"
        task._recording_rollout = True
        with contextlib.redirect_stdout(io.StringIO()):
            task.cancel()
        opened.assert_called_once()
        discarded.assert_called_once()
        committed.assert_not_called()
        self.assertFalse(task.is_active())

    def test_entrypoints_share_the_extracted_scene_and_replay(self):
        from examples.datasets import _so101_replay as replay
        from examples.teleop.realsense import _so101_die_scene as scene
        from examples.teleop.realsense import realsense_so101_purple_die as main
        from examples.teleop.realsense import (
            realsense_so101_purple_die_body_record as body,
        )
        self.assertIs(main.add_so101_purple_die_scene, scene.add_so101_purple_die_scene)
        self.assertIs(body.add_so101_purple_die_scene, scene.add_so101_purple_die_scene)
        self.assertIs(main.So101LerobotDatasetReplay, replay.So101LerobotDatasetReplay)
        self.assertIs(body.So101LerobotDatasetReplay, replay.So101LerobotDatasetReplay)


if __name__ == "__main__":
    unittest.main()
