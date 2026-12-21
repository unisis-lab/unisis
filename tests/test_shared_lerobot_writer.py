"""Both recording entry points must use the official LeRobot reader and writer."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from unisis.engine.data.recording.api import RecordingSpec
from unisis.engine.data.recording.backends.lerobot_dataset import LeRobotDatasetBackend
from unisis.engine.data.recording.collectors.default import DefaultObservationCollector
from unisis.engine.data.recording.controller import RecorderController
from unisis.workflows.collection.lerobot import NativeLeRobotSink
from unisis.workflows.errors import WorkflowError
from unisis.workflows.tasks.base import TaskContract


def contract(cameras=None):
    return TaskContract(
        robot="mock",
        control_mode="position",
        action_names=("joint",),
        action_units=("rad",),
        action_low=(-1,),
        action_high=(1,),
        control_hz=10,
        state_names=("joint",),
        cameras=cameras or {},
        language_required=True,
    )


class SharedWriterTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.features = {
            key: {"dtype": "float32", "shape": (1,), "names": ["joint"]}
            for key in ("action", "observation.state")
        }

    def writer(self, **kwargs):
        writer = LeRobotDatasetBackend(
            self.directory.name,
            "local/shared",
            10,
            features=self.features,
            **kwargs,
        )
        self.addCleanup(writer.finalize)
        return writer

    def frame(self, value=0):
        return {"action": [value], "observation.state": [value], "task": "test"}

    def test_official_save_discard_resume_and_close(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        writer = self.writer()
        writer.start_episode(0)
        action = np.array([0.25], dtype=np.float32)
        writer.record_step({"observation": {"state": action}}, action, "test")
        action[:] = 0.75
        self.assertIsInstance(writer._dataset, LeRobotDataset)
        self.assertEqual(writer.finish_episode(), 1)
        writer.record_frame(self.frame(0.5))
        writer.discard_episode()
        writer.record_frame(self.frame(0.75))
        self.assertEqual(writer.finish_episode(), 1)
        writer.record_frame(self.frame(0.9))
        root = writer.finalize()  # Unsaved third episode must be discarded.
        self.assertEqual(root, writer.finalize())
        with self.assertRaises(RuntimeError):
            writer.record_frame(self.frame())
        loaded = LeRobotDataset("local/shared", root=root, video_backend="pyav")
        self.assertEqual((len(loaded), loaded.num_episodes, loaded.fps), (2, 2, 10))
        self.assertAlmostEqual(float(loaded[0]["action"]), 0.25)
        resumed = LeRobotDatasetBackend(
            self.directory.name, "local/shared", 10, resume=True,
        )
        self.addCleanup(resumed.finalize)
        resumed.record_frame(self.frame(-0.5))
        self.assertEqual(resumed.features["action"]["names"], ["joint"])
        self.assertEqual(resumed.finish_episode(), 1)
        resumed.finalize()
        loaded = LeRobotDataset("local/shared", root=root, video_backend="pyav")
        self.assertEqual((len(loaded), loaded.num_episodes), (3, 3))
        self.assertEqual(int(loaded[2]["episode_index"]), 2)
        self.assertAlmostEqual(float(loaded[2]["action"]), -0.5)

    def test_resume_rejects_changed_rate_or_feature_contract(self):
        writer = self.writer()
        writer.record_frame(self.frame())
        writer.finish_episode()
        writer.finalize()
        info = Path(writer.root) / "meta/info.json"
        original = info.read_bytes()
        for change in (
            {"fps": 20},
            {
                "features": {
                    **self.features,
                    "action": {
                        "dtype": "float32",
                        "shape": (1,),
                        "names": ["different_joint"],
                    },
                }
            },
        ):
            with self.subTest(change=change):
                resumed = LeRobotDatasetBackend(
                    **{
                        "output_dir": self.directory.name,
                        "repo_id": "local/shared",
                        "fps": 10,
                        "features": self.features,
                        "resume": True,
                        **change,
                    }
                )
                try:
                    with self.assertRaises(ValueError):
                        resumed.record_frame(self.frame())
                finally:
                    resumed.finalize()
                self.assertEqual(info.read_bytes(), original)

    def test_both_entry_points_reject_nonfinite_values_and_wrong_dimensions(self):
        writer = self.writer()
        sink = NativeLeRobotSink(Path(self.directory.name) / "workflow", contract())
        self.addCleanup(sink.finalize)
        for key in ("action", "observation.state"):
            for value in ([np.nan], [np.inf], [0, 0], [[0]]):
                frame = {**self.frame(), key: value}
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        writer.record_frame(frame)
                    with self.assertRaises(WorkflowError) as error:
                        sink.add(frame, frame["action"])
                    self.assertEqual(error.exception.code, "invalid_dataset")
        self.assertIsNone(writer._dataset)
        self.assertIsNone(sink.writer._dataset)

    def test_workflow_keeps_language_and_action_bounds_checks(self):
        sink = NativeLeRobotSink(Path(self.directory.name) / "workflow", contract())
        self.addCleanup(sink.finalize)
        for frame in ({**self.frame(), "task": ""}, self.frame(1.01)):
            with self.assertRaises(WorkflowError):
                sink.add(frame, frame["action"])
        self.assertIsNone(sink.writer._dataset)

    def test_missing_and_invalid_images_fail_before_writing(self):
        features = {
            **self.features,
            "observation.images.front": {
                "dtype": "image",
                "shape": (4, 5, 3),
                "names": ["height", "width", "channels"],
            },
        }
        writer = LeRobotDatasetBackend(
            self.directory.name, "local/images", 10, features=features
        )
        self.addCleanup(writer.finalize)
        sink = NativeLeRobotSink(
            Path(self.directory.name) / "workflow",
            contract({"observation.images.front": (4, 5, 3)}),
        )
        self.addCleanup(sink.finalize)
        for image in (
            None,
            np.zeros((4, 5, 3)),
            np.zeros((4, 5, 4), dtype=np.uint8),
            np.zeros((8, 8, 3), dtype=np.uint8),
        ):
            with (
                self.subTest(shape=getattr(image, "shape", None)),
                self.assertRaises(ValueError),
            ):
                writer.record_frame({**self.frame(), "observation.images.front": image})
            with self.assertRaises(WorkflowError):
                sink.add({**self.frame(), "observation.images.front": image}, [0])
        with self.assertRaises(ValueError):
            writer.record_frame(self.frame())
        self.assertIsNone(writer._dataset)

    def test_teleop_image_resize_still_uses_official_storage(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.features["observation.images.front"] = {
            "dtype": "image",
            "shape": (4, 6, 3),
            "names": ["height", "width", "channels"],
        }
        writer = self.writer()
        writer.record_step(
            {
                "observation": {
                    "state": [0],
                    "images": {"front": np.full((8, 12, 3), 127, dtype=np.uint8)},
                }
            },
            [0],
            "test",
        )
        writer.finish_episode()
        loaded = LeRobotDataset(
            "local/shared", root=writer.finalize(), video_backend="pyav"
        )
        self.assertEqual(tuple(loaded[0]["observation.images.front"].shape), (3, 4, 6))

    def test_workflow_video_roundtrip_and_episode_selection(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        sink = NativeLeRobotSink(
            Path(self.directory.name) / "workflow",
            contract({"observation.images.front": (64, 64, 3)}),
        )
        self.addCleanup(sink.finalize)
        observation = {
            **self.frame(),
            "observation.images.front": np.full((64, 64, 3), 127, dtype=np.uint8),
        }
        sink.add(observation, [0.5])
        self.assertFalse(sink.finish_episode({"index": 0, "status": "timeout"}))
        for _ in range(3):
            sink.add(observation, [0.5])
        self.assertTrue(sink.finish_episode({"index": 1, "status": "success"}))
        sink.add(observation, [0.75])  # Interrupted episode.
        sink.finalize()
        self.assertIsInstance(sink.writer._dataset, LeRobotDataset)
        self.assertEqual(sink.frames, 3)
        self.assertEqual(
            sink.episodes,
            [
                {
                    "episode_index": 0,
                    "source_trial_index": 1,
                    "frames": 3,
                    "status": "success",
                }
            ],
        )
        loaded = LeRobotDataset("local/unisis", root=sink.root, video_backend="pyav")
        self.assertEqual((len(loaded), loaded.num_episodes), (3, 1))
        self.assertEqual(
            tuple(loaded[2]["observation.images.front"].shape), (3, 64, 64)
        )

    def test_workflow_can_keep_completed_failures_but_not_interrupted_episodes(self):
        sink = NativeLeRobotSink(
            Path(self.directory.name) / "workflow", contract(), success_only=False
        )
        self.addCleanup(sink.finalize)
        for index, status in enumerate(
            ("success", "timeout", "failure", "cancelled", "execution_error")
        ):
            sink.add(self.frame(), [0])
            self.assertEqual(
                sink.finish_episode({"index": index, "status": status}), index < 3
            )
        sink.finalize()
        self.assertEqual(sink.frames, 3)
        self.assertEqual(
            [row["source_trial_index"] for row in sink.episodes], [0, 1, 2]
        )

    def test_cleanup_closes_writer_even_if_discard_fails(self):
        writer = self.writer()
        writer._dataset = Mock()
        writer._dataset.clear_episode_buffer.side_effect = OSError("discard failed")
        writer._dataset.finalize.side_effect = OSError("close failed")
        with self.assertRaisesRegex(OSError, "discard failed") as error:
            writer.finalize()
        self.assertIn("close failed", error.exception.__notes__[0])
        writer._dataset.finalize.assert_called_once()
        with self.assertRaises(RuntimeError):
            writer.record_frame(self.frame())
        writer._dataset.clear_episode_buffer.side_effect = None
        writer._dataset.finalize.side_effect = None
        writer.finalize()  # Explicit retry still releases the writer.


class RecordingTimingTests(unittest.TestCase):
    def test_aligned_observation_is_a_snapshot_of_reused_buffers(self):
        state = np.zeros(1)
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        sim = SimpleNamespace(get_sensor_output=lambda _: {"rgb": image})
        collector = DefaultObservationCollector(sim, {"front": "camera"}, lambda: state)
        backend = Mock()
        recorder = RecorderController(
            sim, backend, collector, align_action_with_previous_observation=True
        )
        recorder.start_episode()
        recorder.on_step(sim, 0)
        state[:] = 1
        image[:] = 255
        recorder.on_step(sim, 1)
        saved = backend.record_step.call_args.kwargs["observation"]["observation"]
        np.testing.assert_array_equal(saved["state"], [0])
        np.testing.assert_array_equal(saved["images"]["front"], np.zeros_like(image))

    def test_custom_fps_uses_the_same_sampling_rate(self):
        spec = RecordingSpec.so101_vla(repo_id="local/test", task="test", fps=10)
        self.assertEqual(spec.record_hz, 10)
        backend = Mock()
        sim = SimpleNamespace(get_sim_dt_seconds=lambda: 0.01)
        recorder = RecorderController(
            sim, backend, Mock(collect=Mock(return_value={})), record_hz=spec.record_hz
        )
        recorder.start_episode()
        for step in range(300):
            recorder.on_step(sim, step)
        self.assertEqual(backend.record_step.call_count, 30)
        for rate in (30, np.nan, np.inf, 0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                RecordingSpec.so101_vla(
                    repo_id="local/test", task="test", fps=10, record_hz=rate
                )

    def test_sim_registration_defaults_to_fps_and_rejects_conflicting_rates(self):
        from unisis import Unisis

        sim = object.__new__(Unisis)
        sim._recorder_controller = None
        sim.register_step_callback = Mock()
        for rate in (30, np.inf, np.nan, 0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                sim.register_recorder(repo_id="local/test", fps=10, record_hz=rate)
        with tempfile.TemporaryDirectory() as directory:
            recorder = sim.register_recorder(
                repo_id="local/test", output_dir=directory, fps=10
            )
            self.assertEqual(recorder.record_hz, 10)
            recorder.finalize()

    def test_synthesis_rate_follows_dataset_fps_not_control_loop(self):
        from unisis.synthesis.env.base_env import BaseEnvConfig, UnisisBaseEnv

        env = object.__new__(UnisisBaseEnv)
        env.config = BaseEnvConfig()
        env._is_dataset_recording = env._dataset_recorder_registered = (
            env._scene_built
        ) = False
        env._scene_created = True
        env.sim = Mock()
        env._resolve_dataset_camera_recording_inputs = Mock(return_value=([], {}))
        env._get_dataset_action_provider = Mock(return_value=None)
        env.build_scene = Mock()
        env.start_dataset_recording_episode = Mock()
        self.assertEqual(env.get_dataset_recording_hz(), env.config.dataset_fps)
        env.start_dataset_recording(fps=10)
        self.assertEqual(env.sim.register_recorder.call_args.kwargs["record_hz"], 10)
        self.assertEqual(env.sim.register_recorder.call_args.kwargs["fps"], 10)

    def test_starting_twice_does_not_merge_episodes(self):
        recorder = RecorderController(None, Mock(), Mock())
        recorder.start_episode()
        with self.assertRaises(RuntimeError):
            recorder.start_episode()


if __name__ == "__main__":
    unittest.main()
