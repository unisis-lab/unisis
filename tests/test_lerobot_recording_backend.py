#!/usr/bin/env python3
"""
Focused tests for the LeRobotDataset recording backend.
"""

import os
import sys
import tempfile
import unittest

import numpy as np

# Add project root directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unisis.engine.data.recording.backends import LeRobotDatasetBackend


class FakeWriter:
    def __init__(self):
        self.episode_buffer = {"size": 0}


class FakeLeRobotDataset:
    created_kwargs = None
    resumed_kwargs = None

    def __init__(self):
        self.writer = FakeWriter()
        self.frames = []
        self.saved_episodes = 0
        self.finalized = False

    @classmethod
    def create(cls, **kwargs):
        cls.created_kwargs = kwargs
        return cls()

    @classmethod
    def resume(cls, **kwargs):
        cls.resumed_kwargs = kwargs
        return cls()

    def add_frame(self, frame):
        self.frames.append(frame)
        self.writer.episode_buffer["size"] += 1

    def has_pending_frames(self):
        return self.writer.episode_buffer["size"] > 0

    def save_episode(self, parallel_encoding=True):
        self.saved_episodes += 1
        self.writer.episode_buffer = {"size": 0}

    def finalize(self):
        self.finalized = True


class LeRobotDatasetBackendTests(unittest.TestCase):
    def test_create_and_record_single_step(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            backend = LeRobotDatasetBackend(
                output_dir=tmpdir,
                repo_id="user/test_dataset",
                fps=30,
                task="pick cube",
                dataset_cls=FakeLeRobotDataset,
            )

            backend.start_episode(episode=0)
            backend.record_step(
                observation={
                    "observation": {
                        "state": [1.0, 2.0, 3.0],
                        "images": {
                            "front": [[[0, 0, 0], [255, 255, 255]]],
                            "wrist": [[[1, 2, 3], [4, 5, 6]]],
                        },
                    }
                },
                action=[0.1, 0.2],
            )

            dataset = backend._dataset
            self.assertIsNotNone(dataset)
            self.assertEqual(len(dataset.frames), 1)
            self.assertEqual(dataset.frames[0]["task"], "pick cube")
            self.assertTrue(
                isinstance(dataset.frames[0]["observation.state"], np.ndarray)
            )
            self.assertTrue(isinstance(dataset.frames[0]["action"], np.ndarray))
            np.testing.assert_allclose(
                dataset.frames[0]["observation.state"],
                np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
            )
            np.testing.assert_allclose(
                dataset.frames[0]["action"],
                np.asarray([0.1, 0.2], dtype=np.float32),
            )
            self.assertIn("observation.images.front", dataset.frames[0])
            self.assertIn("observation.images.wrist", dataset.frames[0])
            self.assertTrue(
                isinstance(dataset.frames[0]["observation.images.front"], np.ndarray)
            )
            self.assertTrue(
                isinstance(dataset.frames[0]["observation.images.wrist"], np.ndarray)
            )

            self.assertIsNotNone(FakeLeRobotDataset.created_kwargs)
            self.assertEqual(
                FakeLeRobotDataset.created_kwargs["repo_id"], "user/test_dataset"
            )
            self.assertEqual(
                FakeLeRobotDataset.created_kwargs["root"],
                os.path.join(tmpdir, "user/test_dataset"),
            )
            self.assertEqual(FakeLeRobotDataset.created_kwargs["fps"], 30)

    def test_finish_episode_saves_buffered_frames(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            backend = LeRobotDatasetBackend(
                output_dir=tmpdir,
                repo_id="user/test_dataset",
                fps=30,
                dataset_cls=FakeLeRobotDataset,
            )

            backend.start_episode(episode=3)
            backend.record_step(
                observation={"observation": {"state": [0.0], "images": {}}},
                action=[1.0],
                language_instruction="move arm",
            )

            num_frames = backend.finish_episode()

            self.assertEqual(num_frames, 1)
            self.assertEqual(backend._dataset.saved_episodes, 1)
            self.assertEqual(backend._dataset.writer.episode_buffer["size"], 0)

    def test_finalize_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            backend = LeRobotDatasetBackend(
                output_dir=tmpdir,
                repo_id="user/test_dataset",
                fps=30,
                dataset_cls=FakeLeRobotDataset,
            )

            backend.start_episode(episode=0)
            backend.record_step(
                observation={"observation": {"state": [0.0], "images": {}}},
                action=[1.0],
            )
            backend.finish_episode()

            output_path = backend.finalize()

            self.assertEqual(output_path, os.path.join(tmpdir, "user/test_dataset"))
            self.assertTrue(backend._dataset.finalized)

            # Repeated finalization is safe
            backend.finalize()
            self.assertTrue(backend._dataset.finalized)

    def test_resume_uses_resume_constructor(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            FakeLeRobotDataset.resumed_kwargs = None
            FakeLeRobotDataset.created_kwargs = None
            root = os.path.join(tmpdir, "user", "test_dataset")
            os.makedirs(os.path.join(root, "meta"), exist_ok=True)
            with open(
                os.path.join(root, "meta", "info.json"), "w", encoding="utf-8"
            ) as fh:
                fh.write("{}")
            backend = LeRobotDatasetBackend(
                output_dir=tmpdir,
                repo_id="user/test_dataset",
                fps=30,
                dataset_cls=FakeLeRobotDataset,
                resume=True,
            )

            backend.start_episode(episode=1)
            backend.record_step(
                observation={"observation": {"state": [0.0], "images": {}}},
                action=[1.0],
            )

            self.assertIsNotNone(FakeLeRobotDataset.resumed_kwargs)
            self.assertIsNone(FakeLeRobotDataset.created_kwargs)
            self.assertEqual(
                FakeLeRobotDataset.resumed_kwargs["repo_id"], "user/test_dataset"
            )

    def test_existing_root_auto_resumes_instead_of_create(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            FakeLeRobotDataset.created_kwargs = None
            FakeLeRobotDataset.resumed_kwargs = None
            root = os.path.join(tmpdir, "user", "test_dataset")
            os.makedirs(os.path.join(root, "meta"), exist_ok=True)
            with open(os.path.join(root, "meta", "info.json"), "w", encoding="utf-8") as fh:
                fh.write("{}")

            backend = LeRobotDatasetBackend(
                output_dir=tmpdir,
                repo_id="user/test_dataset",
                fps=30,
                dataset_cls=FakeLeRobotDataset,
                resume=False,
            )
            backend.start_episode(episode=0)
            backend.record_step(
                observation={"observation": {"state": [0.0], "images": {}}},
                action=[1.0],
            )

            self.assertIsNone(FakeLeRobotDataset.created_kwargs)
            self.assertIsNotNone(FakeLeRobotDataset.resumed_kwargs)
            self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")


# Exercise the official installed API, including encoding and resume, rather than
# only accepting arbitrary kwargs in the fake above.
def test_official_dataset_image_and_video_roundtrip(tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    for use_videos in (False, True):
        output_dir = tmp_path / ("videos" if use_videos else "images")
        for resume in (False, True):
            backend = LeRobotDatasetBackend(
                output_dir=str(output_dir),
                repo_id="local/roundtrip",
                fps=30,
                task="move arm",
                use_videos=use_videos,
                vcodec="h264",
                resume=resume,
            )
            backend.start_episode(episode=int(resume))
            for frame in range(3):
                backend.record_step(
                    observation={
                        "observation": {
                            "state": [float(frame)],
                            "images": {
                                "front": np.full(
                                    (32, 32, 3), frame * 50, dtype=np.uint8
                                )
                            },
                        }
                    },
                    action=[float(frame) / 10],
                )
            assert backend.finish_episode() == 3
            assert backend.finish_episode() == 0
            root = backend.finalize()
            assert backend.finalize() == root

        dataset = LeRobotDataset("local/roundtrip", root=root, video_backend="pyav")
        assert dataset.num_frames == 6
        assert dataset.num_episodes == 2
        for index in range(6):
            sample = dataset[index]
            assert sample["episode_index"].item() == index // 3
            assert sample["frame_index"].item() == index % 3
            np.testing.assert_allclose(sample["timestamp"], [(index % 3) / 30])
            np.testing.assert_allclose(sample["action"], [(index % 3) / 10])
            np.testing.assert_allclose(sample["observation.state"], [index % 3])
            assert sample["task"] == "move arm"
            assert tuple(sample["observation.images.front"].shape) == (3, 32, 32)
        if use_videos:
            feature = dataset.meta.features["observation.images.front"]
            assert feature["info"]["video.codec"] == "h264"
            assert list((output_dir / "local/roundtrip/videos").rglob("*.mp4"))


def test_simulator_recorder_defaults_to_lerobot_and_finalizes_pending_episode(tmp_path):
    from unisis import Unisis

    class Collector:
        def collect(self):
            return {"observation": {"state": [1.0]}}

    sim = Unisis(backend="genesis")
    controller = sim.register_recorder(
        output_dir=str(tmp_path),
        repo_id="local/default",
        collector=Collector(),
        backend_config={"dataset_cls": FakeLeRobotDataset},
    )
    assert isinstance(controller.backend, LeRobotDatasetBackend)
    sim.start_recording_episode(task="move")
    sim.set_recorder_action([0.5])
    for callback in sim._after_step_callbacks:
        callback(sim, 1)
    root = sim.finalize_recorder()
    assert root == str(tmp_path / "local/default")
    assert controller.backend._dataset.saved_episodes == 1
    assert controller.backend._dataset.frames[0]["task"] == "move"
    assert controller.backend._dataset.finalized
    assert not controller.is_recording


def test_legacy_backend_is_rejected(tmp_path):
    import pytest

    from unisis import Unisis

    sim = Unisis(backend="genesis")
    with pytest.raises(ValueError, match="Unsupported recorder backend: legacy"):
        sim.register_recorder(
            backend="legacy", output_dir=str(tmp_path), repo_id="local/old"
        )
