import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from unisis.engine.data.recording.backends.lerobot_dataset import LeRobotDatasetBackend
from unisis.engine.data.recording.controller import RecorderController


class RecordingContracts(unittest.TestCase):
    def test_noninteger_sampling_ratio_has_no_accumulating_drift(self):
        backend = Mock()
        collector = Mock()
        collector.collect.return_value = {}
        recorder = RecorderController(
            SimpleNamespace(get_sim_dt_seconds=lambda: 0.002),
            backend,
            collector,
            record_hz=30,
        )
        recorder.start_episode()
        sampled = []
        for step in range(5000):
            before = backend.record_step.call_count
            recorder.on_step(None, step)
            if backend.record_step.call_count > before:
                sampled.append(step * 0.002)
        self.assertEqual(len(sampled), 300)
        for index, t in enumerate(sampled):
            self.assertGreaterEqual(t + 1e-10, index / 30)
            self.assertLess(t - index / 30, 0.002 + 1e-10)

    def test_creation_failure_and_retry_preserve_all_existing_files(self):
        class FailingDataset:
            @staticmethod
            def create(**kwargs):
                Path(kwargs["root"]).mkdir()
                (Path(kwargs["root"]) / "partial").write_text("partial")
                raise RuntimeError("injected failure")

        with tempfile.TemporaryDirectory() as directory:
            backend = LeRobotDatasetBackend(
                directory, "recording", 30, features={}, dataset_cls=FailingDataset
            )
            root = Path(backend.root)
            (root / "meta").mkdir(parents=True)
            (root / "meta" / "scene_init.json").write_text("original")
            (root / "custom").mkdir()
            (root / "custom" / "notes").write_text("keep")
            stale = Path(str(root) + ".sidecar")
            stale.mkdir()
            (stale / "old").write_text("keep too")
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    backend._ensure_dataset()
                self.assertEqual(
                    (root / "meta" / "scene_init.json").read_text(), "original"
                )
                self.assertEqual((root / "custom" / "notes").read_text(), "keep")
                self.assertFalse((root / "partial").exists())
                self.assertEqual((stale / "old").read_text(), "keep too")

    def test_success_restores_unknown_sidecar_directories(self):
        class Dataset:
            @staticmethod
            def create(**kwargs):
                Path(kwargs["root"]).mkdir()
                return object()

        with tempfile.TemporaryDirectory() as directory:
            backend = LeRobotDatasetBackend(
                directory, "recording", 30, features={}, dataset_cls=Dataset
            )
            root = Path(backend.root)
            (root / "custom").mkdir(parents=True)
            (root / "custom" / "notes").write_text("keep")
            backend._ensure_dataset()
            self.assertEqual((root / "custom" / "notes").read_text(), "keep")
