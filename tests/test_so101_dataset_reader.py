"""Read replay actions using real official LeRobot files, without camera decoding."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.datasets._so101_replay import RECORD_REPO_ID, load_lerobot_episode
from unisis.engine.data.recording.schema import SO101_ACTION_NAMES


class So101DatasetReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "dataset"

    def create(self, *, names=SO101_ACTION_NAMES, bad_action=False):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        dataset = LeRobotDataset.create(
            RECORD_REPO_ID,
            10,
            root=self.root,
            video_backend="pyav",
            features={
                "action": {"dtype": "float32", "shape": (6,), "names": list(names)},
                "observation.images.front": {
                    "dtype": "image",
                    "shape": (4, 5, 3),
                    "names": ["height", "width", "channels"],
                },
            },
        )
        for episode in range(2):
            for frame in range(3):
                action = np.full(6, episode + frame / 10, dtype=np.float32)
                if bad_action:
                    action[0] = np.nan
                dataset.add_frame(
                    {
                        "action": action,
                        "task": "test",
                        "observation.images.front": np.zeros((4, 5, 3), dtype=np.uint8),
                    }
                )
            dataset.save_episode()
        dataset.finalize()

    def test_official_episode_selection_preserves_actions_and_timestamps(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.create()
        # Even an unrelated corrupt Parquet file must not be scanned into the episode.
        (self.root / "data" / "unrelated.parquet").write_bytes(b"not a dataset shard")
        with patch.object(
            LeRobotDataset,
            "__getitem__",
            side_effect=AssertionError("must not decode images"),
        ):
            actions, times, fps = load_lerobot_episode(self.root, 1)
        np.testing.assert_allclose(actions[:, 0], [1, 1.1, 1.2])
        np.testing.assert_allclose(times, [0, 0.1, 0.2])
        self.assertEqual(actions.shape, (3, 6))
        self.assertEqual(fps, 10)

    def test_wrong_joint_order_is_rejected(self):
        self.create(names=SO101_ACTION_NAMES[::-1])
        with self.assertRaisesRegex(ValueError, "names/order"):
            load_lerobot_episode(self.root)

    def test_nonfinite_stored_actions_are_rejected(self):
        self.create(bad_action=True)
        with self.assertRaisesRegex(ValueError, "finite"):
            load_lerobot_episode(self.root)

    def test_invalid_frame_order_or_timeline_is_rejected(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.create()
        select = LeRobotDataset.select_columns
        for field, replacement in (
            ("frame_index", [1, 0, 2]),
            ("episode_index", [1, 1, 1]),
            ("timestamp", [0, 0.1, 0.1]),
            ("timestamp", [0, 0.1, np.nan]),
        ):

            def corrupted(dataset, keys, _field=field, _replacement=replacement):
                rows = select(dataset, keys)
                return {key: _replacement if key == _field else rows[key] for key in keys}

            with self.subTest(field=field, replacement=replacement):
                with patch.object(LeRobotDataset, "select_columns", corrupted):
                    with self.assertRaises(ValueError):
                        load_lerobot_episode(self.root)

    def test_invalid_or_missing_episode_is_rejected(self):
        self.create()
        for index in (-1, 0.5, 5):
            with self.subTest(index=index), self.assertRaises(ValueError):
                load_lerobot_episode(self.root, index)

    def test_missing_local_root_fails_before_constructing_reader(self):
        with patch("lerobot.datasets.lerobot_dataset.LeRobotDataset") as reader:
            with self.assertRaises(FileNotFoundError):
                load_lerobot_episode(self.root)
        reader.assert_not_called()

    def test_body_replay_fallback_uses_recorded_timestamps(self):
        from examples.teleop.realsense import (
            realsense_so101_purple_die_body_record as body,
        )

        nominal = np.array([0, 0.1, 0.2])
        with patch.object(body, "TRACE_DIR", Path(self.temp.name)):
            np.testing.assert_array_equal(body.replay_timestamps_s(0, nominal), nominal)
            path = Path(self.temp.name) / "episode_000000_record.jsonl"
            path.write_text('{"t": 10}\n{"t": 11}\n{"t": 12}\n')
            np.testing.assert_array_equal(
                body.replay_timestamps_s(0, nominal), [0, 1, 2]
            )


if __name__ == "__main__":
    unittest.main()
