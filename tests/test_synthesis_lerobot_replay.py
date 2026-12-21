"""Synthesis replay uses one metadata adapter and official LeRobot selection."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from examples.synthesis.agent import replay_agent_dataset as agent
from examples.synthesis.libero import replay_libero_dataset as libero
from examples.synthesis.recorder import replay_cube_dataset as cube
from unisis.engine.data.recording.replay import (
    episode_bounds,
    load_dataset,
    matching_task_episode,
)


class SynthesisReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "dataset"
        writer = LeRobotDataset.create(
            "local/test",
            fps=10,
            root=self.root,
            video_backend="pyav",
            features={
                "action": {"dtype": "float32", "shape": (7,), "names": None},
                "observation.images.front": {
                    "dtype": "image",
                    "shape": (4, 5, 3),
                    "names": ["height", "width", "channels"],
                },
            },
        )
        for episode, task in enumerate(("pick", "place", "pick")):
            for frame in range(3):
                writer.add_frame(
                    {
                        "action": np.full(7, episode + frame / 10, dtype=np.float32),
                        "task": task,
                        "observation.images.front": np.zeros((4, 5, 3), dtype=np.uint8),
                    }
                )
            writer.save_episode()
        writer.finalize()
        self.dataset = load_dataset("local/test", self.root)

    def test_all_entrypoints_share_loading_and_bounds(self):
        for module in (cube, agent, libero):
            self.assertIs(module._load_lerobot_dataset, load_dataset)
            self.assertIs(module._episode_bounds, episode_bounds)
        for module in (agent, libero):
            self.assertIs(module._resolve_matching_task_episode, matching_task_episode)
        self.assertEqual(episode_bounds(self.dataset, 2), (6, 9))

    def test_task_selection_uses_official_filter(self):
        with patch.object(
            self.dataset.meta,
            "filter_episodes",
            wraps=self.dataset.meta.filter_episodes,
        ) as filtering:
            self.assertEqual(
                matching_task_episode(
                    self.dataset, task_text="pick", task_episode_index=1
                ),
                2,
            )
        filtering.assert_called_once()
        for task, index in (("pick", -1), ("pick", 2), ("missing", 0)):
            with self.subTest(task=task, index=index), self.assertRaises(ValueError):
                matching_task_episode(
                    self.dataset, task_text=task, task_episode_index=index
                )

    def test_invalid_global_bounds_and_filtered_dataset_are_rejected(self):
        for index in (-1, 3, 0.5):
            with self.subTest(index=index), self.assertRaises(ValueError):
                episode_bounds(self.dataset, index)
        selected = LeRobotDataset(
            "local/test", root=self.root, episodes=[2], video_backend="pyav"
        )
        self.assertEqual(
            matching_task_episode(selected, task_text="pick", task_episode_index=0), 2
        )
        with self.assertRaisesRegex(ValueError, "unfiltered"):
            episode_bounds(selected, 2)

    def test_runtime_manager_uses_official_episode_count(self):
        from examples.synthesis.recorder.dataset_runtime_manager import (
            DatasetRuntimeManager,
        )

        manager = DatasetRuntimeManager(output_dir=self.root.parent, repo_namespace="")
        self.assertEqual(manager.list_episode("dataset"), [0, 1, 2])
        self.assertEqual(manager._next_episode_index("dataset"), 3)
        self.assertIsNone(manager.env)

    def test_missing_metadata_has_actionable_errors(self):
        self.dataset.meta.episodes = self.dataset.meta.episodes.remove_columns("tasks")
        with self.assertRaisesRegex(RuntimeError, "episode-index"):
            matching_task_episode(self.dataset, task_text="pick", task_episode_index=0)
        self.dataset.meta.episodes = self.dataset.meta.episodes.remove_columns(
            "dataset_to_index"
        )
        with self.assertRaisesRegex(RuntimeError, "episode bounds"):
            episode_bounds(self.dataset, 0)

    def test_replay_skips_initial_action_without_decoding_images(self):
        for module in (agent, libero):
            args = Mock(
                episode_index=None,
                task_episode_index=1,
                max_frames=None,
                include_initial_action=False,
            )
            selected = module.resolve_episode_range(self.dataset, args, "pick")
            self.assertEqual(
                (selected.start_index, selected.end_index, selected.action_start_index),
                (6, 9, 7),
            )
            env = Mock()
            with patch.object(
                LeRobotDataset,
                "__getitem__",
                side_effect=AssertionError("must not decode cameras"),
            ):
                module.replay_actions(self.dataset, env, selected)
            self.assertEqual(env.step_action.call_count, 2)
            np.testing.assert_allclose(
                env.step_action.call_args_list[0].args[0], [2.1] * 7
            )
            args.include_initial_action = True
            args.max_frames = 1
            self.assertEqual(
                module.resolve_episode_range(self.dataset, args, "pick").total_actions,
                1,
            )
            args.include_initial_action = False
            with self.assertRaises(RuntimeError):
                module.resolve_episode_range(self.dataset, args, "pick")


if __name__ == "__main__":
    unittest.main()
