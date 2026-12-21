"""The generated training CLI must parse with the installed official trainer."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from unisis.workflows.training.finetune import training_command


class TrainingCommandTests(unittest.TestCase):
    def test_native_parser_accepts_finetuning_flags_without_loading_a_model(self):
        from lerobot.configs import parser
        from lerobot.configs.train import TrainPipelineConfig
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

        @parser.wrap()
        def parse_config(config: TrainPipelineConfig):
            config.validate()
            return config

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = root / "checkpoint"
            SmolVLAConfig(device="cpu", push_to_hub=False).save_pretrained(prepared)
            requested = SimpleNamespace(
                dataset=root / "dataset", learning_rate=1e-5, steps=3, batch_size=2, seed=7
            )
            command = training_command(
                requested, prepared, root / "training", "cpu", "local/test"
            )
            with patch.object(sys, "argv", [command[2], *command[3:]]):
                actual = parse_config()

        self.assertFalse(actual.trackio.enable)
        self.assertFalse(actual.policy.push_to_hub)
        self.assertFalse(actual.policy.load_vlm_weights)
        self.assertEqual(actual.policy.type, "smolvla")
        self.assertEqual(actual.policy.device, "cpu")
        self.assertEqual(actual.dataset.video_backend, "pyav")
        self.assertEqual(actual.steps, 3)
        self.assertEqual(actual.save_freq, 3)
        self.assertEqual(actual.env_eval_freq, 0)
        self.assertEqual(actual.seed, 7)
        self.assertEqual(actual.optimizer.lr, 1e-5)
        self.assertEqual(actual.scheduler.num_warmup_steps, 0)
        self.assertEqual(actual.scheduler.num_decay_steps, 3)
        self.assertEqual(actual.scheduler.decay_lr, 1e-5)


if __name__ == "__main__":
    unittest.main()
