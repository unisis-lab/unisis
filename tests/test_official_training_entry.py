"""The example must not maintain a second LeRobot training implementation."""

import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from examples.synthesis.train import train_smolvla_lerobot as entry


class OfficialTrainingEntryTests(unittest.TestCase):
    def test_cli_is_forwarded_unchanged_to_official_main(self):
        args = ["train", "--policy.type=smolvla", "--steps=1", "--resume=true"]
        with (
            patch.object(sys, "argv", args),
            patch("lerobot.scripts.lerobot_train.main") as official,
        ):
            entry.main()
            official.assert_called_once_with()
            self.assertEqual(sys.argv, args)

    def test_official_errors_are_not_swallowed(self):
        with patch(
            "lerobot.scripts.lerobot_train.main",
            side_effect=ValueError("invalid checkpoint"),
        ):
            with self.assertRaisesRegex(ValueError, "invalid checkpoint"):
                entry.main()

    def test_real_official_help_is_available_offline(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "examples.synthesis.train.train_smolvla_lerobot",
                "--policy.type=smolvla",
                "--help",
            ],
            env={
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            },
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in (
            "--dataset.root",
            "--policy.empty_cameras",
            "--resume",
            "--steps",
        ):
            self.assertIn(option, result.stdout)


if __name__ == "__main__":
    unittest.main()
