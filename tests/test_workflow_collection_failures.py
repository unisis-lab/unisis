"""Saved episodes must remain usable when a later rollout fails."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from unisis.workflows.collection import native
from unisis.workflows.collection.config import NativeCollectConfig
from unisis.workflows.rollout import run_trials
from unisis.workflows.runs import Run
from unisis.workflows.tasks.base import TaskContract
from unisis.workflows.training.finetune import validate_dataset


class CollectionFailureTests(unittest.TestCase):
    def setUp(self):
        self.contract = TaskContract(
            robot="mock", control_mode="position", action_names=("joint",),
            action_units=("rad",), action_low=(-1,), action_high=(1,),
            control_hz=20, state_names=("joint",), cameras={}, language_required=False,
        )
        self.config = NativeCollectConfig.model_validate({
            "task": {"options": {}},
            "policy": {"path": "/unused", "contract": self.contract.model_dump()},
            "trials": [{"seed": 0}, {"seed": 1}],
            "video": {"mode": "none"},
            "dataset": {"repo_id": "local/audit", "success_only": True},
        })

    def check_retained_episode(self, failure, status):
        observation = {"observation.state": np.zeros(1), "task": "test"}
        task = SimpleNamespace(
            contract=self.contract, horizon=1,
            descriptor=lambda: {"provider": "mock"},
            reset=lambda **_: observation,
            snapshot=lambda: {"state": np.zeros(1)},
            step=lambda action: (observation, 1., True, False, {"success": True, "applied_action": action}),
            close=Mock(),
        )
        policy = SimpleNamespace(
            metadata=lambda: {"provider": "mock"}, reset=Mock(), close=Mock(),
            act=Mock(side_effect=[np.zeros(1), failure]),
        )
        def execute(config, run, **kwargs):
            return run_trials(config, run, task_factory=lambda _: task,
                              policy_factory=lambda *_: policy, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            root = (Path(directory) / "run").resolve()
            with patch.object(native, "run_trials", side_effect=execute):
                with self.assertRaises(BaseException):
                    with Run(root, "collect", self.config) as run:
                        native.collect_native(self.config, run)
            state = json.loads((root / "run.json").read_text())
            self.assertEqual(state["status"], status)
            manifest, info = validate_dataset(root / "dataset", self.contract)
            self.assertEqual(manifest["dataset"]["frames"], 1)
            self.assertEqual(info["total_frames"], 1)
            self.assertEqual(manifest["episodes"][0]["source_trial_index"], 0)
            self.assertEqual(len(manifest["episodes"]), 1)
            self.assertEqual(state["artifacts"]["dataset_manifest"], str(root / "dataset/meta/workflows.json"))
        task.close.assert_called_once()
        policy.close.assert_called_once()

    def test_later_policy_failure_preserves_real_lerobot_episode_and_provenance(self):
        self.check_retained_episode(RuntimeError("second episode failed"), "failed")

    def test_interrupt_preserves_completed_episode(self):
        self.check_retained_episode(KeyboardInterrupt(), "cancelled")

    def test_cleanup_failure_does_not_replace_original_error(self):
        original = RuntimeError("policy failed")
        sink = Mock()
        sink.finalize.side_effect = OSError("disk failed")
        def fail(config, run, *, recorder_factory):
            recorder_factory(self.contract)
            raise original
        with patch.object(native, "run_trials", side_effect=fail), \
             patch.object(native, "NativeLeRobotSink", return_value=sink), \
             self.assertLogs(level="ERROR"):
            with self.assertRaises(RuntimeError) as raised:
                native.collect_native(self.config, SimpleNamespace(path=Path("/unused")))
        self.assertIs(raised.exception, original)
        self.assertIn("disk failed", original.__notes__[0])
        sink.finalize.assert_called_once()


if __name__ == "__main__":
    unittest.main()
