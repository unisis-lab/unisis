"""Exercise PI05's real action queue with tiny predictions and explicit noise."""

import hashlib
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from unisis.workflows.errors import WorkflowError
from unisis.workflows.policies.lerobot import LeRobotPolicy, _PI05Noise


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("lerobot", "transformers")),
    "requires PI05 dependencies; run in profiles/pi05",
)
class PI05NoiseTests(unittest.TestCase):
    @staticmethod
    def policy(source="cpu"):
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        config = SimpleNamespace(
            n_action_steps=3,
            chunk_size=5,
            max_action_dim=7,
            use_visual_memory=False,
            use_proprioceptive_memory=False,
            rtc_config=None,
        )
        model = PI05Policy.__new__(PI05Policy)
        torch.nn.Module.__init__(model)
        model.config = config
        model.predict_action_chunk = Mock(
            side_effect=lambda batch, *, noise: (
                noise.clone() if noise is not None else torch.zeros(1, 5, 7)
            )
        )
        # Keep the upstream select_action/reset implementations and their real queue.
        model.select_action = Mock(wraps=model.select_action)
        policy = LeRobotPolicy.__new__(LeRobotPolicy)
        policy.torch = torch
        policy.model = model
        policy.contract = SimpleNamespace(
            state_names=["state"], action_names=list(range(7)), cameras={}
        )
        policy.pre = lambda batch: batch
        policy.post = lambda action: action
        policy._metadata = {}
        policy._noise = _PI05Noise(torch, config, source=source, policy_device="mps")
        policy.reset(seed=7)
        return policy

    @staticmethod
    def observation():
        return {"observation.state": np.zeros(1), "task": "place"}

    def test_one_cpu_sample_per_official_action_chunk_despite_global_rng_use(self):
        policy = self.policy()
        reference = torch.Generator(device="cpu").manual_seed(7)
        chunks = [
            torch.normal(0.0, 1.0, size=(1, 5, 7), generator=reference)
            for _ in range(3)
        ]
        for index in range(7):
            torch.rand(100 + index)
            actual = policy.act(self.observation())
            np.testing.assert_array_equal(actual, chunks[index // 3][0, index % 3])
        self.assertEqual(policy.model.predict_action_chunk.call_count, 3)
        calls = policy.model.select_action.call_args_list
        self.assertEqual(
            [bool(call.kwargs) for call in calls], [True, False, False] * 2 + [True]
        )
        for call in policy.model.predict_action_chunk.call_args_list:
            self.assertEqual(call.kwargs["noise"].device.type, "cpu")
            self.assertEqual(call.kwargs["noise"].dtype, torch.float32)
        noise = policy.metadata()["noise"]
        self.assertEqual(noise["seed"], 7)
        self.assertEqual(noise["reset_seed"], 7)
        self.assertEqual(noise["source"], "cpu")
        self.assertEqual(noise["shape"], [1, 5, 7])
        self.assertEqual(
            noise["chunk_sha256"],
            [hashlib.sha256(chunk.numpy().tobytes()).hexdigest() for chunk in chunks],
        )
        noise["chunk_sha256"].clear()
        self.assertEqual(len(policy.metadata()["noise"]["chunk_sha256"]), 3)

    def test_seeded_reset_replays_and_none_reset_continues_generator(self):
        policy = self.policy()
        first = policy.act(self.observation())
        first_hash = policy.metadata()["noise"]["chunk_sha256"]
        policy.reset(seed=7)
        self.assertEqual(policy.metadata()["noise"]["chunk_sha256"], [])
        np.testing.assert_array_equal(policy.act(self.observation()), first)
        self.assertEqual(policy.metadata()["noise"]["chunk_sha256"], first_hash)
        reference = torch.Generator(device="cpu")
        reference.set_state(policy._noise.generator.get_state())
        expected = torch.normal(0.0, 1.0, size=(1, 5, 7), generator=reference)
        policy.reset()
        self.assertIsNone(policy.metadata()["noise"]["reset_seed"])
        self.assertEqual(policy.metadata()["noise"]["seed"], 7)
        np.testing.assert_array_equal(policy.act(self.observation()), expected[0, 0])
        self.assertNotEqual(policy.metadata()["noise"]["chunk_sha256"], first_hash)

    def test_postprocess_failure_does_not_shift_noise_from_official_queue(self):
        policy = self.policy()
        policy.post = Mock(side_effect=ValueError("bad processor"))
        with self.assertRaisesRegex(ValueError, "bad processor"):
            policy.act(self.observation())
        policy.post = lambda action: action
        policy.act(self.observation())
        self.assertEqual(policy._noise.actions_selected, 2)
        self.assertEqual(policy.model.predict_action_chunk.call_count, 1)
        self.assertEqual(len(policy.metadata()["noise"]["chunk_sha256"]), 1)

    def test_native_mode_never_constructs_cpu_generator_or_passes_noise(self):
        with patch.object(
            torch, "Generator", side_effect=AssertionError("CPU generator")
        ):
            policy = self.policy(source="policy")
        for _ in range(7):
            policy.act(self.observation())
        self.assertTrue(
            all(not call.kwargs for call in policy.model.select_action.call_args_list)
        )
        self.assertTrue(
            all(
                call.kwargs["noise"] is None
                for call in policy.model.predict_action_chunk.call_args_list
            )
        )
        self.assertEqual(policy.metadata()["noise"]["device"], "mps")
        self.assertEqual(policy.metadata()["noise"]["chunk_sha256"], [])

    def test_invalid_noise_options_fail_before_loading_model(self):
        contract = SimpleNamespace(
            language_required=True, model_dump=lambda **kwargs: {}
        )
        kwargs = dict(
            path="unused",
            revision=None,
            device="cpu",
            execution_horizon=None,
            contract=contract,
            task_contract=contract,
        )
        for value in (None, 0, [], "cuda", "mps"):
            with (
                self.subTest(value=value),
                patch(
                    "unisis.workflows.policies.lerobot._checkpoint_directory"
                ) as checkpoint,
            ):
                with self.assertRaises(WorkflowError) as error:
                    LeRobotPolicy(**kwargs, options={"noise_device": value})
                self.assertEqual(error.exception.code, "invalid_config")
                checkpoint.assert_not_called()
        for source in ("cpu", "policy"):
            with (
                self.subTest(smolvla=source),
                patch(
                    "unisis.workflows.policies.lerobot._checkpoint_directory",
                    return_value=(Path("unused"), None),
                ),
                patch(
                    "unisis.workflows.policies.lerobot.read_json",
                    return_value={"type": "smolvla"},
                ),
                patch("unisis.workflows.policies.lerobot.validate_features"),
                patch(
                    "unisis.workflows.policies.lerobot._validate_processors"
                ) as processors,
            ):
                with self.assertRaises(WorkflowError) as error:
                    LeRobotPolicy(**kwargs, options={"noise_device": source})
                self.assertEqual(error.exception.code, "invalid_config")
                processors.assert_not_called()


if __name__ == "__main__":
    unittest.main()
