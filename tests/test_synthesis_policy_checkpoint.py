"""Synthesis evaluation shares checkpoint checks and uses strict official loading."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from safetensors.torch import save_file

from examples.synthesis.eval.eval_common import PolicyBundle
from unisis.workflows.errors import WorkflowError


class TinyPolicy(PreTrainedPolicy):
    """Exercise the real official weight loader without downloading a VLM."""

    config_class = SmolVLAConfig
    name = "test_synthesis_checkpoint"

    def __init__(self, config, **kwargs):
        super().__init__(config)
        self.weight = torch.nn.Parameter(torch.zeros(7))

    def get_optim_params(self):
        return self.parameters()

    def reset(self):
        pass

    def select_action(self, batch):
        return self.weight.unsqueeze(0)

    def predict_action_chunk(self, batch):
        return self.select_action(batch).unsqueeze(1)

    def forward(self, batch):
        return self.weight.sum(), {}


class SynthesisCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        SmolVLAConfig(device="cpu", push_to_hub=False).save_pretrained(self.root)
        save_file(
            {"weight": torch.arange(7, dtype=torch.float32)},
            self.root / "model.safetensors",
        )
        for name, registry in (
            ("pre", "normalizer_processor"),
            ("post", "unnormalizer_processor"),
        ):
            state = f"{name}.safetensors"
            save_file({"stats": torch.ones(1)}, self.root / state)
            (self.root / f"policy_{name}processor.json").write_text(
                json.dumps(
                    {
                        "steps": [{"registry_name": registry, "state_file": state}],
                    }
                )
            )
        factory = patch(
            "lerobot.policies.factory.get_policy_class", return_value=TinyPolicy
        )
        self.factory = factory.start()
        self.addCleanup(factory.stop)
        processors = patch(
            "lerobot.policies.factory.make_pre_post_processors",
            return_value=(lambda x: x, lambda x: x),
        )
        self.processors = processors.start()
        self.addCleanup(processors.stop)

    def load(self):
        return PolicyBundle.load(
            policy_path=self.root, device="cpu", rename_map={}, local_files_only=True
        )

    def test_real_official_loader_reads_all_weights_and_does_not_load_backbone_weights(
        self,
    ):
        bundle = self.load()
        np.testing.assert_array_equal(bundle.infer({}).action, np.arange(7))
        self.assertFalse(bundle.policy.config.load_vlm_weights)
        self.assertEqual(self.processors.call_args.args[1], str(self.root))

    def test_missing_and_unexpected_weights_fail_closed(self):
        for weights in (
            {"other": torch.zeros(7)},
            {"weight": torch.zeros(7), "extra": torch.ones(1)},
        ):
            save_file(weights, self.root / "model.safetensors")
            with self.subTest(keys=list(weights)), self.assertRaises(RuntimeError):
                self.load()
        self.processors.assert_not_called()

    def test_missing_saved_normalization_fails_before_model_construction(self):
        (self.root / "post.safetensors").unlink()
        with self.assertRaises(WorkflowError):
            self.load()
        self.factory.assert_not_called()

    def test_missing_model_file_fails_before_model_construction(self):
        (self.root / "model.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "model.safetensors"):
            self.load()
        self.factory.assert_not_called()

    def test_hub_resolution_honors_offline_flag(self):
        with patch(
            "huggingface_hub.snapshot_download", return_value=str(self.root)
        ) as download:
            PolicyBundle.load(
                policy_path="local/test-policy",
                device="cpu",
                rename_map={},
                local_files_only=True,
            )
        self.assertTrue(download.call_args.kwargs["local_files_only"])
        self.assertIn("model.safetensors", download.call_args.kwargs["allow_patterns"])

    def test_unsupported_policy_type_is_not_loaded_through_an_unsafe_generic_path(self):
        with patch(
            "lerobot.configs.policies.PreTrainedConfig.from_pretrained",
            return_value=SimpleNamespace(type="pi05"),
        ):
            with self.assertRaisesRegex(ValueError, "SmolVLA"):
                self.load()
        self.factory.assert_not_called()


class SynthesisActionTests(unittest.TestCase):
    def infer(self, action):
        bundle = PolicyBundle(
            policy=SimpleNamespace(select_action=lambda _: action),
            preprocess=None,
            postprocess=lambda x: x,
            env_preprocessor=None,
            device=torch.device("cpu"),
        )
        return bundle.infer({}).action

    def test_structured_policy_output_preserves_the_action(self):
        output = {
            "action": torch.arange(7, dtype=torch.float32).reshape(1, 7),
            "prediction": {"language": {"subtask": ["place the object"]}},
        }
        np.testing.assert_array_equal(self.infer(output), np.arange(7))

    def test_only_a_finite_single_seven_dimensional_action_is_accepted(self):
        for action in (
            np.zeros(6),
            np.zeros(8),
            np.zeros((2, 7)),
            np.zeros((1, 1, 7)),
            [np.nan] * 7,
            [np.inf] * 7,
        ):
            with self.subTest(shape=np.shape(action)), self.assertRaises(ValueError):
                self.infer(action)
        for action in (np.arange(7), torch.arange(7).reshape(1, 7)):
            np.testing.assert_array_equal(self.infer(action), np.arange(7))


if __name__ == "__main__":
    unittest.main()
