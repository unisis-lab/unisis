"""Exercise XVLA inference integration, feature validation, and processors."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from safetensors.torch import save_file

from unisis.workflows.errors import WorkflowError
from unisis.workflows.policies.lerobot import (
    LeRobotPolicy,
    _validate_processors,
    _xvla_tokenizer,
    validate_features,
)


class XVLAFeatureValidationTests(unittest.TestCase):
    def setUp(self):
        self.libero_contract = SimpleNamespace(
            state_names=[f"s_{i}" for i in range(8)],
            action_names=[f"a_{i}" for i in range(7)],
            cameras={
                "observation.images.image": [256, 256, 3],
                "observation.images.image2": [256, 256, 3],
            },
        )
        self.xvla_config = {
            "type": "xvla",
            "empty_cameras": 1,
            "input_features": {
                "observation.state": {"shape": [9], "type": "STATE"},
                "observation.images.image": {"shape": [3, 256, 256], "type": "VISUAL"},
                "observation.images.image2": {"shape": [3, 256, 256], "type": "VISUAL"},
                "observation.images.empty_camera_0": {
                    "shape": [3, 224, 224],
                    "type": "VISUAL",
                },
            },
            "output_features": {"action": {"shape": [20], "type": "ACTION"}},
        }

    def test_valid_xvla_libero_features_pass(self):
        validate_features(self.xvla_config, self.libero_contract)

    def test_rejects_unsupported_model_type(self):
        config = {**self.xvla_config, "type": "unsupported_vla"}
        with self.assertRaises(WorkflowError) as ctx:
            validate_features(config, self.libero_contract)
        self.assertEqual(ctx.exception.code, "unsupported_policy")

    def test_rejects_mismatched_state_shape(self):
        config = {
            **self.xvla_config,
            "input_features": {
                **self.xvla_config["input_features"],
                "observation.state": {"shape": [10], "type": "STATE"},
            },
        }
        with self.assertRaises(WorkflowError) as ctx:
            validate_features(config, self.libero_contract)
        self.assertEqual(ctx.exception.code, "incompatible_policy")

    def test_rejects_mismatched_action_shape(self):
        config = {
            **self.xvla_config,
            "output_features": {"action": {"shape": [14], "type": "ACTION"}},
        }
        with self.assertRaises(WorkflowError) as ctx:
            validate_features(config, self.libero_contract)
        self.assertEqual(ctx.exception.code, "incompatible_policy")

    def test_rejects_mismatched_cameras(self):
        config = {
            **self.xvla_config,
            "input_features": {
                "observation.state": {"shape": [9], "type": "STATE"},
                "observation.images.wrong_cam": {"shape": [3, 256, 256], "type": "VISUAL"},
            },
        }
        with self.assertRaises(WorkflowError) as ctx:
            validate_features(config, self.libero_contract)
        self.assertEqual(ctx.exception.code, "incompatible_policy")

    def test_valid_generic_xvla_matching_contract_passes(self):
        generic_contract = SimpleNamespace(
            state_names=[f"s_{i}" for i in range(12)],
            action_names=[f"a_{i}" for i in range(12)],
            cameras={"observation.images.head": [128, 128, 3]},
        )
        generic_config = {
            "type": "xvla",
            "empty_cameras": 0,
            "input_features": {
                "observation.state": {"shape": [12], "type": "STATE"},
                "observation.images.head": {"shape": [3, 128, 128], "type": "VISUAL"},
            },
            "output_features": {"action": {"shape": [12], "type": "ACTION"}},
        }
        validate_features(generic_config, generic_contract)


class XVLAProcessorValidationTests(unittest.TestCase):
    def test_identity_normalization_passes_without_state_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dir_path = Path(temp_dir)
            preprocessor = {
                "steps": [
                    {
                        "registry_name": "normalizer_processor",
                        "config": {
                            "features": {
                                "observation.state": {"type": "STATE", "shape": [9]},
                                "action": {"type": "ACTION", "shape": [20]},
                            },
                            "norm_map": {
                                "STATE": "IDENTITY",
                                "ACTION": "IDENTITY",
                            },
                        },
                    }
                ]
            }
            postprocessor = {
                "steps": [
                    {
                        "registry_name": "unnormalizer_processor",
                        "config": {
                            "features": {"action": {"type": "ACTION", "shape": [20]}},
                            "norm_map": {
                                "VISUAL": "MEAN_STD",
                                "ACTION": "IDENTITY",
                            },
                        },
                    }
                ]
            }
            (dir_path / "policy_preprocessor.json").write_text(json.dumps(preprocessor))
            (dir_path / "policy_postprocessor.json").write_text(json.dumps(postprocessor))

            _validate_processors(dir_path)

    def test_missing_state_file_when_normalization_required_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dir_path = Path(temp_dir)
            preprocessor = {
                "steps": [
                    {
                        "registry_name": "normalizer_processor",
                        "config": {
                            "features": {
                                "observation.state": {"type": "STATE", "shape": [9]}
                            },
                            "norm_map": {"STATE": "MEAN_STD"},
                        },
                    }
                ]
            }
            (dir_path / "policy_preprocessor.json").write_text(json.dumps(preprocessor))
            (dir_path / "policy_postprocessor.json").write_text(
                json.dumps({"steps": [{"registry_name": "unnormalizer_processor"}]})
            )
            with self.assertRaises(WorkflowError) as ctx:
                _validate_processors(dir_path)
            self.assertEqual(ctx.exception.code, "invalid_checkpoint")


class XVLAWeightLoadingTests(unittest.TestCase):
    def _write_minimal_xvla_checkpoint(self, directory: Path) -> None:
        (directory / "config.json").write_text(
            json.dumps(
                {
                    "type": "xvla",
                    "empty_cameras": 0,
                    "input_features": {
                        "observation.state": {"shape": [8], "type": "STATE"},
                        "observation.images.image": {
                            "shape": [3, 256, 256],
                            "type": "VISUAL",
                        },
                    },
                    "output_features": {"action": {"shape": [7], "type": "ACTION"}},
                }
            )
        )
        (directory / "policy_preprocessor.json").write_text(
            json.dumps(
                {
                    "steps": [
                        {
                            "registry_name": "normalizer_processor",
                            "config": {
                                "features": {
                                    "observation.state": {"type": "STATE", "shape": [8]},
                                    "action": {"type": "ACTION", "shape": [7]},
                                },
                                "norm_map": {
                                    "STATE": "IDENTITY",
                                    "ACTION": "IDENTITY",
                                },
                            },
                        }
                    ]
                }
            )
        )
        (directory / "policy_postprocessor.json").write_text(
            json.dumps(
                {
                    "steps": [
                        {
                            "registry_name": "unnormalizer_processor",
                            "config": {
                                "features": {"action": {"type": "ACTION", "shape": [7]}},
                                "norm_map": {"ACTION": "IDENTITY"},
                            },
                        }
                    ]
                }
            )
        )
        save_file({"head.weight": torch.randn(4, 4)}, str(directory / "model.safetensors"))

    def test_lerobot_policy_loads_xvla_via_from_pretrained_strict_offline(self):
        contract = SimpleNamespace(
            language_required=True,
            state_names=[f"s_{i}" for i in range(8)],
            action_names=[f"a_{i}" for i in range(7)],
            cameras={"observation.images.image": [256, 256, 3]},
            model_dump=lambda mode="json": {},
        )
        fake_cfg = SimpleNamespace(
            chunk_size=10,
            n_action_steps=5,
            max_action_dim=7,
            input_features={},
            output_features={},
        )
        fake_model = Mock()
        fake_model.to.return_value = fake_model
        fake_model.eval.return_value = fake_model
        fake_model.parameters.return_value = iter([torch.zeros(1)])
        from_pretrained = Mock(return_value=fake_model)

        def _fake_require(mod, _extra):
            mapping = {
                "torch": torch,
                "lerobot.policies.xvla.configuration_xvla": SimpleNamespace(
                    XVLAConfig=SimpleNamespace(from_pretrained=lambda *_a, **_kw: fake_cfg)
                ),
                "lerobot.policies.factory": SimpleNamespace(
                    make_pre_post_processors=lambda *_a, **_kw: (Mock(), Mock())
                ),
                "lerobot.policies.xvla.modeling_xvla": SimpleNamespace(
                    XVLAPolicy=SimpleNamespace(from_pretrained=from_pretrained)
                ),
                "lerobot.policies.xvla.processor_xvla": SimpleNamespace(
                    make_xvla_libero_pre_post_processors=lambda: (Mock(), Mock())
                ),
            }
            return mapping[mod]

        with tempfile.TemporaryDirectory() as temp_dir:
            ckpt_dir = Path(temp_dir)
            self._write_minimal_xvla_checkpoint(ckpt_dir)
            with (
                patch("unisis.workflows.policies.lerobot.require", side_effect=_fake_require),
                patch("unisis.workflows.policies.lerobot.validate_contract"),
                patch("unisis.workflows.policies.lerobot.validate_features"),
                patch("unisis.workflows.policies.lerobot.resolve_device", return_value="cpu"),
            ):
                policy = LeRobotPolicy(
                    path=str(ckpt_dir),
                    revision=None,
                    device="cpu",
                    execution_horizon=None,
                    contract=contract,
                    task_contract=contract,
                    local_files_only=True,
                    options={},
                )

        from_pretrained.assert_called_once_with(
            str(ckpt_dir.resolve()),
            config=fake_cfg,
            local_files_only=True,
            strict=True,
        )
        self.assertIs(policy.model, fake_model)

    def test_lerobot_policy_wraps_xvla_from_pretrained_error(self):
        contract = SimpleNamespace(
            language_required=True,
            state_names=[f"s_{i}" for i in range(8)],
            action_names=[f"a_{i}" for i in range(7)],
            cameras={"observation.images.image": [256, 256, 3]},
            model_dump=lambda mode="json": {},
        )
        fake_cfg = SimpleNamespace(
            chunk_size=10,
            n_action_steps=5,
            max_action_dim=7,
            input_features={},
            output_features={},
        )

        from_pretrained = Mock(side_effect=RuntimeError("missing keys"))

        def _fake_require(mod, _extra):
            mapping = {
                "torch": torch,
                "lerobot.policies.xvla.configuration_xvla": SimpleNamespace(
                    XVLAConfig=SimpleNamespace(from_pretrained=lambda *_a, **_kw: fake_cfg)
                ),
                "lerobot.policies.factory": SimpleNamespace(
                    make_pre_post_processors=lambda *_a, **_kw: (Mock(), Mock())
                ),
                "lerobot.policies.xvla.modeling_xvla": SimpleNamespace(
                    XVLAPolicy=SimpleNamespace(from_pretrained=from_pretrained)
                ),
                "lerobot.policies.xvla.processor_xvla": SimpleNamespace(
                    make_xvla_libero_pre_post_processors=lambda: (Mock(), Mock())
                ),
            }
            return mapping[mod]

        with tempfile.TemporaryDirectory() as temp_dir:
            ckpt_dir = Path(temp_dir)
            self._write_minimal_xvla_checkpoint(ckpt_dir)
            with (
                patch("unisis.workflows.policies.lerobot.require", side_effect=_fake_require),
                patch("unisis.workflows.policies.lerobot.validate_contract"),
                patch("unisis.workflows.policies.lerobot.validate_features"),
                patch("unisis.workflows.policies.lerobot.resolve_device", return_value="cpu"),
                self.assertRaises(WorkflowError) as ctx,
            ):
                LeRobotPolicy(
                    path=str(ckpt_dir),
                    revision=None,
                    device="cpu",
                    execution_horizon=None,
                    contract=contract,
                    task_contract=contract,
                    local_files_only=True,
                    options={},
                )
        from_pretrained.assert_called_once()
        self.assertEqual(ctx.exception.code, "invalid_checkpoint")
        self.assertIn("XVLA weight loading failed", str(ctx.exception))

    @unittest.skipUnless(
        importlib.util.find_spec("lerobot") is not None,
        "requires lerobot",
    )
    def test_upstream_xvla_from_pretrained_restores_tied_embeddings_offline(self):
        from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

        class _MiniXVLA(XVLAPolicy):
            def __init__(self, config, **kwargs):
                torch.nn.Module.__init__(self)
                self.model = torch.nn.Module()
                self.model.vlm = torch.nn.Module()
                self.model.vlm.language_model = torch.nn.Module()
                self.model.vlm.language_model.shared = torch.nn.Embedding(10, 8)
                self.model.vlm.language_model.encoder = torch.nn.Module()
                self.model.vlm.language_model.encoder.embed_tokens = torch.nn.Embedding(10, 8)
                self.model._apply_dtype = Mock()
                self.head = torch.nn.Linear(8, 4)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            blob_path = root / "blob.safetensors"
            snap_dir = root / "snapshot"
            snap_dir.mkdir()
            weight_path = snap_dir / "model.safetensors"
            shared_w = torch.randn(10, 8)
            save_file(
                {
                    # Vendored Florence-2 layout key (remapped to language_model.shared.weight
                    # and restored to tied encoder.embed_tokens.weight by upstream from_pretrained).
                    "model.vlm.language_model.model.shared.weight": shared_w,
                    "head.weight": torch.randn(4, 8),
                    "head.bias": torch.randn(4),
                },
                str(blob_path),
            )
            weight_path.symlink_to(blob_path)
            cfg = SimpleNamespace(device="cpu")
            with patch(
                "huggingface_hub.hf_hub_download",
                side_effect=AssertionError("must not contact Hugging Face Hub"),
            ):
                loaded = _MiniXVLA.from_pretrained(
                    str(weight_path.parent), config=cfg, local_files_only=True, strict=True
                )

            torch.testing.assert_close(
                loaded.model.vlm.language_model.shared.weight, shared_w
            )
            torch.testing.assert_close(
                loaded.model.vlm.language_model.shared.weight,
                loaded.model.vlm.language_model.encoder.embed_tokens.weight,
            )
            loaded.model._apply_dtype.assert_called_once()

            save_file({"head.weight": torch.randn(4, 8)}, str(blob_path))
            with self.assertRaises(RuntimeError):
                _MiniXVLA.from_pretrained(
                    str(weight_path.parent), config=cfg, local_files_only=True, strict=True
                )


class XVLAPolicyExecutionTests(unittest.TestCase):
    def test_execution_with_libero_pre_post_processors(self):
        policy = LeRobotPolicy.__new__(LeRobotPolicy)
        policy.torch = torch
        policy.contract = SimpleNamespace(
            state_names=[f"s_{i}" for i in range(8)],
            action_names=[f"a_{i}" for i in range(7)],
            cameras={"observation.images.image": [256, 256, 3]},
        )
        policy.env_pre = Mock(
            side_effect=lambda batch: {
                **batch,
                "observation.state": torch.zeros(1, 9),
                "domain_id": torch.tensor([0]),
            }
        )
        policy.pre = Mock(side_effect=lambda batch: batch)
        policy.model = SimpleNamespace(
            select_action=Mock(return_value=torch.ones(1, 20)),
            reset=Mock(),
        )
        policy.post = Mock(side_effect=lambda action: action)
        policy.env_post = Mock(
            side_effect=lambda batch: {"action": torch.full((1, 7), 0.5)}
        )
        policy._noise = None

        obs = {
            "observation.state": np.zeros(8, dtype=np.float32),
            "observation.images.image": np.zeros((256, 256, 3), dtype=np.uint8),
            "task": "pick up the black bowl",
        }

        action = policy.act(obs)
        self.assertEqual(action.shape, (7,))
        np.testing.assert_allclose(action, 0.5)

        policy.env_pre.assert_called_once()
        policy.pre.assert_called_once()
        policy.model.select_action.assert_called_once()
        policy.post.assert_called_once()
        policy.env_post.assert_called_once()

    def test_reset_calls_all_components(self):
        policy = LeRobotPolicy.__new__(LeRobotPolicy)
        policy.torch = torch
        policy.model = SimpleNamespace(reset=Mock())
        policy.pre = SimpleNamespace(reset=Mock())
        policy.post = SimpleNamespace(reset=Mock())
        policy.env_pre = SimpleNamespace(reset=Mock())
        policy.env_post = SimpleNamespace(reset=Mock())
        policy._noise = SimpleNamespace(reset=Mock())

        policy.reset(seed=42)

        policy.model.reset.assert_called_once()
        policy.pre.reset.assert_called_once()
        policy.post.reset.assert_called_once()
        policy.env_pre.reset.assert_called_once()
        policy.env_post.reset.assert_called_once()
        policy._noise.reset.assert_called_once_with(42)


class XVLATokenizerValidationTests(unittest.TestCase):
    def test_rejects_unpinned_tokenizer(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dir_path = Path(temp_dir)
            preprocessor = {
                "steps": [
                    {
                        "registry_name": "tokenizer_processor",
                        "config": {"tokenizer_name": "facebook/bart-large"},
                    }
                ]
            }
            (dir_path / "policy_preprocessor.json").write_text(json.dumps(preprocessor))

            with self.assertRaises(WorkflowError) as ctx:
                _xvla_tokenizer(dir_path, {"repo_id": "facebook/bart-large", "revision": "main"}, False)
            self.assertEqual(ctx.exception.code, "unpinned_tokenizer")


if __name__ == "__main__":
    unittest.main()
