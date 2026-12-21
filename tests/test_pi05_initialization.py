"""Verify no-init loading with tiny, real PI05 transformer components on CPU."""

import importlib.util
import unittest


@unittest.skipUnless(
    all(
        importlib.util.find_spec(name) for name in ("torch", "lerobot", "transformers")
    ),
    "requires PI05 dependencies; run in profiles/pi05",
)
class PI05InitializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from lerobot.policies.pi05.modeling_pi05 import PaliGemmaWithExpertModel
        from lerobot.policies.pi_gemma import (
            PaliGemmaForConditionalGenerationWithPiGemma,
            PiGemmaForCausalLM,
        )
        from transformers import GemmaConfig, PaliGemmaConfig, SiglipVisionConfig
        from transformers.initialization import no_init_weights
        from transformers.modeling_utils import PreTrainedModel

        cls.torch = torch
        cls.gemma_class = PiGemmaForCausalLM
        cls.paligemma_class = PaliGemmaForConditionalGenerationWithPiGemma
        cls.gemma_config = GemmaConfig
        cls.paligemma_config = PaliGemmaConfig
        cls.vision_config = SiglipVisionConfig
        cls.no_init_weights = staticmethod(no_init_weights)
        cls.cast_pi05_params = staticmethod(
            PaliGemmaWithExpertModel.to_bfloat16_for_selected_params
        )
        cls.pretrained_model = PreTrainedModel

    def gemma(self):
        return self.gemma_config(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            use_adarms=True,
            adarms_cond_dim=8,
        )

    def paligemma(self):
        text = self.gemma()
        text.use_adarms = False
        text.adarms_cond_dim = None
        vision = self.vision_config(
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=14,
            patch_size=14,
        )
        return self.paligemma_config(
            vision_config=vision.to_dict(),
            text_config=text.to_dict(),
            projection_dim=8,
            image_token_index=16,
        )

    @staticmethod
    def aliases(model):
        groups = {}
        for name, parameter in model.named_parameters(remove_duplicate=False):
            groups.setdefault(id(parameter), []).append(name)
        return sorted(sorted(names) for names in groups.values() if len(names) > 1)

    def assert_buffers_equal(self, expected, actual):
        expected_buffers = dict(expected.named_buffers())
        actual_buffers = dict(actual.named_buffers())
        self.assertEqual(expected_buffers.keys(), actual_buffers.keys())
        self.assertTrue(expected_buffers)
        # These include nonpersistent RoPE, embedding-scale and position buffers:
        # strict load_state_dict cannot repair them if initialization loses them.
        self.assertTrue(set(expected_buffers) - set(expected.state_dict()))
        for name, value in expected_buffers.items():
            self.assertFalse(actual_buffers[name].is_meta, name)
            self.torch.testing.assert_close(
                actual_buffers[name], value, rtol=0, atol=0, msg=name
            )

    def test_official_components_preserve_buffers_aliases_and_loaded_weights(self):
        torch = self.torch
        # Keep this test's initialization from advancing another test's RNG.
        with torch.random.fork_rng(devices=[]):
            for model_class, config in (
                (self.gemma_class, self.gemma),
                (self.paligemma_class, self.paligemma),
            ):
                with self.subTest(model=model_class.__name__):
                    regular = model_class(config())
                    with self.no_init_weights():
                        uninitialized = model_class(config())
                    self.assertLess(
                        sum(parameter.numel() for parameter in regular.parameters()),
                        10_000,
                    )
                    self.assertEqual(self.aliases(regular), self.aliases(uninitialized))
                    self.assert_buffers_equal(regular, uninitialized)

                    # Exercise the actual PI05 mixed-precision conversion helper,
                    # including its float32 vision/norm parameters.
                    for model in (regular, uninitialized):
                        self.cast_pi05_params(model, torch.bfloat16)
                    expected = regular.state_dict()
                    self.assertEqual(
                        {tensor.dtype for tensor in expected.values()},
                        {torch.float32, torch.bfloat16},
                    )
                    uninitialized.load_state_dict(expected, strict=True)
                    actual = uninitialized.state_dict()
                    self.assertEqual(expected.keys(), actual.keys())
                    for name, value in expected.items():
                        torch.testing.assert_close(
                            actual[name], value, rtol=0, atol=0, msg=name
                        )
                    self.assertEqual(self.aliases(regular), self.aliases(uninitialized))
                    self.assert_buffers_equal(regular, uninitialized)

                    incomplete = dict(expected)
                    incomplete.pop(next(iter(incomplete)))
                    with self.assertRaisesRegex(RuntimeError, "Missing key"):
                        uninitialized.load_state_dict(incomplete, strict=True)

    def test_context_restores_global_initializers_on_normal_and_exception_exit(self):
        for fail in (False, True):
            with self.subTest(exception=fail):
                original_model_init = self.pretrained_model.init_weights
                original_normal = self.torch.nn.init.normal_
                original_uniform = self.torch.nn.init.kaiming_uniform_
                try:
                    with self.no_init_weights():
                        self.assertIsNot(
                            self.pretrained_model.init_weights, original_model_init
                        )
                        self.assertIsNot(self.torch.nn.init.normal_, original_normal)
                        if fail:
                            raise RuntimeError("constructor failed")
                except RuntimeError as exc:
                    self.assertTrue(fail)
                    self.assertEqual(str(exc), "constructor failed")
                finally:
                    self.assertIs(
                        self.pretrained_model.init_weights, original_model_init
                    )
                    self.assertIs(self.torch.nn.init.normal_, original_normal)
                    self.assertIs(self.torch.nn.init.kaiming_uniform_, original_uniform)


if __name__ == "__main__":
    unittest.main()
