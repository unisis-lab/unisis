"""LLM profiles resolve field by field without inventing or exposing credentials."""

import io
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import yaml

from unisis.synthesis.agent import llm_smoke
from unisis.utils.llm_config import LLMConfig, LLMConfigError


class LLMConfigTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "ai.yaml"
        self.path.write_text("{}")
        env = patch.dict(os.environ, {"UNISIS_AI_CONFIG": str(self.path)}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def config_file(self, document):
        self.path.write_text(yaml.safe_dump(document))

    def test_four_positional_constructor_and_ai_fields(self):
        self.config_file(
            {"ai": {"api_key": "ai-key", "model": "ai-model", "timeout_s": 45}}
        )
        cfg = LLMConfig.from_env()
        self.assertEqual(
            cfg,
            LLMConfig("ai-key", "https://api.openai.com/v1", "ai-model", 45),
        )
        self.assertIsNone(cfg.extra_body)
        self.assertIsNone(cfg.max_tokens)
        self.assertIsNone(cfg.max_retries)

    def test_partial_environment_overrides_every_configured_field(self):
        self.config_file(
            {
                "ai": {
                    "api_key": "file-key",
                    "base_url": "http://127.0.0.1:1234/v1",
                    "model": "file-model",
                    "timeout_s": 35,
                    "max_tokens": 128,
                    "max_retries": 3,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
                }
            }
        )
        cases = (
            ("UNISIS_LLM_API_KEY", "environment-key", "api_key", "environment-key"),
            (
                "UNISIS_LLM_BASE_URL",
                "http://127.0.0.1:5678/v1",
                "base_url",
                "http://127.0.0.1:5678/v1",
            ),
            ("UNISIS_LLM_MODEL", "environment-model", "model", "environment-model"),
            ("UNISIS_LLM_TIMEOUT_S", "4.5", "timeout_s", 4.5),
            ("UNISIS_LLM_MAX_TOKENS", "64", "max_tokens", 64),
            ("UNISIS_LLM_MAX_RETRIES", "0", "max_retries", 0),
            (
                "UNISIS_LLM_EXTRA_BODY",
                '{"chat_template_kwargs":{"enable_thinking":false}}',
                "extra_body",
                {"chat_template_kwargs": {"enable_thinking": False}},
            ),
        )
        for variable, value, attribute, expected in cases:
            with (
                self.subTest(field=attribute),
                patch.dict(os.environ, {variable: value}),
            ):
                config = LLMConfig.from_env()
                self.assertEqual(getattr(config, attribute), expected)
                if attribute != "api_key":
                    self.assertEqual(config.api_key, "file-key")
                if attribute != "model":
                    self.assertEqual(config.model, "file-model")

    def test_profile_precedence_inheritance_and_environment_override(self):
        self.config_file(
            {
                "ai": {
                    "api_key": "EMPTY",
                    "timeout_s": 30,
                    "profile": "first",
                    "max_tokens": 99,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                    "profiles": {
                        "first": {
                            "base_url": "http://127.0.0.1:1234/v1",
                            "model": "first-model",
                        },
                        "second": {
                            "base_url": "http://127.0.0.1:5678/v1",
                            "model": "second-model",
                            "max_tokens": None,
                        },
                    },
                }
            }
        )
        self.assertEqual(LLMConfig.from_env().model, "first-model")
        with patch.dict(
            os.environ, {"UNISIS_LLM_PROFILE": "second", "UNISIS_LLM_TIMEOUT_S": "5"}
        ):
            selected = LLMConfig.from_env()
            self.assertEqual(selected.model, "second-model")
            self.assertEqual(selected.api_key, "EMPTY")
            self.assertIsNone(selected.max_tokens)
            self.assertEqual(selected.timeout_s, 5)
            self.assertEqual(
                selected.extra_body,
                {"chat_template_kwargs": {"enable_thinking": False}},
            )
            explicit = LLMConfig.from_env(profile="first")
            self.assertEqual(explicit.model, "first-model")
            self.assertEqual(explicit.max_tokens, 99)
            self.assertEqual(explicit.timeout_s, 5)
        with patch.dict(os.environ, {"UNISIS_LLM_EXTRA_BODY": "null"}):
            self.assertIsNone(LLMConfig.from_env().extra_body)

    def test_missing_empty_and_unresolved_keys_never_fall_back_or_invent_a_key(self):
        with self.assertRaisesRegex(LLMConfigError, "explicit placeholder"):
            LLMConfig.from_env()
        self.config_file({"ai": {"api_key": "file-key"}})
        with (
            patch.dict(os.environ, {"UNISIS_LLM_API_KEY": " "}),
            self.assertRaisesRegex(LLMConfigError, "cannot be empty"),
        ):
            LLMConfig.from_env()
        self.config_file({"ai": {"api_key": "${TEST_SERVICE_KEY}"}})
        with self.assertRaisesRegex(LLMConfigError, "unset environment"):
            LLMConfig.from_env()
        with patch.dict(os.environ, {"TEST_SERVICE_KEY": "expanded-dummy-key"}):
            self.assertEqual(LLMConfig.from_env().api_key, "expanded-dummy-key")
        with patch.dict(os.environ, {"UNISIS_LLM_API_KEY": "EMPTY"}):
            # A valid direct override does not evaluate a replaced file secret.
            self.assertEqual(LLMConfig.from_env().api_key, "EMPTY")

    def test_numeric_bounds_json_shape_and_reserved_request_fields_are_explicit(self):
        valid = LLMConfig("dummy", "http://127.0.0.1/v1", "model", 3)
        for field, values in (
            (
                "timeout_s",
                (0, -1, float("nan"), float("inf"), True, "sensitive-invalid-value"),
            ),
            ("max_tokens", (0, -1, 1.5, True, "")),
            ("max_retries", (-1, 1.5, True, "")),
            (
                "extra_body",
                ([], "text", {1: "value"}, {"x": float("nan")}, {"messages": []}),
            ),
        ):
            for value in values:
                with (
                    self.subTest(field=field),
                    self.assertRaises(LLMConfigError) as caught,
                ):
                    replace(valid, **{field: value})
                self.assertNotIn("sensitive-invalid-value", str(caught.exception))
        self.assertEqual(replace(valid, max_tokens=1, max_retries=0).max_retries, 0)

    def test_malformed_files_profiles_and_environment_json_do_not_echo_secrets(self):
        for document in (
            [],
            {"ai": []},
            {"ai": {"profiles": []}},
            {"ai": {"profile": "missing"}},
            {"ai": {"profile": "x", "profiles": {"x": []}}},
            {"ai": {"profile": "x", "profiles": {"x": {"max_token": 5}}}},
        ):
            self.config_file(document)
            with (
                self.subTest(document_type=type(document).__name__),
                self.assertRaises(LLMConfigError),
            ):
                LLMConfig.from_env()
        self.path.write_text("ai:\n  api_key: [super-private-fixture-key")
        with self.assertRaises(LLMConfigError) as caught:
            LLMConfig.from_env()
        self.assertNotIn("super-private-fixture-key", str(caught.exception))
        self.config_file({"ai": {"api_key": "EMPTY"}})
        with patch.dict(
            os.environ, {"UNISIS_LLM_EXTRA_BODY": "super-private-fixture-key"}
        ):
            with self.assertRaises(LLMConfigError) as caught:
                LLMConfig.from_env()
            self.assertNotIn("super-private-fixture-key", str(caught.exception))
        with patch.dict(
            os.environ, {"UNISIS_AI_CONFIG": str(self.path.with_name("missing.yaml"))}
        ):
            with self.assertRaisesRegex(LLMConfigError, "existing file"):
                LLMConfig.from_env()

    def test_repr_and_smoke_model_override_preserve_options_without_logging_secrets(
        self,
    ):
        self.config_file(
            {
                "ai": {
                    "profiles": {
                        "local": {
                            "api_key": "private-fixture-key",
                            "model": "base-model",
                            "timeout_s": 7,
                            "extra_body": {"private_extension": "private-body-value"},
                            "max_tokens": 32,
                            "max_retries": 0,
                        }
                    }
                }
            }
        )
        selected = LLMConfig.from_env(profile="local")
        self.assertNotIn("private-fixture-key", repr(selected))
        self.assertNotIn("private-body-value", repr(selected))
        with patch.object(llm_smoke, "chat_completion_text", return_value="OK") as chat:
            self.assertEqual(
                llm_smoke.run_smoke(profile="local", model="overridden"), "OK"
            )
        passed = chat.call_args.kwargs["config"]
        self.assertEqual(passed, replace(selected, model="overridden"))
        output, errors = io.StringIO(), io.StringIO()
        with (
            patch.object(
                llm_smoke,
                "chat_completion_text",
                side_effect=RuntimeError("private-fixture-key private-body-value"),
            ),
            patch("sys.stdout", output),
            patch("sys.stderr", errors),
        ):
            self.assertEqual(llm_smoke.main(["--profile", "local"]), 1)
        self.assertIn("RuntimeError", errors.getvalue())
        self.assertNotIn("private-fixture-key", output.getvalue() + errors.getvalue())
        self.assertNotIn("private-body-value", output.getvalue() + errors.getvalue())


if __name__ == "__main__":
    unittest.main()
