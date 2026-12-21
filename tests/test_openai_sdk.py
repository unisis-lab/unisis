"""Exercise the installed OpenAI SDK over loopback HTTP, with no real credentials."""

import base64
import json
import os
import tempfile
import threading
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from openai import BadRequestError, InternalServerError

from unisis.synthesis.agent import llm_smoke
from unisis.synthesis.agent.vision import observer
from unisis.synthesis.agent.vision.types import VisionCaptureItem, VisionCaptureManifest
from unisis.utils import llm_client
from unisis.utils.llm_config import LLMConfig

MODEL = "test-model"
USAGE = {
    "prompt_tokens": 5,
    "completion_tokens": 2,
    "total_tokens": 7,
    "prompt_tokens_details": {"cached_tokens": 3},
}


def completion(text="answer"):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": USAGE,
    }


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body, self.headers["Authorization"]))
        status, content_type, payload = self.server.reply
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


class OpenAISDKTests(unittest.TestCase):
    def setUp(self):
        # Every client gets an explicit dummy key and loopback URL. No config
        # loader or credential environment variable is used by these tests.
        env = patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.requests = []
        self.reply(completion())
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.config = LLMConfig("offline-test-key", self.base_url, MODEL, timeout_s=3)

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)

    def reply(self, payload, status=200):
        self.server.reply = (status, "application/json", json.dumps(payload).encode())

    def request(self, index=-1, path="/v1/chat/completions"):
        actual_path, body, authorization = self.server.requests[index]
        self.assertEqual(actual_path, path)
        self.assertEqual(authorization, "Bearer offline-test-key")
        self.assertEqual(body["model"], MODEL)
        return body

    def vision_config(self):
        return observer.VisionLLMConfig(
            "offline-test-key", self.base_url, MODEL, timeout_s=3
        )

    def test_chat_preserves_history_and_token_usage(self):
        self.reply(completion("  answer  "))
        usages = []
        result = llm_client.chat_completion_raw(
            config=self.config,
            system="system",
            user="question",
            history=[{"role": "assistant", "content": "earlier"}],
            on_usage=usages.append,
        )
        self.assertEqual(result, "answer")
        self.assertEqual(usages, [USAGE])
        self.assertNotIn("max_tokens", self.request())
        self.assertNotIn("max_retries", self.request())
        self.assertEqual(
            self.request()["messages"],
            [
                {"role": "system", "content": "system"},
                {"role": "assistant", "content": "earlier"},
                {"role": "user", "content": "question"},
            ],
        )

    def test_text_and_json_helpers_use_real_chat_responses(self):
        config = replace(
            self.config,
            max_tokens=27,
            max_retries=0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        self.assertEqual(
            llm_client.chat_completion_text(
                config=config,
                messages=[{"role": "user", "content": "question"}],
            ),
            "answer",
        )
        self.reply(completion('```json\n{"ok":true}\n```'))
        self.assertEqual(
            llm_client.chat_completion_json(
                config=config,
                system="json",
                user="question",
            ),
            {"ok": True},
        )
        self.assertEqual(len(self.server.requests), 2)
        for index in range(2):
            body = self.request(index)
            self.assertEqual(body["max_tokens"], 27)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
            self.assertNotIn(
                "extra_body", body
            )  # SDK merges extension fields at the JSON root.
            self.assertNotIn("max_retries", body)

    def test_profile_environment_and_smoke_override_reach_the_http_request(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ai.yaml"
            path.write_text(
                json.dumps(
                    {
                        "ai": {
                            "api_key": "offline-test-key",
                            "profile": "unused",
                            "profiles": {
                                "unused": {
                                    "base_url": "http://127.0.0.1:1/v1",
                                    "model": "unused",
                                },
                                "selected": {
                                    "base_url": self.base_url,
                                    "model": "profile-model",
                                    "timeout_s": 3,
                                    "max_tokens": 40,
                                    "max_retries": 0,
                                    "extra_body": {
                                        "chat_template_kwargs": {
                                            "enable_thinking": False
                                        }
                                    },
                                },
                            },
                        }
                    }
                )
            )
            with patch.dict(
                os.environ,
                {
                    "UNISIS_AI_CONFIG": str(path),
                    "UNISIS_LLM_PROFILE": "selected",
                    "UNISIS_LLM_MAX_TOKENS": "19",
                },
            ):
                self.assertEqual(llm_smoke.run_smoke(model=MODEL), "answer")
        body = self.request()
        self.assertEqual(body["max_tokens"], 19)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["temperature"], 0.0)
        self.assertNotIn("max_retries", body)

    def test_configured_retries_control_real_http_attempts(self):
        self.reply(
            {"error": {"message": "temporary loopback error", "type": "server_error"}},
            status=500,
        )
        for retries in (0, 1):
            with self.subTest(max_retries=retries):
                before = len(self.server.requests)
                with self.assertRaises(InternalServerError):
                    llm_client.chat_completion_text(
                        config=replace(self.config, max_retries=retries),
                        messages=[{"role": "user", "content": "question"}],
                    )
                self.assertEqual(len(self.server.requests) - before, retries + 1)

    def test_stream_consumes_usage_only_event_and_delivers_tokens_on_caller(self):
        def chunk(delta, choices=True, usage=None):
            return {
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": MODEL,
                "choices": [
                    {"index": 0, "delta": {"content": delta}, "finish_reason": None}
                ]
                if choices
                else [],
                "usage": usage,
            }

        payload = (
            b"".join(
                b"data: " + json.dumps(event).encode() + b"\n\n"
                for event in [
                    chunk("hel"),
                    chunk("lo"),
                    chunk("", choices=False, usage=USAGE),
                ]
            )
            + b"data: [DONE]\n\n"
        )
        self.server.reply = (200, "text/event-stream", payload)
        tokens, usages, threads = [], [], []
        caller = threading.get_ident()

        def on_token(token):
            tokens.append(token)
            threads.append(threading.get_ident())

        result = llm_client.chat_completion_raw(
            config=replace(
                self.config,
                max_tokens=21,
                max_retries=0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            ),
            system="system",
            user="question",
            on_token=on_token,
            on_usage=usages.append,
            ui_pump=lambda: None,
        )
        self.assertEqual(result, "hello")
        self.assertEqual(tokens, ["hel", "lo"])
        self.assertEqual(threads, [caller, caller])
        self.assertEqual(usages, [USAGE])
        body = self.request()
        self.assertIs(body["stream"], True)
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertEqual(body["max_tokens"], 21)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_vision_sends_image_data_and_records_usage(self):
        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0U0AAAAASUVORK5CYII="
        )
        self.reply(completion('{"visible":true}'))
        recorder = Mock()
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "front.png"
            image.write_bytes(png)
            manifest = VisionCaptureManifest(
                "test",
                "after",
                directory,
                captures=[
                    VisionCaptureItem("front", "fixed", image_path=str(image), ok=True),
                    VisionCaptureItem(
                        "failed", "fixed", image_path="missing.png", ok=False
                    ),
                ],
            )
            result = observer._request_vision_json(
                manifest,
                cfg=self.vision_config(),
                prompt="inspect",
                transcript_recorder=recorder,
            )
        self.assertTrue(result["ok"])
        self.assertEqual(result["used_views"], ["front"])
        self.assertEqual(result["observation"], {"visible": True})
        content = self.request()["messages"][0]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "inspect"})
        image_url = content[2]["image_url"]["url"]
        self.assertTrue(image_url.startswith("data:image/png;base64,"))
        self.assertEqual(base64.b64decode(image_url.split(",", 1)[1]), png)
        self.assertEqual(recorder.record_turn.call_args.kwargs["usage"], USAGE)

    def test_http_errors_propagate_through_workers_and_do_not_enter_history(self):
        self.reply(
            {
                "error": {
                    "message": "invalid test request",
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "bad_model",
                }
            },
            status=400,
        )
        calls = [
            lambda: llm_client.chat_completion_raw(
                config=self.config,
                system="system",
                user="question",
                ui_pump=lambda: None,
            ),
            lambda: observer._create_chat_completion(
                self.vision_config(),
                [{"type": "text", "text": "inspect"}],
                ui_pump=lambda: None,
            ),
        ]
        for index, call in enumerate(calls):
            with (
                self.subTest(caller=index),
                self.assertRaises(BadRequestError) as error,
            ):
                call()
            self.assertEqual(error.exception.status_code, 400)
            self.assertEqual(error.exception.code, "bad_model")
        self.assertEqual(len(self.server.requests), 2)


if __name__ == "__main__":
    unittest.main()
