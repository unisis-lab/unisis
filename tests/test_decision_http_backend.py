"""System One wire protocol and fail-closed action decoding over loopback HTTP."""

import copy
import json
import os
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from examples.teleop.agentic.ai.decision_http_backend import (
    DecisionHTTPBackend,
    DecisionHTTPConfig,
)
from unisis.teleop.contracts import DecisionRequest, SceneObservation


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.requests.append(
            (
                self.path,
                json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                self.headers.get("Authorization"),
            )
        )
        self.server.request_started.set()
        self.server.response_release.wait()
        time.sleep(self.server.delay)
        payload = json.dumps(self.server.answer).encode()
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *_args):
        pass


class DecisionHTTPTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.requests = []
        self.server.request_started = threading.Event()
        self.server.response_release = threading.Event()
        self.server.response_release.set()
        self.server.delay = 0
        self.server.status = 200
        self.server.answer = {
            "model": "typed-model",
            "answers": {
                "next_action": {
                    "type": "choice",
                    "choice": "up",
                    "probabilities": {"up": 0.9, "hold": 0.1},
                    "confidence": 0.8,
                }
            },
        }
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)
        self.endpoint = f"http://127.0.0.1:{self.server.server_port}/v1/systemone"
        self.config = DecisionHTTPConfig(self.endpoint, "test-secret", 2, "typed-model")
        self.request = DecisionRequest(
            "Raise the TCP",
            SceneObservation((0, 0, 0.3), (1, 0, 0, 0), (0, 0, 0.197), 0.08, ()),
            {"up": "Translate 5 mm along world +Z", "hold": "Keep targets"},
        )

    def close_server(self):
        self.server.response_release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)

    def test_wire_contract_and_probabilities_are_preserved(self):
        backend = DecisionHTTPBackend(self.config)
        result = backend.decide(self.request)
        self.assertEqual(result.action_id, "up")
        self.assertEqual(result.probabilities, {"up": 0.9, "hold": 0.1})
        self.assertEqual(result.confidence, 0.8)
        path, body, auth = self.server.requests[-1]
        self.assertEqual(path, "/v1/systemone")
        self.assertEqual(auth, "Bearer test-secret")
        self.assertEqual(set(body), {"model", "state", "questions"})
        self.assertEqual(
            body["questions"]["next_action"]["criteria"], self.request.actions
        )
        self.assertEqual(body["state"]["observation"]["tcp_position"], [0, 0, 0.197])
        self.assertEqual(backend.metadata()["model"], "typed-model")
        self.assertNotIn(
            "test-secret", repr(self.config) + json.dumps(backend.metadata())
        )

    def test_invalid_actions_scores_and_model_identity_are_rejected(self):
        valid = copy.deepcopy(self.server.answer)
        mutations = [
            {"choice": "not_allowed"},
            {"probabilities": {"up": 0.9}},
            {"probabilities": {"up": 0.9, "hold": 0.2}},
            {"probabilities": {"up": float("nan"), "hold": 0.1}},
            {"probabilities": {"up": True, "hold": 0.0}},
            {"probabilities": {"up": 0.1, "hold": 0.9}},
            {"confidence": float("inf")},
            {"error": "invalid_question"},
            {"type": "noul"},
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                self.server.answer = copy.deepcopy(valid)
                self.server.answer["answers"]["next_action"].update(mutation)
                backend = DecisionHTTPBackend(self.config)
                with self.assertRaises(ValueError):
                    backend.decide(self.request)
                self.assertIsNone(backend.served_model)
        for response in (
            [],
            {},
            {**valid, "model": "different-model"},
            {**valid, "answers": {}},
        ):
            self.server.answer = response
            with self.subTest(response=response), self.assertRaises(ValueError):
                DecisionHTTPBackend(self.config).decide(self.request)

    def test_server_failures_do_not_retry_or_include_response_secrets(self):
        self.server.status = 500
        self.server.answer = {"detail": "test-secret"}
        with self.assertRaisesRegex(RuntimeError, "HTTP 500") as error:
            DecisionHTTPBackend(self.config).decide(self.request)
        self.assertNotIn("test-secret", str(error.exception))
        self.assertEqual(len(self.server.requests), 1)

    def test_unconfigured_model_is_pinned_after_the_first_valid_decision(self):
        backend = DecisionHTTPBackend(DecisionHTTPConfig(self.endpoint))
        self.assertEqual(backend.decide(self.request).action_id, "up")
        self.server.answer["model"] = "different-model"
        with self.assertRaisesRegex(ValueError, "changed the served model"):
            backend.decide(self.request)
        self.assertEqual(backend.served_model, "typed-model")
        self.assertEqual(backend.metadata()["model"], "typed-model")
        self.assertEqual(len(self.server.requests), 2)

    def test_invalid_first_response_does_not_pin_the_model(self):
        backend = DecisionHTTPBackend(DecisionHTTPConfig(self.endpoint))
        self.server.answer["answers"]["next_action"]["choice"] = "not_allowed"
        with self.assertRaises(ValueError):
            backend.decide(self.request)
        self.assertIsNone(backend.served_model)
        self.server.answer["model"] = "valid-model"
        self.server.answer["answers"]["next_action"]["choice"] = "up"
        self.assertEqual(backend.decide(self.request).action_id, "up")
        self.assertEqual(backend.served_model, "valid-model")

    def test_timeout_does_not_replay_inference(self):
        self.server.delay = 0.2
        backend = DecisionHTTPBackend(DecisionHTTPConfig(self.endpoint, timeout_s=0.05))
        with self.assertRaises(TimeoutError):
            backend.decide(self.request)
        self.assertEqual(len(self.server.requests), 1)

    def test_ui_is_pumped_on_caller_thread(self):
        self.server.delay = 0.05
        calls = []
        backend = DecisionHTTPBackend(
            self.config, ui_pump=lambda: calls.append(threading.get_ident())
        )
        self.assertEqual(backend.decide(self.request).action_id, "up")
        self.assertTrue(calls)
        self.assertEqual(set(calls), {threading.get_ident()})

    def test_ui_failure_does_not_wait_for_or_apply_the_late_response(self):
        def _run_case(failure: BaseException) -> None:
            self.server.request_started.clear()
            self.server.response_release.clear()
            initial_requests = len(self.server.requests)
            caller_finished = threading.Event()
            transport_finished = threading.Event()
            transport_threads = []
            outcome = {}

            def pump():
                self.assertTrue(self.server.request_started.wait(5))
                raise failure

            backend = DecisionHTTPBackend(
                DecisionHTTPConfig(self.endpoint, timeout_s=30), ui_pump=pump
            )
            original_post = backend._post

            def post(body):
                transport_threads.append(threading.current_thread())
                try:
                    return original_post(body)
                finally:
                    transport_finished.set()

            def decide():
                try:
                    outcome["decision"] = backend.decide(self.request)
                except BaseException as exc:
                    outcome["error"] = exc
                finally:
                    caller_finished.set()

            with patch.object(backend, "_post", side_effect=post):
                caller = threading.Thread(target=decide, daemon=True)
                caller.start()
                try:
                    # The response remains blocked: completion must come from
                    # UI cancellation, not HTTP completion or its 30s timeout.
                    self.assertTrue(caller_finished.wait(5))
                    self.assertFalse(self.server.response_release.is_set())
                    self.assertFalse(transport_finished.is_set())
                    self.assertIs(outcome.get("error"), failure)
                    self.assertNotIn("decision", outcome)
                    self.assertTrue(transport_threads[0].daemon)
                    self.assertIsNone(backend.served_model)
                finally:
                    self.server.response_release.set()
                    caller.join(5)
                    self.assertTrue(transport_finished.wait(5))
                    for thread in transport_threads:
                        thread.join(5)
                        self.assertFalse(thread.is_alive())
            self.assertFalse(caller.is_alive())
            self.assertIsNone(backend.served_model)
            self.assertNotIn("decision", outcome)
            self.assertEqual(len(self.server.requests), initial_requests + 1)

        for failure in (RuntimeError("UI closed"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__):
                _run_case(failure)

    def test_config_override_and_explicit_authentication(self):
        with patch.dict(
            os.environ,
            {
                "UNISIS_DECISION_ENDPOINT": self.endpoint,
                "UNISIS_DECISION_MODEL": "typed-model",
            },
        ):
            config = DecisionHTTPConfig.from_env()
            self.assertEqual(config.endpoint, self.endpoint)
            self.assertIsNone(config.api_key)
            self.assertEqual(
                DecisionHTTPConfig.from_env(
                    endpoint="http://localhost:1234/v1/systemone"
                ).endpoint,
                "http://localhost:1234/v1/systemone",
            )
        for timeout in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                DecisionHTTPConfig(self.endpoint, timeout_s=timeout)
        with self.assertRaises(ValueError):
            DecisionHTTPConfig("http://user:secret@localhost/v1/systemone")


if __name__ == "__main__":
    unittest.main()
