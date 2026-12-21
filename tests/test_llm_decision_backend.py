"""Exercise the model-independent decision contract through a real HTTP client."""

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from examples.teleop.agentic.ai.llm_backend import LLMBackend
from unisis.teleop.contracts import (
    DecisionRequest,
    ObjectObservation,
    SceneObservation,
    StepFeedback,
)
from unisis.utils.llm_config import LLMConfig


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.requests.append(
            json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        )
        payload = json.dumps(
            {
                "id": "decision-test",
                "object": "chat.completion",
                "created": 1,
                "model": self.server.requests[-1]["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": self.server.answer,
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


class LLMDecisionTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.requests = []
        self.server.answer = '{"action_id":"up","reason":"Increase TCP height."}'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)
        self.config = LLMConfig(
            "test-secret",
            f"http://127.0.0.1:{self.server.server_port}/v1",
            "arbitrary-model",
            timeout_s=3,
        )
        self.backend = LLMBackend(self.config)
        self.request = DecisionRequest(
            task="Raise the grasp center",
            observation=SceneObservation(
                end_effector_position=(0.4, 0.0, 0.3),
                end_effector_orientation=(1.0, 0.0, 0.0, 0.0),
                tcp_position=(0.4, 0.0, 0.197),
                gripper_opening_m=0.08,
                objects=(
                    ObjectObservation(
                        "block", "box", (0.5, 0.0, 0.025), (1.0, 0.0, 0.0, 0.0)
                    ),
                ),
            ),
            actions={"up": "Move world +Z by 0.005 m", "hold": "Keep targets"},
            previous_feedback=StepFeedback("hold", True, (0.0, 0.0, 0.0)),
        )

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)

    def test_any_model_uses_same_tcp_feedback_and_action_contract(self):
        decision = self.backend.decide(self.request)
        self.assertEqual(decision.action_id, "up")
        self.assertEqual(decision.probabilities, {})
        body = self.server.requests[-1]
        self.assertEqual(body["model"], "arbitrary-model")
        state = json.loads(body["messages"][-1]["content"])
        self.assertEqual(state["actions"], self.request.actions)
        self.assertEqual(
            state["object_offsets_from_tcp_xyz_m"]["block"], [0.1, 0, -0.172]
        )
        self.assertEqual(state["previous_feedback"]["action_id"], "hold")
        self.assertEqual(state["observation"]["tcp_position"], [0.4, 0, 0.197])
        self.assertNotIn("test-secret", json.dumps(self.backend.metadata()))
        self.assertEqual(self.backend.metadata()["model"], "arbitrary-model")

    def test_invalid_response_never_becomes_an_action_or_history_turn(self):
        self.backend.decide(self.request)
        history = list(self.backend.history)
        for answer in (
            '{"action_id":"delete_all","reason":"bad"}',
            '{"action_id":"up","reason":""}',
            '{"action_id":"up","reason":42}',
            '["up"]',
            "not JSON",
        ):
            with self.subTest(answer=answer):
                self.server.answer = answer
                with self.assertRaises(ValueError):
                    self.backend.decide(self.request)
                self.assertEqual(self.backend.history, history)

    def test_history_keeps_complete_turns_and_current_observation(self):
        for _ in range(5):
            self.backend.decide(self.request)
        self.assertEqual(len(self.backend.history), 8)
        self.assertEqual(
            [message["role"] for message in self.backend.history],
            ["user", "assistant"] * 4,
        )
        self.assertEqual(len(self.server.requests[-1]["messages"]), 10)


if __name__ == "__main__":
    unittest.main()
