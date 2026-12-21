"""Planner/selector scheduling, state preservation, and real loopback protocols."""

import json
import os
import threading
import unittest
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch

from examples.teleop.agentic.ai import hierarchical_backend as module
from examples.teleop.agentic.ai.decision_http_backend import (
    DecisionHTTPBackend,
    DecisionHTTPConfig,
)
from unisis.teleop.contracts import (
    Decision,
    DecisionRequest,
    ObjectObservation,
    SceneObservation,
    StepFeedback,
)
from unisis.utils.llm_config import LLMConfig


def _request():
    return DecisionRequest(
        task="Keep fingers open. Raise TCP to Z >= 0.275 m, then hold.",
        observation=SceneObservation(
            end_effector_position=(0.45, 0, 0.358),
            end_effector_orientation=(0, 1, 0, 0),
            tcp_position=(0.45, 0, 0.255),
            gripper_opening_m=0.08,
            objects=(ObjectObservation("box", "box", (0.5, 0.1, 0.02), (1, 0, 0, 0)),),
        ),
        actions={"up": "Move world +Z by 0.005 m", "hold": "Keep targets"},
        previous_feedback=StepFeedback("hold", True, (0, 0, 0)),
    )


def _plan(subtask="Keep fingers open; raise TCP to Z >= 0.275 m, then hold."):
    return json.dumps({"subtask": subtask, "reason": "TCP remains below target."})


class _Selector:
    def __init__(self):
        self.requests = []
        self.response = Decision("up", {"up": 0.9, "hold": 0.1}, 0.8)
        self.served_model = None
        self.ui_pump = None
        self.close = Mock()

    def decide(self, request):
        self.requests.append(request)
        if isinstance(self.response, Exception):
            raise self.response
        self.served_model = "selector-served"
        return self.response

    def metadata(self):
        return {
            "type": "test-selector",
            "model": self.served_model or "selector-configured",
            "base_url": "http://user:secret@localhost:9/v1/systemone?token=secret",
            "api_key": "private-selector-key",
            "config": {"api_key": "private-selector-key"},
        }


class HierarchicalBackendTests(unittest.TestCase):
    def setUp(self):
        self.config = LLMConfig(
            "private-planner-key",
            "http://user:secret@localhost:9/v1?token=secret",
            "planner-requested",
            max_retries=3,
            max_tokens=256,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        self.selector = _Selector()
        self.request = _request()
        self.planner = self.enterContext(
            patch.object(module, "chat_completion_raw", return_value=_plan())
        )

    def backend(self, **kwargs):
        return module.HierarchicalDecisionBackend(self.config, self.selector, **kwargs)

    def test_default_plan_frequency_counts_completed_selector_calls(self):
        backend = self.backend()
        indices = []
        for _ in range(9):
            backend.decide(self.request)
            indices.append(backend.plan_index)
        self.assertEqual(indices, [1, 1, 1, 1, 2, 2, 2, 2, 3])
        self.assertEqual(self.planner.call_count, 3)
        self.assertEqual(len(self.selector.requests), 9)

    def test_rejected_feedback_replans_from_current_measured_state(self):
        backend = self.backend()
        backend.decide(self.request)
        request = replace(
            self.request,
            observation=replace(self.request.observation, tcp_position=(0.45, 0, 0.26)),
            previous_feedback=StepFeedback("up", False, (0, 0, 0), "IK refused"),
        )
        backend.decide(request)
        self.assertEqual(backend.plan_index, 2)
        state = json.loads(self.planner.call_args.kwargs["user"])
        self.assertEqual(state["observation"]["tcp_position"], [0.45, 0, 0.26])
        self.assertEqual(state["previous_feedback"]["reason"], "IK refused")
        backend.decide(
            replace(request, previous_feedback=StepFeedback("up", True, (0, 0, 0.005)))
        )
        self.assertEqual(self.planner.call_count, 2)

    def test_selector_receives_identical_observation_actions_and_feedback(self):
        backend = self.backend()
        original = asdict(self.request)
        result = backend.decide(self.request)
        selected = self.selector.requests[-1]
        self.assertIs(selected.observation, self.request.observation)
        self.assertIs(selected.actions, self.request.actions)
        self.assertIs(selected.previous_feedback, self.request.previous_feedback)
        self.assertIn(self.request.task, selected.task)
        self.assertIn(backend.current_subtask, selected.task)
        self.assertEqual(asdict(self.request), original)
        self.assertIs(result.probabilities, self.selector.response.probabilities)
        self.assertEqual(result.confidence, self.selector.response.confidence)
        self.assertEqual(result.action_id, self.selector.response.action_id)
        self.assertEqual(result.reason, "Planner: TCP remains below target.")
        self.assertNotIn("Selector:", result.reason)
        planner_state = json.loads(self.planner.call_args.kwargs["user"])
        self.assertEqual(planner_state["task"], self.request.task)
        self.assertEqual(
            planner_state["object_offsets_from_tcp_xyz_m"]["box"], [0.05, 0.1, -0.235]
        )

    def test_selector_reason_is_preserved_and_attributed(self):
        self.selector.response = replace(
            self.selector.response, reason="Measured height is below threshold."
        )
        result = self.backend().decide(self.request)
        self.assertEqual(
            result.reason,
            "Planner: TCP remains below target.\nSelector: Measured height is below threshold.",
        )

    def test_changed_task_discards_old_plan_even_if_new_planning_fails(self):
        backend = self.backend()
        backend.decide(self.request)
        self.planner.side_effect = TimeoutError("planner unavailable")
        changed = replace(self.request, task="Keep TCP height fixed and move left.")
        with self.assertRaises(TimeoutError):
            backend.decide(changed)
        self.assertIsNone(backend.current_subtask)
        self.assertEqual(backend.plan_index, 0)
        self.assertEqual(len(self.selector.requests), 1)
        self.planner.side_effect = None
        self.planner.return_value = _plan("Keep height fixed and move left.")
        backend.decide(changed)
        self.assertEqual(backend.plan_index, 1)
        state = json.loads(self.planner.call_args.kwargs["user"])
        self.assertEqual(state["task"], changed.task)
        self.assertNotIn("history", self.planner.call_args.kwargs)
        self.assertNotIn(self.request.task, self.selector.requests[-1].task)

    def test_invalid_plans_never_invoke_selector_or_replace_valid_plan(self):
        backend = self.backend(plan_interval=1)
        backend.decide(self.request)
        valid_plan = backend.current_subtask
        for raw in (
            "not JSON",
            "[]",
            "{}",
            json.dumps({"subtask": "move", "reason": "fine", "done": True}),
            json.dumps({"subtask": " ", "reason": "fine"}),
            json.dumps({"subtask": "move", "reason": False}),
            json.dumps({"subtask": "x" * 513, "reason": "fine"}),
        ):
            self.planner.return_value = raw
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                backend.decide(self.request)
            self.assertEqual(len(self.selector.requests), 1)
            self.assertEqual(backend.current_subtask, valid_plan)
            self.assertEqual(backend.plan_index, 1)
        self.planner.return_value = _plan("Hold and observe measured TCP height.")
        backend.decide(self.request)
        self.assertEqual(backend.plan_index, 2)

    def test_planner_error_propagates_without_fallback_or_retry(self):
        backend = self.backend()
        self.planner.side_effect = TimeoutError("planner unavailable")
        with self.assertRaises(TimeoutError):
            backend.decide(self.request)
        self.assertEqual(self.planner.call_count, 1)
        self.assertEqual(self.selector.requests, [])
        self.assertIsNone(backend.current_subtask)
        self.assertEqual(backend.plan_index, 0)
        effective = self.planner.call_args.kwargs["config"]
        self.assertEqual(effective.max_retries, 0)
        self.assertEqual(effective.extra_body, self.config.extra_body)
        self.assertEqual(effective.max_tokens, self.config.max_tokens)
        self.assertEqual(self.config.max_retries, 3)

    def test_selector_failure_does_not_advance_replanning_interval(self):
        backend = self.backend(plan_interval=2)
        self.selector.response = TimeoutError("selector unavailable")
        with self.assertRaises(TimeoutError):
            backend.decide(self.request)
        self.assertEqual(backend.plan_index, 1)
        self.selector.response = Decision("up", {"up": 1.0, "hold": 0.0})
        backend.decide(self.request)
        backend.decide(self.request)
        self.assertEqual(self.planner.call_count, 1)
        backend.decide(self.request)
        self.assertEqual(self.planner.call_count, 2)
        self.assertEqual(len(self.selector.requests), 4)

    def test_invalid_selector_action_is_not_a_completed_decision(self):
        backend = self.backend(plan_interval=1)
        self.selector.response = Decision("invented", {})
        with self.assertRaises(ValueError):
            backend.decide(self.request)
        self.selector.response = Decision("hold", {"up": 0.0, "hold": 1.0})
        backend.decide(self.request)
        self.assertEqual(self.planner.call_count, 1)

    def test_metadata_excludes_secrets_and_tracks_actual_selector_identity(self):
        backend = self.backend()
        initial = backend.metadata()
        self.assertEqual(initial["planner"]["model"], "planner-requested")
        self.assertEqual(initial["selector"]["model"], "selector-configured")
        self.assertIsNone(initial["current_subtask"])
        backend.decide(self.request)
        metadata = backend.metadata()
        self.assertEqual(metadata["type"], "hierarchical")
        self.assertEqual(metadata["selector"]["model"], "selector-served")
        self.assertEqual(metadata["plan_index"], 1)
        self.assertEqual(metadata["current_subtask"], backend.current_subtask)
        self.assertEqual(metadata["planner"]["base_url"], "http://localhost:9/v1")
        self.assertEqual(
            metadata["selector"]["base_url"], "http://localhost:9/v1/systemone"
        )
        encoded = json.dumps(metadata)
        for secret in (
            "secret",
            "private-planner-key",
            "private-selector-key",
            "api_key",
        ):
            self.assertNotIn(secret, encoded)

    def test_ui_pump_reaches_both_services_and_close_reaches_selector(self):
        pump = Mock()
        backend = self.backend(ui_pump=pump)
        self.assertIs(self.selector.ui_pump, pump)
        backend.decide(self.request)
        self.assertIs(self.planner.call_args.kwargs["ui_pump"], pump)
        other_pump = Mock()
        backend.ui_pump = other_pump
        self.assertIs(self.selector.ui_pump, other_pump)
        backend.close()
        self.selector.close.assert_called_once()

    def test_invalid_intervals_and_empty_requests_fail_before_inference(self):
        for value in (0, -1, True, 1.5, "2"):
            with self.subTest(interval=value), self.assertRaises(ValueError):
                self.backend(plan_interval=value)
        for request in (
            replace(self.request, task=" "),
            replace(self.request, actions={}),
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                self.backend().decide(request)
        self.planner.assert_not_called()
        self.assertEqual(self.selector.requests, [])


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        if self.path == "/v1/chat/completions":
            response = {
                "id": "planner-fixture",
                "object": "chat.completion",
                "created": 1,
                "model": "planner-fixture",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": _plan()},
                        "finish_reason": "stop",
                    }
                ],
            }
        else:
            response = {
                "model": "selector-fixture",
                "answers": {
                    "next_action": {
                        "type": "choice",
                        "choice": "up",
                        "probabilities": {"up": 0.9, "hold": 0.1},
                        "confidence": 0.8,
                    }
                },
            }
        payload = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


class HierarchicalHTTPTests(unittest.TestCase):
    def test_two_real_protocols_share_state_and_only_selector_provides_probabilities(
        self,
    ):
        with patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost"}, clear=True):
            server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            server.requests = []
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}/v1"
                selector = DecisionHTTPBackend(
                    DecisionHTTPConfig(
                        base + "/systemone", timeout_s=2, model="selector-fixture"
                    )
                )
                backend = module.HierarchicalDecisionBackend(
                    LLMConfig(
                        "offline-placeholder", base, "planner-fixture", timeout_s=2
                    ),
                    selector,
                )
                decision = backend.decide(_request())
                self.assertEqual(decision.action_id, "up")
                self.assertEqual(decision.probabilities, {"up": 0.9, "hold": 0.1})
                self.assertEqual(decision.confidence, 0.8)
                self.assertEqual(
                    [path for path, _ in server.requests],
                    ["/v1/chat/completions", "/v1/systemone"],
                )
                planner_state = json.loads(
                    server.requests[0][1]["messages"][-1]["content"]
                )
                selector_state = server.requests[1][1]["state"]
                for name in (
                    "observation",
                    "actions",
                    "previous_feedback",
                    "object_offsets_from_tcp_xyz_m",
                ):
                    self.assertEqual(planner_state[name], selector_state[name])
                self.assertIn(planner_state["task"], selector_state["task"])
                self.assertIn(backend.current_subtask, selector_state["task"])
                self.assertEqual(
                    backend.metadata()["selector"]["model"], "selector-fixture"
                )
            finally:
                server.shutdown()
                server.server_close()
                thread.join(2)


if __name__ == "__main__":
    unittest.main()
