"""Decision orchestration without a model, viewer, or physics runtime."""

import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from examples.teleop.agentic import run_ai_teleop
from examples.teleop.agentic.ai.runner import AgenticRunResult, AgenticTeleopRunner
from unisis.teleop.contracts import Decision


class _Adapter:
    """Apply targets only on env.step, so feedback must observe the next state."""

    fingers_dof = (3, 4)

    def __init__(self):
        self.qpos = np.array([0.2, 0.0, 0.3, 0.04, 0.04])
        self.target = self.qpos.copy()
        self.motion_commands = 0
        self.gripper_commands = 0

    def get_ee_pose(self):
        return self.qpos[:3].copy(), np.array([1.0, 0.0, 0.0, 0.0])

    def hand_pose_to_grasp_center(self, position, _orientation):
        return np.asarray(position) + [0.0, 0.0, 0.103]

    def get_current_qpos(self):
        return self.qpos.copy()

    def get_motion_joint_indices(self):
        return [0, 1, 2]

    def solve_ik_to_pose(self, *, target_pos, target_quat, init_qpos):
        target = init_qpos.copy()
        target[:3] = target_pos
        return target

    def control_motion_qpos(self, target):
        self.motion_commands += 1
        self.target = target.copy()

    def open_gripper(self):
        self.gripper_commands += 1
        self.target[3:] = 0.04

    def close_gripper(self):
        self.gripper_commands += 1
        self.target[3:] = 0.0


class _Env:
    def __init__(self, adapter, viewer=None):
        self.adapter = adapter
        self.sim = SimpleNamespace(get_scene=lambda: SimpleNamespace(viewer=viewer))
        self.robots_by_name = {"robot": adapter}
        self.entities_by_name = {}
        self.step_calls = []

    def step(self, duration):
        self.step_calls.append(duration)
        self.adapter.qpos = self.adapter.target.copy()


class _Backend:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def decide(self, request):
        self.requests.append(request)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response

    def metadata(self):
        return {
            "type": "test",
            "model": "fixture-model",
            "base_url": "http://127.0.0.1/v1",
            "api_key": "must-not-be-logged",
        }


class AgenticRunnerTests(unittest.TestCase):
    def setUp(self):
        self.adapter = _Adapter()
        self.env = _Env(self.adapter)
        self.enterContext(patch("sys.stdout", new_callable=io.StringIO))
        self.enterContext(patch("examples.teleop.agentic.ai.runner.time.sleep"))

    def runner(self, backend, **kwargs):
        return AgenticTeleopRunner(
            self.env,
            self.adapter,
            backend,
            task="move forward",
            headless=True,
            **kwargs,
        )

    def test_headless_uses_observed_feedback_and_records_bounded_outcome(self):
        backend = _Backend(Decision("forward", {}), Decision("close", {}))
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            result = self.runner(backend, trace_path=trace).run(max_decisions=2)
            records = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertNotIn("must-not-be-logged", trace.read_text())
        self.assertEqual(result, AgenticRunResult("decision_limit", 2, 0))
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(self.env.step_calls, [100.0, 100.0])
        self.assertEqual(self.adapter.motion_commands, 1)
        np.testing.assert_allclose(
            backend.requests[1].previous_feedback.actual_delta_xyz, [0.005, 0, 0]
        )
        self.assertTrue(backend.requests[1].previous_feedback.accepted)
        self.assertAlmostEqual(records[1]["observation_after"]["gripper_opening_m"], 0)
        self.assertEqual(records[0]["backend"]["model"], "fixture-model")
        self.assertEqual(records[-1]["event"], "run_end")
        self.assertEqual(records[-1]["result"]["status"], "decision_limit")
        self.assertNotIn("success", records[-1]["result"])

    def test_three_consecutive_errors_stop_without_submitting_model_actions(self):
        backend = _Backend(
            TimeoutError("timeout"),
            Decision("unknown", {}),
            ValueError("bad JSON"),
            Decision("forward", {}),
        )
        result = self.runner(backend).run(max_decisions=10)
        self.assertEqual(result, AgenticRunResult("model_error", 3, 3))
        self.assertEqual(result.exit_code, 2)
        self.assertEqual(len(backend.requests), 3)
        self.assertEqual(self.adapter.motion_commands, 0)
        self.assertEqual(
            self.adapter.gripper_commands, 1
        )  # Controller initialization only.
        self.assertFalse(backend.requests[-1].previous_feedback.accepted)
        self.assertEqual(backend.requests[-1].previous_feedback.action_id, "hold")

    def test_step_timing_isolates_api_control_physics_and_observations(self):
        backend = _Backend(Decision("forward", {}))
        runner = self.runner(backend, step_ms=1000)
        clock = [0.0]
        records = []

        def advance(seconds):
            clock[0] += seconds

        def timed(callback, seconds):
            def call(*args, **kwargs):
                advance(seconds)
                return callback(*args, **kwargs)

            return call

        collect = runner.observer.collect
        observation_delays = iter((0.002, 0.003))

        def observe():
            advance(next(observation_delays))
            return collect()

        def trace(record):
            advance(0.101)
            records.append(record)

        with (
            patch("examples.teleop.agentic.ai.runner.time.monotonic", lambda: clock[0]),
            patch(
                "examples.teleop.agentic.ai.runner.time.sleep", side_effect=advance
            ) as sleep,
            patch(
                "builtins.print", side_effect=lambda *_args, **_kwargs: advance(0.103)
            ),
            patch.object(runner.observer, "collect", side_effect=observe),
            patch.object(backend, "decide", side_effect=timed(backend.decide, 0.011)),
            patch.object(
                runner.controller,
                "apply",
                side_effect=timed(runner.controller.apply, 0.007),
            ),
            patch.object(self.env, "step", side_effect=timed(self.env.step, 0.019)),
            patch.object(runner, "_write_trace", side_effect=trace),
        ):
            result = runner.run(max_decisions=1)

        self.assertEqual(result, AgenticRunResult("decision_limit", 1, 0))
        record = records[0]
        self.assertEqual(record["inference_ms"], 11.0)
        self.assertEqual(record["control_ms"], 7.0)
        self.assertEqual(record["simulation_ms"], 19.0)
        # Includes both observations, but excludes trace writes, prints and sleep.
        self.assertEqual(record["step_wall_ms"], 42.0)
        sleep.assert_called_once()
        self.assertAlmostEqual(sleep.call_args.args[0], 0.754)
        for field in ("inference_ms", "control_ms", "simulation_ms", "step_wall_ms"):
            self.assertTrue(math.isfinite(record[field]))
            self.assertGreaterEqual(record[field], 0.0)

    def test_timing_records_skipped_control_and_controller_failure_handling(self):
        def _run_case(model_fails: bool) -> None:
            backend = _Backend()
            runner = self.runner(backend)
            clock = [0.0]
            records = []

            class ActionFailure(RuntimeError):
                def __str__(self):
                    clock[0] += 0.005
                    return "invalid target"

            def decide(_request):
                clock[0] += 0.011
                if model_fails:
                    raise TimeoutError("model timeout")
                return Decision("forward", {})

            def apply(_action):
                clock[0] += 0.007
                raise ActionFailure()

            step = self.env.step

            def simulate(duration):
                clock[0] += 0.019
                step(duration)

            with (
                patch(
                    "examples.teleop.agentic.ai.runner.time.monotonic",
                    lambda: clock[0],
                ),
                patch.object(backend, "decide", side_effect=decide),
                patch.object(
                    runner.controller, "apply", side_effect=apply
                ) as control,
                patch.object(self.env, "step", side_effect=simulate),
                patch.object(runner, "_write_trace", side_effect=records.append),
            ):
                result = runner.run(max_decisions=1)

            record = records[0]
            self.assertEqual(result.inference_failures, int(model_fails))
            self.assertFalse(record["feedback"]["accepted"])
            self.assertEqual(control.call_count, 0 if model_fails else 1)
            self.assertEqual(record["inference_ms"], 11.0)
            self.assertEqual(record["control_ms"], 0.0 if model_fails else 12.0)
            self.assertEqual(record["simulation_ms"], 19.0)
            self.assertEqual(record["step_wall_ms"], 30.0 if model_fails else 42.0)

        for model_fails in (True, False):
            with self.subTest(model_fails=model_fails):
                _run_case(model_fails)

    def test_trace_identifies_model_discovered_from_remote_response(self):
        backend = _Backend(Decision("hold", {}))
        backend.served_model = None
        original_decide = backend.decide

        def decide(request):
            backend.served_model = "reported-model"
            return original_decide(request)

        backend.decide = decide
        backend.metadata = lambda: {"model": backend.served_model}
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            self.runner(backend, trace_path=trace).run(max_decisions=1)
            records = [json.loads(line) for line in trace.read_text().splitlines()]
        self.assertEqual(records[0]["backend"]["model"], "reported-model")
        self.assertEqual(records[-1]["backend"]["model"], "reported-model")

    def test_combined_trace_preserves_goal_current_plan_and_selected_action(self):
        backend = _Backend(Decision("forward", {}), Decision("hold", {}))

        def metadata():
            index = len(backend.requests)
            return {
                "type": "hierarchical",
                "planner": {
                    "type": "openai_chat_completions",
                    "model": "planner-model",
                },
                "selector": {"type": "system_one_http", "model": "selector-model"},
                "current_subtask": "approach the block"
                if index == 1
                else "wait above the block",
                "plan_index": index,
                "api_key": "must-not-be-logged",
                "private_config": {"credential": "also-private"},
            }

        backend.metadata = metadata
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "combined.jsonl"
            result = self.runner(backend, trace_path=trace).run(max_decisions=2)
            contents = trace.read_text()
            records = [json.loads(line) for line in contents.splitlines()]
        self.assertEqual(result.exit_code, 0)
        self.assertNotIn("must-not-be-logged", contents)
        self.assertNotIn("also-private", contents)
        for index, action in enumerate(("forward", "hold")):
            record = records[index]
            self.assertEqual(record["request"]["task"], "move forward")
            self.assertEqual(record["decision"]["action_id"], action)
            self.assertEqual(record["backend"]["planner"]["model"], "planner-model")
            self.assertEqual(record["backend"]["selector"]["model"], "selector-model")
            self.assertEqual(record["backend"]["plan_index"], index + 1)
        self.assertEqual(records[0]["backend"]["current_subtask"], "approach the block")
        self.assertEqual(
            records[1]["backend"]["current_subtask"], "wait above the block"
        )
        self.assertEqual(records[-1]["backend"]["plan_index"], 2)

    def test_combined_model_errors_still_stop_after_three_failures(self):
        backend = _Backend(
            TimeoutError("planner timeout"),
            ValueError("selector invalid"),
            ValueError("planner invalid"),
        )
        backend.metadata = lambda: {
            "type": "hierarchical",
            "planner": {"model": "planner-model"},
            "selector": {"model": "selector-model"},
            "current_subtask": None,
            "plan_index": 0,
        }
        result = self.runner(backend).run(max_decisions=10)
        self.assertEqual(result, AgenticRunResult("model_error", 3, 3))
        self.assertEqual(result.exit_code, 2)
        self.assertEqual(self.adapter.motion_commands, 0)

    def test_valid_decision_resets_consecutive_error_count(self):
        backend = _Backend(
            ValueError("one"),
            ValueError("two"),
            Decision("forward", {}),
            ValueError("three"),
            ValueError("four"),
            Decision("hold", {}),
        )
        result = self.runner(backend).run(max_decisions=6)
        self.assertEqual(result, AgenticRunResult("decision_limit", 6, 4))
        self.assertEqual(self.adapter.motion_commands, 1)

    def test_stop_during_inference_does_not_apply_returned_action(self):
        backend = _Backend()
        runner = self.runner(backend)

        def stop(_request):
            runner.stop()
            return Decision("forward", {})

        backend.decide = stop
        result = runner.run(max_decisions=10)
        self.assertEqual(result.status, "stopped")
        self.assertEqual(result.decisions, 0)
        self.assertEqual(self.env.step_calls, [])
        self.assertEqual(self.adapter.motion_commands, 0)

    def test_default_mode_requires_viewer_before_changing_robot_targets(self):
        with self.assertRaisesRegex(RuntimeError, "viewer"):
            AgenticTeleopRunner(self.env, self.adapter, _Backend(), task="move")
        self.assertEqual(self.adapter.gripper_commands, 0)

    def test_interactive_mode_preserves_escape_binding(self):
        viewer = SimpleNamespace(register_keybinds=Mock())
        self.env = _Env(self.adapter, viewer=viewer)
        bindings = ModuleType("genesis.vis.keybindings")
        bindings.Key = SimpleNamespace(ESCAPE="escape")
        bindings.KeyAction = SimpleNamespace(PRESS="press")
        bindings.Keybind = Mock()
        with patch.dict(sys.modules, {bindings.__name__: bindings}):
            runner = AgenticTeleopRunner(
                self.env, self.adapter, _Backend(), task="move"
            )
        viewer.register_keybinds.assert_called_once()
        bindings.Keybind.call_args.kwargs["callback"]()
        self.assertEqual(runner.run(max_decisions=1).status, "stopped")


class AgenticCLITests(unittest.TestCase):
    @contextmanager
    def runtime(self, result=None):
        env = Mock()
        backend = Mock()
        combined = Mock()
        adapter = object()
        modules = {}
        for name in (
            "scene_loader",
            "ai.llm_backend",
            "ai.decision_http_backend",
            "ai.hierarchical_backend",
        ):
            full_name = "examples.teleop.agentic." + name
            modules[full_name] = ModuleType(full_name)
        scene_loader = modules["examples.teleop.agentic.scene_loader"]
        scene_loader.load_scene = Mock(return_value=(env, adapter))
        modules["examples.teleop.agentic.ai.llm_backend"].LLMBackend = Mock(
            return_value=backend
        )
        decision = Mock()
        decision.from_env.return_value = backend
        modules[
            "examples.teleop.agentic.ai.decision_http_backend"
        ].DecisionHTTPBackend = decision
        hierarchical = Mock(return_value=combined)
        modules[
            "examples.teleop.agentic.ai.hierarchical_backend"
        ].HierarchicalDecisionBackend = hierarchical
        from unisis.utils.llm_config import LLMConfig

        with (
            patch.dict(sys.modules, modules),
            patch.object(LLMConfig, "from_env", return_value=object()) as config,
            patch("examples.teleop.agentic.ai.runner.AgenticTeleopRunner") as runner,
        ):
            runner.return_value.run.return_value = result or AgenticRunResult(
                "decision_limit", 1, 0
            )
            yield SimpleNamespace(
                env=env,
                backend=backend,
                load_scene=scene_loader.load_scene,
                runner=runner,
                config=config,
                decision=decision,
                hierarchical=hierarchical,
                combined=combined,
            )

    def test_headless_profile_and_model_error_exit_are_forwarded(self):
        with self.runtime(AgenticRunResult("model_error", 3, 3)) as runtime:
            code = run_ai_teleop.main(
                [
                    "--backend",
                    "llm",
                    "--profile",
                    "local-test",
                    "--headless",
                    "--task",
                    "move",
                    "--max-decisions",
                    "4",
                ]
            )
        self.assertEqual(code, 2)
        runtime.config.assert_called_once_with(profile="local-test")
        self.assertFalse(runtime.load_scene.call_args.kwargs["show_viewer"])
        self.assertTrue(runtime.runner.call_args.kwargs["headless"])
        runtime.runner.return_value.run.assert_called_once_with(max_decisions=4)
        runtime.env.close.assert_called_once()
        runtime.backend.close.assert_called_once()

    def test_decision_uses_dedicated_endpoint_configuration(self):
        with self.runtime() as runtime:
            code = run_ai_teleop.main(
                [
                    "--backend",
                    "decision",
                    "--decision-endpoint",
                    "http://127.0.0.1:9",
                    "--headless",
                    "--task",
                    "move",
                ]
            )
        self.assertEqual(code, 0)
        runtime.decision.from_env.assert_called_once_with(endpoint="http://127.0.0.1:9")
        runtime.config.assert_not_called()

    def test_interactive_decision_service_pumps_viewer(self):
        with self.runtime() as runtime:
            run_ai_teleop.main(["--backend", "decision", "--task", "move"])
        self.assertIs(runtime.backend.ui_pump, runtime.env.pump_interactive_ui)
        self.assertTrue(runtime.load_scene.call_args.kwargs["show_viewer"])

    def test_combined_mode_constructs_both_services_and_uses_default_or_explicit_interval(
        self,
    ):
        for extra, expected in (([], 4), (["--plan-interval", "2"], 2)):
            with (
                self.subTest(interval=expected),
                self.runtime(AgenticRunResult("model_error", 3, 3)) as runtime,
            ):
                code = run_ai_teleop.main(
                    [
                        "--backend",
                        "combined",
                        "--profile",
                        "planner-profile",
                        "--decision-endpoint",
                        "http://127.0.0.1:9/v1/systemone",
                        "--headless",
                        "--task",
                        "pick up the block",
                        *extra,
                    ]
                )
            self.assertEqual(code, 2)
            runtime.config.assert_called_once_with(profile="planner-profile")
            runtime.decision.from_env.assert_called_once_with(
                endpoint="http://127.0.0.1:9/v1/systemone"
            )
            runtime.hierarchical.assert_called_once_with(
                runtime.config.return_value,
                runtime.backend,
                plan_interval=expected,
            )
            self.assertIs(runtime.runner.call_args.args[2], runtime.combined)
            self.assertEqual(
                runtime.runner.call_args.kwargs["task"], "pick up the block"
            )
            runtime.env.close.assert_called_once()
            runtime.combined.close.assert_called_once()
            runtime.backend.close.assert_not_called()  # The combined backend owns its selector.

    def test_interactive_combined_mode_pumps_through_the_composite_backend(self):
        with self.runtime() as runtime:
            run_ai_teleop.main(["--backend", "combined", "--task", "move"])
        self.assertIs(runtime.combined.ui_pump, runtime.env.pump_interactive_ui)
        self.assertTrue(runtime.load_scene.call_args.kwargs["show_viewer"])

    def test_failed_combined_construction_closes_its_already_created_selector(self):
        with self.runtime() as runtime:
            runtime.hierarchical.side_effect = RuntimeError(
                "combined construction failed"
            )
            with self.assertRaisesRegex(RuntimeError, "combined construction failed"):
                run_ai_teleop.main(["--backend", "combined", "--task", "move"])
        runtime.load_scene.assert_not_called()
        runtime.backend.close.assert_called_once()
        runtime.combined.close.assert_not_called()

    def test_invalid_run_options_fail_before_runtime_initialization(self):
        for arguments in (
            ["--backend", "decision", "--profile", "unused"],
            ["--backend", "llm", "--decision-endpoint", "http://127.0.0.1"],
            ["--max-decisions", "0"],
            ["--step-ms", "nan"],
            ["--backend", "llm", "--plan-interval", "4"],
            ["--backend", "decision", "--plan-interval", "4"],
            ["--backend", "combined", "--plan-interval", "0"],
            ["--backend", "combined", "--plan-interval", "-1"],
            ["--backend", "combined", "--plan-interval", "inf"],
            ["--backend", "combined", "--plan-interval", "1.5"],
        ):
            with self.subTest(arguments=arguments), self.runtime() as runtime:
                with patch("sys.stderr", new_callable=io.StringIO):
                    with self.assertRaises(SystemExit) as caught:
                        run_ai_teleop.main(["--task", "move", *arguments])
                self.assertEqual(caught.exception.code, 2)
                runtime.load_scene.assert_not_called()

    def test_interactive_default_and_cleanup_after_runner_initialization_failure(self):
        with self.runtime() as runtime:
            runtime.runner.side_effect = RuntimeError("initialization failed")
            with self.assertRaisesRegex(RuntimeError, "initialization failed"):
                run_ai_teleop.main(["--backend", "llm", "--task", "move"])
        self.assertTrue(runtime.load_scene.call_args.kwargs["show_viewer"])
        self.assertIs(runtime.backend.ui_pump, runtime.env.pump_interactive_ui)
        runtime.env.close.assert_called_once()
        runtime.backend.close.assert_called_once()

    def test_scene_initialization_failure_closes_backend(self):
        with self.runtime() as runtime:
            runtime.load_scene.side_effect = RuntimeError("scene failed")
            with self.assertRaisesRegex(RuntimeError, "scene failed"):
                run_ai_teleop.main(["--backend", "llm", "--task", "move"])
        runtime.env.close.assert_not_called()  # Failed loader owns its cleanup.
        runtime.backend.close.assert_called_once()

    def test_interrupt_is_not_a_successful_exit(self):
        with self.runtime() as runtime:
            runtime.runner.return_value.run.side_effect = KeyboardInterrupt
            code = run_ai_teleop.main(["--backend", "llm", "--task", "move"])
        self.assertEqual(code, 130)
        runtime.env.close.assert_called_once()
        runtime.backend.close.assert_called_once()

    def test_help_does_not_import_simulation_or_model_dependencies(self):
        code = """
import builtins, runpy, sys
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.startswith(('genesis', 'unisis', 'laya_mlx', 'examples.teleop.agentic.ai',
                        'examples.teleop.agentic.scene_loader')):
        raise AssertionError('Heavy import during --help: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
sys.argv = ['run_ai_teleop', '--help']
runpy.run_module('examples.teleop.agentic.run_ai_teleop', run_name='__main__')
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
            cwd=Path(__file__).resolve().parents[1],
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--headless", result.stdout)
        self.assertIn("--decision-endpoint", result.stdout)
        self.assertIn("--plan-interval", result.stdout)
        self.assertIn("combined", result.stdout)


if __name__ == "__main__":
    unittest.main()
