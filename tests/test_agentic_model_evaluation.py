"""Exercise batch artifacts and denominators with serialized runner fixtures."""

import copy
import io
import json
import subprocess
import tempfile
import unittest
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from examples.teleop.agentic import evaluate_models as evaluation
from examples.teleop.agentic.ai.decision_http_backend import DecisionHTTPConfig
from examples.teleop.agentic.task_suite import INITIAL_TCP, TASKS
from unisis.utils.llm_config import LLMConfig


def _records(task, *, pass_negative_yz=False):
    """Complete runner-shaped records; the production task scorer stays real."""
    actions = ["right"] * 3 + ["down"] * 4 if pass_negative_yz else []
    actions += ["hold"] * (task.max_decisions - len(actions))
    state = {
        "tcp_position": list(INITIAL_TCP),
        "end_effector_position": [INITIAL_TCP[0], 0, INITIAL_TCP[2] + 0.103],
        "end_effector_orientation": [0, 1, 0, 0],
        "gripper_opening_m": 0.08,
        "objects": [{"name": "wood_block", "position": [0.5, 0, 0.025]}],
    }
    records = []
    for index, action in enumerate(actions, 1):
        before = copy.deepcopy(state)
        if action in ("right", "down"):
            axis = 1 if action == "right" else 2
            state["tcp_position"][axis] -= 0.005
            state["end_effector_position"][axis] -= 0.005
        records.append(
            {
                "decision_index": index,
                "request": {"task": task.prompt, "observation": before},
                "decision": {"action_id": action},
                "feedback": {"action_id": action, "accepted": True, "reason": None},
                "observation_after": copy.deepcopy(state),
                "inference_ms": 10.0,
                "control_ms": 1.0,
                "simulation_ms": 2.0,
                "step_wall_ms": 13.5,
            }
        )
    records.append(
        {
            "event": "run_end",
            "result": {
                "status": "decision_limit",
                "decisions": task.max_decisions,
                "inference_failures": 0,
            },
        }
    )
    return records


def _write_trace(path, records):
    path.write_text("".join(json.dumps(row) + "\n" for row in records))


class ModelEvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "matrix"
        self.llm = LLMConfig(
            "dummy-key", "http://127.0.0.1:9/v1", "test-planner", max_retries=0
        )
        self.decision = DecisionHTTPConfig(
            "http://127.0.0.1:9/v1/systemone", model="test-selector"
        )
        self.llm_loader = self.enterContext(
            patch.object(LLMConfig, "from_env", return_value=self.llm)
        )
        self.enterContext(
            patch.object(DecisionHTTPConfig, "from_env", return_value=self.decision)
        )
        self.enterContext(
            patch.object(
                evaluation.importlib.metadata, "version", return_value="fixture"
            )
        )
        self.enterContext(patch("sys.stdout", new_callable=io.StringIO))
        self.enterContext(patch("sys.stderr", new_callable=io.StringIO))
        self.child = self.enterContext(patch.object(evaluation.subprocess, "run"))
        self.calls = []

    def launch(self, command, **kwargs):
        task = next(
            task
            for task in TASKS
            if task.prompt == command[command.index("--task") + 1]
        )
        mode = command[command.index("--backend") + 1]
        trace = Path(command[command.index("--trace") + 1])
        self.calls.append((task, mode, trace, kwargs))
        _write_trace(trace, _records(task, pass_negative_yz=task.name == "negative_yz"))
        kwargs["stdout"].write("fixture child process\n")
        return subprocess.CompletedProcess(command, 0)

    def run_one_task(self, **kwargs):
        return evaluation.main(
            [
                "--output",
                str(self.output),
                "--tasks",
                "negative_yz",
                "--repeats",
                "1",
                *kwargs.get("args", []),
            ]
        )

    def results(self):
        return json.loads((self.output / "results.json").read_text())

    def test_default_matrix_predeclares_all_30_jobs_and_runs_each_pair_once(self):
        self.child.side_effect = self.launch
        result = evaluation.main(["--output", str(self.output)])
        self.assertEqual(
            result, 2
        )  # Hold-only fixtures do not complete the other tasks.
        manifest = json.loads((self.output / "manifest.json").read_text())
        jobs = manifest["jobs"]
        self.assertEqual(len(jobs), 30)
        self.assertEqual(len(self.calls), 30)
        self.assertEqual(
            Counter((job["task"], job["mode"]) for job in jobs),
            Counter(
                {(task.name, mode): 2 for task in TASKS for mode in evaluation.MODES}
            ),
        )
        groups = defaultdict(list)
        for job in jobs:
            groups[(job["task"], job["repeat"])].append(job["mode"])
        self.assertEqual(len(groups), 10)
        self.assertTrue(
            all(set(modes) == set(evaluation.MODES) for modes in groups.values())
        )
        self.assertEqual({modes[0] for modes in groups.values()}, set(evaluation.MODES))
        self.assertEqual(
            [(task.name, mode) for task, mode, *_ in self.calls],
            [(job["task"], job["mode"]) for job in jobs],
        )
        self.assertEqual(len({trace for _, _, trace, _ in self.calls}), 30)
        results = self.results()
        self.assertEqual(results["status"], "complete")
        for mode in evaluation.MODES:
            self.assertEqual(results["summary"][mode]["runs"], 10)
            self.assertEqual(results["summary"][mode]["passed"], 2)
        self.assertEqual(manifest["chat"]["max_retries"], 0)
        self.assertNotIn("dummy-key", (self.output / "manifest.json").read_text())

    def test_passes_use_real_jsonl_scoring_and_exact_paired_initial_observations(self):
        self.child.side_effect = self.launch
        self.assertEqual(self.run_one_task(), 0)
        runs = self.results()["runs"]
        self.assertEqual(len(runs), 3)
        for run in runs:
            self.assertTrue(run["evaluation"]["pass"], run)
            self.assertTrue(run["evaluation"]["paired_initial_state_identical"])
            self.assertTrue(run["evaluation"]["trace_complete"])
            self.assertEqual(run["timings"]["inference_ms"]["count"], 24)
            self.assertEqual(run["timings"]["inference_ms"]["mean"], 10.0)
            self.assertEqual(len(run["trace_sha256"]), 64)
            self.assertTrue((self.output / run["log"]).is_file())

    def test_process_failure_and_partial_timeout_remain_in_results_and_denominators(
        self,
    ):
        def launch(command, **kwargs):
            completed = self.launch(command, **kwargs)
            mode = self.calls[-1][1]
            trace = self.calls[-1][2]
            if mode == "decision":
                trace.unlink()  # Startup failed before any runner record existed.
                return subprocess.CompletedProcess(command, 2)
            if mode == "combined":
                rows = [json.loads(row) for row in trace.read_text().splitlines()]
                _write_trace(trace, rows[:2])
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            return completed

        self.child.side_effect = launch
        self.assertEqual(self.run_one_task(args=["--episode-timeout-s", "7"]), 2)
        results = self.results()
        self.assertEqual(results["status"], "complete")
        runs = {run["mode"]: run for run in results["runs"]}
        self.assertEqual(runs["decision"]["process_exit_code"], 2)
        self.assertIsNone(runs["decision"]["trace_sha256"])
        self.assertEqual(runs["combined"]["process_exit_code"], 124)
        self.assertEqual(runs["combined"]["timings"]["inference_ms"]["count"], 2)
        self.assertFalse(runs["combined"]["evaluation"]["trace_complete"])
        for mode in evaluation.MODES:
            summary = results["summary"][mode]
            self.assertEqual(summary["runs"], 1)
            self.assertEqual(summary["per_task"]["negative_yz"]["runs"], 1)
            self.assertEqual(summary["passed"], int(mode == "llm"))
            self.assertEqual(summary["process_errors"], int(mode != "llm"))
        self.assertTrue(all(kwargs["timeout"] == 7 for *_, kwargs in self.calls))

    def test_initial_pairing_checks_full_observation_beyond_task_position_tolerance(
        self,
    ):
        def launch(command, **kwargs):
            completed = self.launch(command, **kwargs)
            if self.calls[-1][1] == "decision":
                trace = self.calls[-1][2]
                rows = [json.loads(row) for row in trace.read_text().splitlines()]
                rows[0]["request"]["observation"]["end_effector_orientation"] = [
                    1,
                    0,
                    0,
                    0,
                ]
                _write_trace(trace, rows)
            return completed

        self.child.side_effect = launch
        self.assertEqual(self.run_one_task(), 2)
        runs = {run["mode"]: run for run in self.results()["runs"]}
        rejected = runs["decision"]["evaluation"]
        self.assertTrue(rejected["initial_state_valid"])
        self.assertFalse(rejected["paired_initial_state_identical"])
        self.assertFalse(rejected["pass"])
        self.assertTrue(runs["llm"]["evaluation"]["pass"])
        self.assertTrue(runs["combined"]["evaluation"]["pass"])

    def test_recovered_inference_errors_are_distinct_from_process_errors(self):
        def launch(command, **kwargs):
            completed = self.launch(command, **kwargs)
            if self.calls[-1][1] == "llm":
                trace = self.calls[-1][2]
                rows = [json.loads(row) for row in trace.read_text().splitlines()]
                rows[-1]["result"]["inference_failures"] = 2
                _write_trace(trace, rows)
            return completed

        self.child.side_effect = launch
        self.assertEqual(self.run_one_task(), 2)
        result = self.results()["summary"]["llm"]
        self.assertEqual(result["runs"], 1)
        self.assertEqual(result["passed"], 0)
        self.assertEqual(result["process_errors"], 0)
        self.assertEqual(result["inference_failures_reported"], 2)
        self.assertEqual(result["incomplete_runs"], 0)

    def test_invalid_json_null_and_timing_preserve_failed_run_and_continue(self):
        original_output = self.output
        for invalid in ("json", "null", "timing"):
            with self.subTest(invalid=invalid):
                self.output = original_output.with_name(invalid)
                self.calls.clear()

                def launch(command, _invalid=invalid, **kwargs):
                    completed = self.launch(command, **kwargs)
                    if self.calls[-1][1] == "llm":
                        trace = self.calls[-1][2]
                        if _invalid == "json":
                            with trace.open("a") as stream:
                                stream.write("{not json\n")
                        elif _invalid == "null":
                            trace.write_text("null\n")
                        else:
                            rows = [
                                json.loads(row)
                                for row in trace.read_text().splitlines()
                            ]
                            rows[0]["inference_ms"] = None
                            _write_trace(trace, rows)
                    return completed

                self.child.side_effect = launch
                self.assertEqual(self.run_one_task(), 2)
                result = self.results()
                self.assertEqual(result["status"], "complete")
                self.assertEqual(len(result["runs"]), 3)
                broken, *others = result["runs"]
                self.assertFalse(broken["evaluation"]["pass"])
                self.assertTrue(broken["evaluation"]["violations"])
                self.assertTrue(all(run["evaluation"]["pass"] for run in others))
                self.assertEqual(result["summary"]["llm"]["runs"], 1)

    def test_change_during_last_episode_is_preserved_as_invalidated_matrix(self):
        def launch(command, **kwargs):
            completed = self.launch(command, **kwargs)
            if len(self.calls) == 3:
                self.llm_loader.return_value = replace(self.llm, model="changed-model")
            return completed

        self.child.side_effect = launch
        self.assertEqual(self.run_one_task(), 2)
        result = self.results()
        self.assertEqual(result["status"], "invalidated")
        self.assertEqual(len(result["runs"]), 3)
        self.assertFalse(result["runs"][-1]["evaluation"]["pass"])
        self.assertTrue(
            any(
                "changed during episode" in message
                for message in result["runs"][-1]["evaluation"]["violations"]
            )
        )

    def test_missing_initial_request_or_observation_preserves_failure_and_continues(
        self,
    ):
        original_output = self.output
        for missing in ("request", "observation"):
            with self.subTest(missing=missing):
                self.output = original_output.with_name("missing-" + missing)
                self.calls.clear()

                def launch(command, _missing=missing, **kwargs):
                    completed = self.launch(command, **kwargs)
                    if self.calls[-1][1] == "llm":
                        trace = self.calls[-1][2]
                        rows = [
                            json.loads(row) for row in trace.read_text().splitlines()
                        ]
                        if _missing == "request":
                            del rows[0]["request"]
                        else:
                            del rows[0]["request"]["observation"]
                        _write_trace(trace, rows)
                    return completed

                self.child.side_effect = launch
                self.assertEqual(self.run_one_task(), 2)
                result = self.results()
                self.assertEqual(result["status"], "complete")
                self.assertEqual(len(result["runs"]), 3)
                broken, *others = result["runs"]
                self.assertEqual(broken["process_exit_code"], 0)
                self.assertFalse(broken["evaluation"]["pass"])
                self.assertTrue(broken["evaluation"]["violations"])
                self.assertTrue((self.output / broken["trace"]).is_file())
                self.assertEqual(len(broken["trace_sha256"]), 64)
                self.assertTrue(all(run["evaluation"]["pass"] for run in others))
                self.assertEqual(result["summary"]["llm"]["runs"], 1)
                self.assertEqual(result["summary"]["llm"]["passed"], 0)

    def test_existing_output_is_rejected_without_overwriting_evidence(self):
        self.output.mkdir()
        sentinel = self.output / "results.json"
        sentinel.write_text("keep existing evidence\n")
        with self.assertRaises(SystemExit) as caught:
            self.run_one_task()
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(sentinel.read_text(), "keep existing evidence\n")
        self.child.assert_not_called()
        self.llm_loader.assert_not_called()


class ModelAggregateTests(unittest.TestCase):
    def test_means_are_weighted_by_recorded_samples_and_failures_stay_in_denominator(
        self,
    ):
        def run(*, passed, exit_code, complete, timings, failures=None):
            return {
                "mode": "llm",
                "task": "fixture",
                "process_exit_code": exit_code,
                "evaluation": {"pass": passed, "trace_complete": complete},
                "timings": timings,
                "inference_failures": failures,
            }

        result = evaluation.aggregate(
            [
                run(
                    passed=True,
                    exit_code=0,
                    complete=True,
                    timings={
                        "inference_ms": {"count": 1, "total": 1000, "mean": 1000},
                    },
                ),
                run(
                    passed=False,
                    exit_code=2,
                    complete=False,
                    failures=3,
                    timings={
                        "inference_ms": {"count": 9, "total": 900, "mean": 100},
                    },
                ),
                run(passed=False, exit_code=124, complete=False, timings={}),
            ]
        )["llm"]
        self.assertEqual(result["runs"], 3)
        self.assertEqual(result["passed"], 1)
        self.assertEqual(result["process_errors"], 2)
        self.assertEqual(result["incomplete_runs"], 2)
        self.assertEqual(result["inference_failures_reported"], 3)
        self.assertEqual(result["per_task"]["fixture"], {"runs": 3, "passed": 1})
        self.assertEqual(
            result["timings"]["inference_ms"], {"count": 10, "total": 1900, "mean": 190}
        )


if __name__ == "__main__":
    unittest.main()
