"""Automated tests for the Unisis value-aligned examples."""

from __future__ import annotations

import contextlib
import importlib
import io
import math
import socket
import unittest
from pathlib import Path

import numpy as np

from examples.agent.cli_control_plane import run_cli_json
from examples.basic.cross_backend_parity import summarize_parity
from examples.policies.json_rpc_closed_loop import (
    TARGET_QPOS,
    FrankaJointReachPolicy,
    make_obs_to_batch,
)
from examples.teleop.agentic.ai.actions import ACTION_DESCRIPTIONS
from examples.teleop.agentic.custom_decision_backend import RuleDecisionBackend
from examples.teleop.agentic.task_suite import INITIAL_OBJECT, INITIAL_TCP, TASKS
from unisis.cli_inspect import validate_scene_file
from unisis.policies.json_rpc.client import RemotePolicyClient
from unisis.policies.json_rpc.server import run_async_inference_server
from unisis.teleop.contracts import DecisionRequest, ObjectObservation, SceneObservation
from unisis.validation import ValidationEngine

REPO_ROOT = Path(__file__).resolve().parents[1]

VALUE_EXAMPLES = (
    "examples.basic.cross_backend_parity",
    "examples.validation.validate_safety_rules",
    "examples.agent.cli_control_plane",
    "examples.agent.primitive_plan_demo",
    "examples.policies.json_rpc_closed_loop",
    "examples.teleop.agentic.custom_decision_backend",
    "examples.basic.soft_body_flex",
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ValueExampleParserTests(unittest.TestCase):
    def test_parsers_default_headless_and_opt_in_viewer_or_client(self) -> None:
        for mod_name in VALUE_EXAMPLES:
            with self.subTest(module=mod_name):
                mod = importlib.import_module(mod_name)
                parser = mod.build_parser()
                args = parser.parse_args([])
                if hasattr(args, "vis"):
                    self.assertFalse(args.vis)
                    self.assertTrue(parser.parse_args(["-v"]).vis)
                if hasattr(args, "client"):
                    self.assertFalse(args.client)
                    self.assertTrue(parser.parse_args(["--client"]).client)
                    self.assertFalse(parser.parse_args(["--no-client"]).client)
                if hasattr(args, "backend"):
                    self.assertEqual(args.backend, "g")

    def test_validation_example_rejects_unsupported_newton_backend(self) -> None:
        mod = importlib.import_module("examples.validation.validate_safety_rules")
        parser = mod.build_parser()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            parser.parse_args(["-b", "n"])
        self.assertEqual(exc.exception.code, 2)


class ValidationBundleTests(unittest.TestCase):
    def test_lift_safety_bundle_passes_static_validation_and_loads(self) -> None:
        bundle = REPO_ROOT / "examples/validation/lift_safety_bundle.yaml"
        res = validate_scene_file(bundle)
        self.assertTrue(res["valid"])
        self.assertTrue(res["has_scene"])
        self.assertTrue(res["has_task"])
        self.assertEqual(res["missing_files"], [])
        self.assertEqual(res["task_name"], "lift_container_safely")

        engine = ValidationEngine.from_yaml(bundle)
        self.assertEqual(engine.task.tracked_entity_id, "cup_target")
        self.assertEqual([s.name for s in engine.task.stages], ["stable_lift"])


class CrossBackendParitySummaryTests(unittest.TestCase):
    def test_summarize_parity_passes_on_matching_backends(self) -> None:
        rows = [
            {
                "ok": True,
                "backend": "genesis",
                "ee_pos": [0.45, 0.12, 0.35],
                "ik_error_m": 0.004,
                "cube_pos": [0.5, -0.15, 0.025],
                "cube_rest_z_m": 0.025,
            },
            {
                "ok": True,
                "backend": "mujoco",
                "ee_pos": [0.451, 0.119, 0.351],
                "ik_error_m": 0.005,
                "cube_pos": [0.5, -0.15, 0.026],
                "cube_rest_z_m": 0.026,
            },
        ]
        summary = summarize_parity(rows, ee_tol_m=0.025, cube_z_tol_m=0.015)
        self.assertTrue(summary["passed"])
        self.assertLess(summary["max_ee_pairwise_diff_m"], 0.01)
        self.assertAlmostEqual(summary["max_cube_z_pairwise_diff_m"], 0.001, places=6)

    def test_summarize_parity_fails_on_drift_bad_cube_or_error(self) -> None:
        drift_rows = [
            {
                "ok": True,
                "backend": "genesis",
                "ee_pos": [0.45, 0.12, 0.35],
                "ik_error_m": 0.004,
                "cube_pos": [0.5, -0.15, 0.025],
                "cube_rest_z_m": 0.025,
            },
            {
                "ok": True,
                "backend": "newton",
                "ee_pos": [0.49, 0.12, 0.35],
                "ik_error_m": 0.04,
                "cube_pos": [0.5, -0.15, 0.025],
                "cube_rest_z_m": 0.025,
            },
        ]
        self.assertFalse(
            summarize_parity(drift_rows, ee_tol_m=0.025, cube_z_tol_m=0.015)["passed"]
        )
        bad_cube = [
            {
                "ok": True,
                "backend": "mujoco",
                "ee_pos": [0.45, 0.12, 0.35],
                "ik_error_m": 0.003,
                "cube_pos": [0.5, -0.15, 0.08],
                "cube_rest_z_m": 0.08,
            }
        ]
        self.assertFalse(
            summarize_parity(bad_cube, ee_tol_m=0.025, cube_z_tol_m=0.015)["passed"]
        )
        failed = [{"ok": False, "backend": "newton", "error": "boom"}]
        self.assertFalse(
            summarize_parity(failed, ee_tol_m=0.025, cube_z_tol_m=0.015)["passed"]
        )


class JsonRpcRoundTripTests(unittest.TestCase):
    def test_local_json_rpc_policy_server_converges_toward_target(self) -> None:
        port = _free_port()
        server = run_async_inference_server(
            policy=FrankaJointReachPolicy(),
            obs_to_batch=make_obs_to_batch(require_image=False),
            host="127.0.0.1",
            port=port,
        )
        client = RemotePolicyClient("127.0.0.1", port)
        try:
            self.assertTrue(client.ready(timeout=5.0))
            initial = np.zeros(9, dtype=np.float32)
            action = np.asarray(
                client.get_action(
                    {
                        "observation.state": initial.tolist(),
                        "task": "Move Franka to target joint configuration",
                    }
                ),
                dtype=np.float32,
            )
            self.assertEqual(action.shape, (9,))
            self.assertLess(
                float(np.linalg.norm(TARGET_QPOS - action)),
                float(np.linalg.norm(TARGET_QPOS - initial)),
            )
        finally:
            client.close()
            server.stop(1).wait()


class CustomDecisionBackendTests(unittest.TestCase):
    def test_rule_backend_outputs_valid_actions_for_all_frozen_tasks(self) -> None:
        obs = SceneObservation(
            end_effector_position=INITIAL_TCP,
            end_effector_orientation=(1.0, 0.0, 0.0, 0.0),
            tcp_position=INITIAL_TCP,
            gripper_opening_m=0.08,
            objects=(
                ObjectObservation(
                    name="wood_block",
                    kind="box",
                    position=INITIAL_OBJECT,
                    orientation=(1.0, 0.0, 0.0, 0.0),
                ),
            ),
        )
        for task in TASKS:
            with self.subTest(task=task.name):
                backend = RuleDecisionBackend(task.name)
                dec = backend.decide(
                    DecisionRequest(
                        task=task.prompt,
                        observation=obs,
                        actions=ACTION_DESCRIPTIONS,
                    )
                )
                self.assertIn(dec.action_id, ACTION_DESCRIPTIONS)
                self.assertAlmostEqual(sum(dec.probabilities.values()), 1.0, places=6)
                self.assertEqual(dec.probabilities[dec.action_id], 1.0)
                self.assertTrue(math.isfinite(dec.confidence or 0.0))


class CliControlPlaneHelperTests(unittest.TestCase):
    def test_capabilities_and_workflow_error_json_contract(self) -> None:
        rc, cap, _ = run_cli_json(["capabilities"])
        self.assertEqual(rc, 0)
        self.assertIn("simulation_backends", cap)
        self.assertIn("synthesis_primitives", cap)

        rc_err, err_payload, _ = run_cli_json(
            ["validate", "--kind", "eval", "--config", "-", "--set", "bad_override"],
            stdin_text="{}",
        )
        self.assertEqual(rc_err, 2)
        self.assertEqual(err_payload["error"]["code"], "invalid_input")
        self.assertEqual(err_payload["error"]["stage"], "config.override")


if __name__ == "__main__":
    unittest.main()
