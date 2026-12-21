"""Agent-native CLI capabilities, diagnostics, scene/primitive inspection, and preflight tests."""

from __future__ import annotations

import contextlib
import importlib.machinery
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from unisis import cli
from unisis.workflows.collection.config import NativeCollectConfig
from unisis.workflows.runs import Run
from unisis.workflows.tasks.base import TaskContract


def _run_cli(*argv: str, stdin_text: str | None = None) -> tuple[int, dict]:
    stdout = io.StringIO()
    with patch("sys.argv", ["unisis", *argv]), contextlib.redirect_stdout(stdout):
        if stdin_text is not None:
            with patch("sys.stdin", io.StringIO(stdin_text)):
                code = cli.main()
        else:
            code = cli.main()
    return code, json.loads(stdout.getvalue())


class AgenticCliTests(unittest.TestCase):
    def test_capabilities_exposes_skills_and_scene_validation(self):
        code, payload = _run_cli("capabilities")
        self.assertEqual(code, 0)
        self.assertIn("scene_validation", payload)
        self.assertNotIn("scene_generation", payload["builtin_unsupported"])
        skills = payload["agent_skills"]
        for name in (
            "unisis-setup",
            "unisis-simulation",
            "unisis-synthesis",
            "unisis-workflows",
        ):
            self.assertIn(name, skills)
            self.assertTrue(skills[name]["description"])
            self.assertTrue(skills[name]["path"].endswith("SKILL.md"))

    def test_doctor_redacts_secrets_and_warns_on_exported_uv_project_env(self):
        with patch.dict(
            os.environ,
            {
                "UNISIS_LLM_API_KEY": "sk-secret-test-key",
                "UNISIS_LLM_BASE_URL": "http://127.0.0.1:8000/v1",
                "UNISIS_LLM_MODEL": "test-model",
                "UV_PROJECT_ENVIRONMENT": "/tmp/custom-venv",
            },
        ):
            code, payload = _run_cli("doctor")
        self.assertEqual(code, 0)
        raw_text = json.dumps(payload)
        self.assertNotIn("sk-secret-test-key", raw_text)
        self.assertTrue(payload["llm"]["configured"])
        self.assertEqual(payload["llm"]["model"], "test-model")
        self.assertTrue(
            any("UV_PROJECT_ENVIRONMENT" in w for w in payload["environment"]["warnings"])
        )

    def test_primitives_listing_lookup_and_unknown_error(self):
        code, payload = _run_cli("primitives")
        self.assertEqual(code, 0)
        self.assertEqual(payload["count"], 8)
        self.assertIn("grasp_object{", payload["compact_schema"])

        code_one, one = _run_cli("primitives", "--name", "grasp_object")
        self.assertEqual(code_one, 0)
        self.assertEqual(one["primitive"]["name"], "grasp_object")
        self.assertIn("object_name", one["primitive"]["params"])

        code_bad, bad = _run_cli("primitives", "--name", "nonexistent")
        self.assertEqual(code_bad, 2)
        self.assertEqual(bad["error"]["code"], "invalid_input")

    def test_scene_validate_valid_and_invalid_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid_yaml = Path(tmp) / "valid.yaml"
            valid_yaml.write_text(
                "\n".join(
                    [
                        "schema: unisis.validation/v1",
                        "scene:",
                        "  entities:",
                        "    - id: cube",
                        "      type: box",
                        "      size: [0.05, 0.05, 0.05]",
                        "task:",
                        "  name: noop",
                        "  signals: {}",
                        "  stages: []",
                        "  success: {all: []}",
                    ]
                ),
                encoding="utf-8",
            )
            code, payload = _run_cli("scene", "validate", str(valid_yaml))
            self.assertEqual(code, 0)
            self.assertTrue(payload["valid"])
            self.assertTrue(payload["has_scene"])
            self.assertGreaterEqual(payload["entity_count"], 1)

            bad_yaml = Path(tmp) / "bad.yaml"
            bad_yaml.write_text("scene: [not_a_mapping]\n", encoding="utf-8")
            code_bad, err = _run_cli("scene", "validate", str(bad_yaml))
            self.assertEqual(code_bad, 2)
            self.assertEqual(err["error"]["code"], "invalid_scene")

        assets_dir = Path("assets")
        if assets_dir.is_dir() and any(assets_dir.iterdir()):
            code_lab, lab_payload = _run_cli("scene", "validate", "examples/lab/franka_0_cube.yaml")
            self.assertEqual(code_lab, 0)
            self.assertTrue(lab_payload["valid"])
            self.assertGreaterEqual(lab_payload["entity_count"], 1)

    def test_validate_stdin_overrides_and_preflight(self):
        contract = TaskContract(
            robot="mock",
            control_mode="position",
            action_names=("joint",),
            action_units=("rad",),
            action_low=(-1,),
            action_high=(1,),
            control_hz=20,
            state_names=("joint",),
            cameras={},
            language_required=False,
        ).model_dump(mode="json")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_dataset = root / "missing_dataset"
            train_cfg = {
                "dataset": str(missing_dataset),
                "checkpoint": {
                    "provider": "lerobot",
                    "path": str(root / "ckpt"),
                    "contract": contract,
                },
                "steps": 5,
            }
            code, payload = _run_cli(
                "validate",
                "--kind",
                "train",
                "--config",
                "-",
                "--set",
                "steps=25",
                stdin_text=json.dumps(train_cfg),
            )
            self.assertEqual(code, 0)
            self.assertTrue(payload["valid"])
            self.assertEqual(payload["config"]["steps"], 25)

            code_ds, err_ds = _run_cli(
                "validate",
                "--kind",
                "train",
                "--config",
                "-",
                "--preflight",
                stdin_text=json.dumps(train_cfg),
            )
            self.assertEqual(code_ds, 2)
            self.assertEqual(err_ds["error"]["code"], "invalid_dataset")

            existing_dir = root / "existing_run"
            existing_dir.mkdir()
            eval_cfg = {
                "task": {"options": {}},
                "policy": {"path": "/unused", "contract": contract},
                "trials": [{"seed": 0}],
            }
            code_dir, err_dir = _run_cli(
                "validate",
                "--kind",
                "eval",
                "--config",
                "-",
                "--preflight",
                "--run-dir",
                str(existing_dir),
                stdin_text=json.dumps(eval_cfg),
            )
            self.assertEqual(code_dir, 2)
            self.assertEqual(err_dir["error"]["code"], "output_exists")

            code_rt, err_rt = _run_cli(
                "validate",
                "--kind",
                "eval",
                "--config",
                "-",
                "--preflight",
                "--runtime",
                "nonexistent_profile",
                stdin_text=json.dumps(eval_cfg),
            )
            self.assertEqual(code_rt, 2)
            self.assertEqual(err_rt["error"]["code"], "runtime_unavailable")

    def test_run_events_empty_and_tail(self):
        contract = TaskContract(
            robot="mock",
            control_mode="position",
            action_names=("joint",),
            action_units=("rad",),
            action_low=(-1,),
            action_high=(1,),
            control_hz=20,
            state_names=("joint",),
            cameras={},
            language_required=False,
        )
        cfg = NativeCollectConfig.model_validate(
            {
                "task": {"options": {}},
                "policy": {"path": "/unused", "contract": contract.model_dump()},
                "trials": [{"seed": 0}],
                "video": {"mode": "none"},
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with Run(run_dir, "collect", cfg) as run:
                code_empty, empty = _run_cli("run", "events", str(run_dir))
                self.assertEqual(code_empty, 0)
                self.assertEqual(empty["events"], [])
                run.event(stage="reset", trial=0)
                run.event(stage="step", step=1)
                run.event(stage="done", success=True)
            code_tail, tailed = _run_cli("run", "events", str(run_dir), "--tail", "2")
            self.assertEqual(code_tail, 0)
            self.assertEqual(tailed["total_events"], 3)
            self.assertEqual([e["stage"] for e in tailed["events"]], ["step", "done"])

    def test_lightweight_cli_commands_work_without_simulation_or_openai(self):
        blocked = {
            "torch",
            "scipy",
            "trimesh",
            "PIL",
            "openai",
            "cv2",
            "mediapipe",
            "genesis",
            "mujoco",
            "mink",
            "onnxruntime",
            "imgui_bundle",
            "lerobot",
            "newton",
            "warp",
            "pxr",
            "rerun",
        }
        clear_prefixes = (
            "unisis.synthesis",
            "unisis.validation",
            "unisis.utils.llm_client",
            "unisis.engine.unisis",
        )
        saved_modules = {
            name: mod
            for name, mod in list(sys.modules.items())
            if name in clear_prefixes
            or any(name.startswith(f"{prefix}.") for prefix in clear_prefixes)
        }
        orig_find_spec = importlib.machinery.PathFinder.find_spec

        @classmethod
        def _blocked_find_spec(cls, fullname, path=None, target=None):
            if fullname.split(".")[0] in blocked:
                return None
            return orig_find_spec(fullname, path, target)

        try:
            for name in saved_modules:
                sys.modules.pop(name, None)
            with (
                patch.object(
                    importlib.machinery.PathFinder, "find_spec", _blocked_find_spec
                ),
                tempfile.TemporaryDirectory() as tmp,
            ):
                valid_yaml = Path(tmp) / "valid.yaml"
                valid_yaml.write_text(
                    "\n".join(
                        [
                            "schema: unisis.validation/v1",
                            "scene:",
                            "  entities:",
                            "    - id: cube",
                            "      type: box",
                            "      size: [0.05, 0.05, 0.05]",
                            "task:",
                            "  name: noop",
                            "  signals: {}",
                            "  stages: []",
                            "  success: {all: []}",
                        ]
                    ),
                    encoding="utf-8",
                )
                for argv in (
                    ("capabilities",),
                    ("doctor",),
                    ("primitives",),
                    ("scene", "validate", str(valid_yaml)),
                ):
                    code, payload = _run_cli(*argv)
                    self.assertEqual(code, 0, f"{argv} failed: {payload}")
        finally:
            for name in list(sys.modules):
                if name in clear_prefixes or any(
                    name.startswith(f"{prefix}.") for prefix in clear_prefixes
                ):
                    sys.modules.pop(name, None)
            sys.modules.update(saved_modules)


if __name__ == "__main__":
    unittest.main()
