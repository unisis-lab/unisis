"""Tests for scene catalog discovery and P2 api/agent scene workflows."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from unisis import cli
from unisis.validation.scene_catalog import build_scene_catalog
from unisis.validation.workflow import (
    SceneWorkflowError,
    TaskInputSpec,
    build_or_resume_scene,
    finalize_scene_workspace,
    get_workspace_status,
    prepare_scene_repair,
    run_workspace_check,
    submit_scene_response,
)


def _run_cli(*argv: str) -> tuple[int, dict]:
    stdout = io.StringIO()
    with patch("sys.argv", ["unisis", *argv]), contextlib.redirect_stdout(stdout):
        code = cli.main()
    return code, json.loads(stdout.getvalue())


def _sample_scene_dict(*, box_z: float, fixed: bool = False, collision: bool | None = None, include_box: bool = True) -> dict:
    entities: list[dict] = [
        {"id": "floor", "type": "plane", "fixed": True, "position": [0.0, 0.0, 0.0]},
    ]
    if include_box:
        box: dict = {
            "id": "target_box",
            "type": "box",
            "size": [0.1, 0.1, 0.1],
            "position": [0.0, 0.0, box_z],
            "fixed": fixed,
        }
        if collision is not None:
            box["collision"] = collision
        entities.append(box)
    return {
        "schema": "unisis.validation/v1",
        "scene": {
            "sim_options": {"dt": 0.002, "gravity": [0.0, 0.0, -9.81]},
            "create_scene": {"show_viewer": False, "enable_unity_sync": False, "auto_build": False},
            "entities": entities,
            "sensors": [
                {
                    "scope": "scene",
                    "alias": "main_cam",
                    "config": {
                        "type": "camera",
                        "pos": [0.7, -0.7, 0.45],
                        "lookat": [0.0, 0.0, 0.05],
                        "res": [96, 72],
                        "fov": 50.0,
                    },
                }
            ],
        },
    }


class SceneCatalogTests(unittest.TestCase):
    def test_catalog_discovers_robot_presets_and_custom_assets_dir(self) -> None:
        robots = build_scene_catalog(kind="robots", query="franka")
        self.assertEqual(robots["schema"], "unisis.scene_catalog/v1")
        ids = {r["id"] for r in robots["robots"]}
        self.assertIn("franka", ids)
        self.assertIn("franka_emika_urdf", ids)
        all_robots = build_scene_catalog(kind="robots", limit=100)["robots"]
        for robot in all_robots:
            rel = robot.get("relative_path")
            if rel is not None:
                self.assertFalse(rel.startswith(".venv/"), f"Unexpected .venv path in catalog: {rel}")
                self.assertNotIn("site-packages", rel)

        repo_objects = build_scene_catalog(kind="objects", limit=20)["objects"]
        for obj in repo_objects:
            self.assertNotEqual(obj["category"], "assets")

        with tempfile.TemporaryDirectory() as tmp:
            assets_dir = Path(tmp)
            obj_file = assets_dir / "block.obj"
            obj_file.write_text(
                "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n",
                encoding="utf-8",
            )
            lfs_file = assets_dir / "pointer.glb"
            lfs_file.write_text(
                "version https://git-lfs.github.com/spec/v1\noid sha256:123\nsize 10\n",
                encoding="utf-8",
            )
            cat = build_scene_catalog(
                kind="objects",
                assets_dir=assets_dir,
                with_bounds=True,
            )
            by_id = {o["id"]: o for o in cat["objects"]}
            self.assertIn("block", by_id)
            self.assertFalse(by_id["block"]["is_lfs_pointer"])
            self.assertIn("pointer", by_id)
            self.assertTrue(by_id["pointer"]["is_lfs_pointer"])
            if "bounds_extents" in by_id["block"]:
                self.assertEqual(by_id["block"]["bounds_extents"], [0.1, 0.1, 0.1])

            missing_cat = build_scene_catalog(kind="objects", assets_dir=assets_dir / "does_not_exist")
            self.assertEqual(missing_cat["objects"], [])


class SceneWorkflowTests(unittest.TestCase):
    def test_agent_mode_full_repair_invariants_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            task = TaskInputSpec(
                prompt="Place a target_box resting cleanly on the ground floor.",
                required_entities=["floor", "target_box"],
                sim_backend="mujoco",
                steps=100,
                tolerance_m=0.05,
                require_cameras=False,
            )
            st1 = build_or_resume_scene(ws, task_input=task, backend="agent", max_rounds=3)
            self.assertEqual(st1["status"], "awaiting_response")
            self.assertFalse(st1["passed"])
            self.assertEqual(st1["backend"], "agent")
            self.assertEqual(st1["round"], 1)
            self.assertIsNotNone(st1["request_path"])

            # Input immutability guard
            with self.assertRaises(SceneWorkflowError) as conflict_ctx:
                build_or_resume_scene(
                    ws,
                    task_input=TaskInputSpec(prompt="Different prompt", sim_backend="mujoco"),
                    backend="agent",
                )
            self.assertEqual(conflict_ctx.exception.code, "input_conflict")

            # Cannot switch backend once locked
            with self.assertRaises(SceneWorkflowError) as backend_ctx:
                build_or_resume_scene(ws, backend="api")
            self.assertEqual(backend_ctx.exception.code, "backend_conflict")

            req1 = json.loads(Path(st1["request_path"]).read_text(encoding="utf-8"))

            # Wrong request_id rejected
            with self.assertRaises(SceneWorkflowError) as req_id_ctx:
                submit_scene_response(
                    ws,
                    response_payload={
                        "request_id": "wrong_id",
                        "scene": _sample_scene_dict(box_z=0.05),
                    },
                )
            self.assertEqual(req_id_ctx.exception.code, "request_id_mismatch")

            # Submit floating box in Round 1 -> build runs check and auto-prepares Round 2 repair request
            resp1 = _sample_scene_dict(box_z=0.7)
            submit_scene_response(
                ws,
                response_payload={"request_id": req1["request_id"], "scene": resp1},
            )
            st2_req = build_or_resume_scene(ws, backend="agent")
            self.assertEqual(st2_req["status"], "awaiting_response")
            self.assertFalse(st2_req["passed"])
            self.assertEqual(st2_req["round"], 2)
            req2 = json.loads(Path(st2_req["request_path"]).read_text(encoding="utf-8"))
            self.assertEqual(req2["stage"], "repair")
            self.assertEqual(req2["previous_check"]["passed"], False)

            # Anti-bypass check: flipping dynamic -> fixed rejected
            with self.assertRaises(SceneWorkflowError) as fix_cheat:
                submit_scene_response(
                    ws,
                    response_payload={
                        "request_id": req2["request_id"],
                        "scene": _sample_scene_dict(box_z=0.7, fixed=True),
                    },
                )
            self.assertEqual(fix_cheat.exception.code, "invariant_violation")

            # Anti-bypass check: disabling collision rejected
            with self.assertRaises(SceneWorkflowError) as col_cheat:
                submit_scene_response(
                    ws,
                    response_payload={
                        "request_id": req2["request_id"],
                        "scene": _sample_scene_dict(box_z=0.05, collision=False),
                    },
                )
            self.assertEqual(col_cheat.exception.code, "invariant_violation")

            # Anti-bypass check: dropping required entity rejected
            with self.assertRaises(SceneWorkflowError) as drop_cheat:
                submit_scene_response(
                    ws,
                    response_payload={
                        "request_id": req2["request_id"],
                        "scene": _sample_scene_dict(box_z=0.05, include_box=False),
                    },
                )
            self.assertEqual(drop_cheat.exception.code, "invariant_violation")

            # Anti-bypass check: gravity_compensation, robot=true, type=plane, and tiny dt rejected
            gc_scene = _sample_scene_dict(box_z=0.7)
            gc_scene["scene"]["entities"][1]["gravity_compensation"] = 1.0
            with self.assertRaises(SceneWorkflowError) as gc_cheat:
                submit_scene_response(
                    ws,
                    response_payload={"request_id": req2["request_id"], "scene": gc_scene},
                )
            self.assertEqual(gc_cheat.exception.code, "invariant_violation")

            robot_scene = _sample_scene_dict(box_z=0.7)
            robot_scene["scene"]["entities"][1]["robot"] = True
            with self.assertRaises(SceneWorkflowError) as robot_cheat:
                submit_scene_response(
                    ws,
                    response_payload={"request_id": req2["request_id"], "scene": robot_scene},
                )
            self.assertEqual(robot_cheat.exception.code, "invariant_violation")

            plane_scene = _sample_scene_dict(box_z=0.7)
            plane_scene["scene"]["entities"][1] = {"id": "target_box", "type": "plane", "position": [0, 0, 0]}
            with self.assertRaises(SceneWorkflowError) as plane_cheat:
                submit_scene_response(
                    ws,
                    response_payload={"request_id": req2["request_id"], "scene": plane_scene},
                )
            self.assertEqual(plane_cheat.exception.code, "invariant_violation")

            tiny_dt_scene = _sample_scene_dict(box_z=0.7)
            tiny_dt_scene["scene"]["sim_options"]["dt"] = 1e-6
            with self.assertRaises(SceneWorkflowError) as dt_cheat:
                submit_scene_response(
                    ws,
                    response_payload={"request_id": req2["request_id"], "scene": tiny_dt_scene},
                )
            self.assertEqual(dt_cheat.exception.code, "invariant_violation")

            weak_g_scene = _sample_scene_dict(box_z=0.7)
            weak_g_scene["scene"]["sim_options"]["gravity"] = [0.0, 0.0, -0.1]
            with self.assertRaises(SceneWorkflowError) as weak_g_cheat:
                submit_scene_response(
                    ws,
                    response_payload={"request_id": req2["request_id"], "scene": weak_g_scene},
                )
            self.assertEqual(weak_g_cheat.exception.code, "invariant_violation")

            inv_g_scene = _sample_scene_dict(box_z=0.7)
            inv_g_scene["scene"]["sim_options"]["gravity"] = [0.0, 0.0, 9.81]
            with self.assertRaises(SceneWorkflowError) as inv_g_cheat:
                submit_scene_response(
                    ws,
                    response_payload={"request_id": req2["request_id"], "scene": inv_g_scene},
                )
            self.assertEqual(inv_g_cheat.exception.code, "invariant_violation")

            # Anti-bypass check: path traversal outside workspace/repo rejected
            bad_path_scene = _sample_scene_dict(box_z=0.05)
            bad_path_scene["scene"]["entities"].append(
                {"id": "evil", "type": "mesh", "file": "../../../../etc/passwd", "position": [0, 0, 0]}
            )
            with self.assertRaises(SceneWorkflowError) as path_cheat:
                submit_scene_response(
                    ws,
                    response_payload={"request_id": req2["request_id"], "scene": bad_path_scene},
                )
            self.assertEqual(path_cheat.exception.code, "unsafe_path")

            # Valid repair in Round 2 -> grounded box passes check
            submit_scene_response(
                ws,
                response_payload={
                    "request_id": req2["request_id"],
                    "scene": _sample_scene_dict(box_z=0.05),
                },
            )
            st2_pass = build_or_resume_scene(ws, backend="agent")
            self.assertEqual(st2_pass["status"], "passed")
            self.assertTrue(st2_pass["passed"])
            self.assertEqual(st2_pass["next_action"], "finalize")

            # Tampering post-check invalidates status and blocks finalize
            round2_scene = Path(st2_pass["scene_path"])
            original_yaml = round2_scene.read_text(encoding="utf-8")
            round2_scene.write_text(original_yaml + "# tampered\n", encoding="utf-8")
            tampered_status = get_workspace_status(ws)
            self.assertFalse(tampered_status["passed"])
            self.assertEqual(tampered_status["status"], "failed")
            self.assertEqual(tampered_status["error"]["code"], "evidence_mismatch")
            with self.assertRaises(SceneWorkflowError) as fin_tamper:
                finalize_scene_workspace(ws)
            self.assertEqual(fin_tamper.exception.code, "evidence_mismatch")

            # Restore verified YAML, then test tampering check/physics_check.json and check/scene_check.json
            round2_scene.write_text(original_yaml, encoding="utf-8")
            phys_file = Path(st2_pass["check_path"]).parent / "physics_check.json"
            orig_phys = phys_file.read_text(encoding="utf-8")
            phys_file.write_text(orig_phys + "\n", encoding="utf-8")
            self.assertEqual(get_workspace_status(ws)["error"]["code"], "evidence_mismatch")
            phys_file.write_text(orig_phys, encoding="utf-8")

            chk_file = Path(st2_pass["check_path"])
            orig_chk = chk_file.read_text(encoding="utf-8")
            chk_file.write_text(orig_chk + "\n", encoding="utf-8")
            self.assertEqual(get_workspace_status(ws)["error"]["code"], "evidence_mismatch")
            with self.assertRaises(SceneWorkflowError) as chk_tamper:
                finalize_scene_workspace(ws)
            self.assertEqual(chk_tamper.exception.code, "evidence_mismatch")
            chk_file.write_text(orig_chk, encoding="utf-8")

            # Finalize succeeds cleanly when all evidence is intact
            final_st = finalize_scene_workspace(ws)
            self.assertEqual(final_st["status"], "finalized")
            self.assertTrue(final_st["passed"])
            self.assertEqual(final_st["next_action"], "none")
            final_yaml = Path(final_st["final_path"])
            self.assertTrue(final_yaml.is_file())
            self.assertEqual(final_yaml.read_text(encoding="utf-8"), original_yaml)

    def test_api_mode_autonomous_two_round_repair_with_mock_llm(self) -> None:
        fake_cfg = SimpleNamespace(
            api_key="test-key",
            base_url="http://127.0.0.1:9999/v1",
            model="mock-scene-model",
            timeout_s=5.0,
            max_retries=0,
            max_tokens=None,
            extra_body=None,
        )
        call_count = {"n": 0}

        def _fake_chat(**kwargs):
            call_count["n"] += 1
            user_doc = json.loads(kwargs["user"])
            req_id = user_doc["request_id"]
            if call_count["n"] == 1:
                scene = _sample_scene_dict(box_z=0.7)
            else:
                scene = _sample_scene_dict(box_z=0.05)
            return json.dumps({"request_id": req_id, "scene": scene})

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "api_ws"
            task = TaskInputSpec(
                prompt="Put target_box on the ground plane.",
                required_entities=["floor", "target_box"],
                sim_backend="mujoco",
                steps=100,
            )
            with (
                patch("unisis.validation.workflow.runner.LLMConfig.from_env", return_value=fake_cfg),
                patch("unisis.validation.workflow.runner._call_llm_raw", side_effect=_fake_chat),
            ):
                final_st = build_or_resume_scene(ws, task_input=task, backend="api", max_rounds=3)

            self.assertEqual(call_count["n"], 2)
            self.assertEqual(final_st["status"], "finalized")
            self.assertTrue(final_st["passed"])
            self.assertEqual(final_st["round"], 2)
            self.assertTrue(Path(final_st["final_path"]).is_file())

    def test_api_mode_retries_invalid_response_and_invariant_violation_with_feedback(self) -> None:
        fake_cfg = SimpleNamespace(
            api_key="test-key",
            base_url="http://127.0.0.1:9999/v1",
            model="mock-scene-model",
            timeout_s=5.0,
            max_retries=0,
            max_tokens=None,
            extra_body=None,
        )
        call_count = {"n": 0}
        seen_rejections: list[str] = []

        def _fake_chat(**kwargs):
            call_count["n"] += 1
            user_doc = json.loads(kwargs["user"])
            rej = user_doc.get("previous_attempt_rejection")
            if isinstance(rej, dict):
                seen_rejections.append(str(rej["code"]))
            req_id = user_doc["request_id"]
            if call_count["n"] == 1:
                return "not valid json"
            if call_count["n"] == 2:
                scene = _sample_scene_dict(box_z=0.7)
            elif call_count["n"] == 3:
                scene = _sample_scene_dict(box_z=0.7, fixed=True)
            else:
                scene = _sample_scene_dict(box_z=0.05)
            return json.dumps({"request_id": req_id, "scene": scene})

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "api_retry_ws"
            task = TaskInputSpec(
                prompt="Put target_box on the ground plane.",
                required_entities=["floor", "target_box"],
                sim_backend="mujoco",
                steps=100,
            )
            with (
                patch("unisis.validation.workflow.runner.LLMConfig.from_env", return_value=fake_cfg),
                patch("unisis.validation.workflow.runner._call_llm_raw", side_effect=_fake_chat),
            ):
                final_st = build_or_resume_scene(ws, task_input=task, backend="api", max_rounds=3)

            self.assertEqual(call_count["n"], 4)
            self.assertEqual(seen_rejections, ["llm_response_invalid", "invariant_violation"])
            self.assertEqual(final_st["status"], "finalized")
            self.assertTrue(final_st["passed"])
            self.assertEqual(final_st["round"], 2)

    def test_stepwise_check_and_prepare_scene_repair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "step_ws"
            task = TaskInputSpec(
                prompt="Stepwise repair test",
                required_entities=["floor", "target_box"],
                sim_backend="mujoco",
                steps=100,
            )
            st1 = build_or_resume_scene(ws, task_input=task, backend="agent", max_rounds=2)
            req1 = json.loads(Path(st1["request_path"]).read_text(encoding="utf-8"))
            submit_scene_response(
                ws,
                response_payload={"request_id": req1["request_id"], "scene": _sample_scene_dict(box_z=0.7)},
            )
            chk1 = run_workspace_check(ws)
            self.assertEqual(chk1["status"], "needs_repair")
            self.assertEqual(chk1["next_action"], "repair")
            st2 = prepare_scene_repair(ws)
            self.assertEqual(st2["status"], "awaiting_response")
            self.assertEqual(st2["round"], 2)

    def test_static_only_workflow_cannot_finalize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "static_ws"
            task = TaskInputSpec(
                prompt="Static check must not unlock finalization",
                required_entities=["floor", "target_box"],
                sim_backend="mujoco",
                steps=80,
            )
            st1 = build_or_resume_scene(ws, task_input=task, backend="agent", static_only=True)
            req1 = json.loads(Path(st1["request_path"]).read_text(encoding="utf-8"))
            submit_scene_response(
                ws,
                response_payload={
                    "request_id": req1["request_id"],
                    "scene": _sample_scene_dict(box_z=2.0),
                },
            )
            st_static = build_or_resume_scene(ws, backend="agent", static_only=True)
            self.assertEqual(st_static["status"], "static_passed")
            self.assertFalse(st_static["passed"])
            self.assertEqual(st_static["next_action"], "check")
            with self.assertRaises(SceneWorkflowError) as fin_err:
                finalize_scene_workspace(ws)
            self.assertEqual(fin_err.exception.code, "invalid_state")

    def test_cli_scene_catalog_check_and_workflow_end_to_end(self) -> None:
        code_cap, cap = _run_cli("capabilities")
        self.assertEqual(code_cap, 0)
        self.assertIn("unisis-scene", cap["agent_skills"])
        self.assertIn("scene_check", cap)
        self.assertIn("scene_catalog", cap)
        self.assertIn("scene_workflow", cap)

        code_cat, cat = _run_cli("scene", "catalog", "--kind", "robots", "--query", "franka", "--limit", "5")
        self.assertEqual(code_cat, 0)
        self.assertTrue(any(r["id"] == "franka" for r in cat["robots"]))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_yaml = root / "scene.yaml"
            import yaml

            scene_yaml.write_text(
                yaml.safe_dump(_sample_scene_dict(box_z=0.05), sort_keys=False),
                encoding="utf-8",
            )
            code_chk, chk = _run_cli("scene", "check", str(scene_yaml), "--static-only")
            self.assertEqual(code_chk, 0)
            self.assertTrue(chk["passed"])
            self.assertTrue(chk["physics_skipped"])

            ws = root / "cli_ws"
            code_b1, b1 = _run_cli(
                "scene",
                "build",
                "--output",
                str(ws),
                "--prompt",
                "Grounded box on floor",
                "--backend",
                "agent",
                "--sim-backend",
                "mujoco",
                "--steps",
                "40",
            )
            self.assertEqual(code_b1, 0)
            self.assertEqual(b1["status"], "awaiting_response")

            req_doc = json.loads(Path(b1["request_path"]).read_text(encoding="utf-8"))
            resp_path = root / "resp.json"
            resp_path.write_text(
                json.dumps({"request_id": req_doc["request_id"], "scene": _sample_scene_dict(box_z=0.05)}),
                encoding="utf-8",
            )
            code_r1, r1 = _run_cli("scene", "respond", "--output", str(ws), "--response", str(resp_path))
            self.assertEqual(code_r1, 0)
            self.assertEqual(r1["status"], "ready_to_check")

            code_b2, b2 = _run_cli("scene", "build", "--output", str(ws))
            self.assertEqual(code_b2, 0)
            self.assertEqual(b2["status"], "passed")
            self.assertTrue(b2["passed"])

            code_fin, fin = _run_cli("scene", "finalize", "--output", str(ws))
            self.assertEqual(code_fin, 0)
            self.assertEqual(fin["status"], "finalized")
            self.assertTrue(fin["passed"])

            code_st, st = _run_cli("scene", "status", "--output", str(ws))
            self.assertEqual(code_st, 0)
            self.assertEqual(st["status"], "finalized")

    def test_cli_lightweight_import_without_simulation_or_openai(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_yaml = root / "scene.yaml"
            import yaml

            scene_yaml.write_text(
                yaml.safe_dump(_sample_scene_dict(box_z=0.05), sort_keys=False),
                encoding="utf-8",
            )
            script = f"""
import contextlib, io, json, sys
from unittest.mock import patch
for mod in ('openai', 'torch', 'genesis', 'mujoco', 'newton', 'trimesh', 'PIL', 'cv2'):
    sys.modules[mod] = None
from unisis import cli
for argv in (
    ['unisis', 'scene', 'catalog', '--kind', 'robots', '--limit', '2'],
    ['unisis', 'scene', 'check', {str(scene_yaml)!r}, '--static-only'],
    ['unisis', 'scene', 'build', '--output', {str(root / 'ws')!r}, '--prompt', 'Box', '--backend', 'agent'],
):
    buf = io.StringIO()
    with patch('sys.argv', argv), contextlib.redirect_stdout(buf):
        rc = cli.main()
    assert rc == 0, (argv, rc, buf.getvalue())
    json.loads(buf.getvalue())
print('LIGHTWEIGHT_OK')
"""
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("LIGHTWEIGHT_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
