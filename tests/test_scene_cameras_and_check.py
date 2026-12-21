"""Tests for native scope: scene cameras, general scene contract, static checks, and cross-backend scene check."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from unisis import Unisis
from unisis.engine.config import Device, FrameSource
from unisis.synthesis import BaseEnvConfig, UnisisBaseEnv
from unisis.validation.scene import materialize_scene, normalize_scene_sensor_entry
from unisis.validation.scene_check import check_scene
from unisis.validation.scene_check_static import run_static_scene_validation
from unisis.validation.scene_contract_general import (
    is_robot_like_entity,
    validate_general_scene,
)
from unisis.validation.spec import SceneSpec


def _write_unit_cube_obj(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "v -0.05 -0.05 -0.05",
                "v  0.05 -0.05 -0.05",
                "v  0.05  0.05 -0.05",
                "v -0.05  0.05 -0.05",
                "v -0.05 -0.05  0.05",
                "v  0.05 -0.05  0.05",
                "v  0.05  0.05  0.05",
                "v -0.05  0.05  0.05",
                "f 1 2 3 4",
                "f 5 6 7 8",
                "f 1 2 6 5",
                "f 2 3 7 6",
                "f 3 4 8 7",
                "f 4 1 5 8",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _grounded_box_yaml(*, with_camera: bool = True, box_z: float = 0.05) -> str:
    lines = [
        "schema: unisis.validation/v1",
        "scene:",
        "  sim_options:",
        "    dt: 0.002",
        "    gravity: [0.0, 0.0, -9.81]",
        "  create_scene:",
        "    show_viewer: false",
        "    enable_unity_sync: false",
        "    auto_build: false",
        "  entities:",
        "    - id: floor",
        "      type: plane",
        "      fixed: true",
        "      position: [0.0, 0.0, 0.0]",
        "    - id: crate",
        "      type: box",
        "      size: [0.1, 0.1, 0.1]",
        f"      position: [0.0, 0.0, {box_z}]",
        "      fixed: false",
        "      surface_color: [0.85, 0.25, 0.15]",
    ]
    if with_camera:
        lines.extend(
            [
                "  sensors:",
                "    - scope: scene",
                "      alias: front_view",
                "      config:",
                "        type: camera",
                "        pos: [0.6, -0.6, 0.4]",
                "        lookat: [0.0, 0.0, 0.05]",
                "        up: [0.0, 0.0, 1.0]",
                "        res: [160, 120]",
                "        fov: 50.0",
                "        output: [rgb]",
            ]
        )
    return "\n".join(lines) + "\n"


class SceneCameraAndContractTests(unittest.TestCase):
    def test_normalize_scene_sensor_entry_modes_and_validation(self) -> None:
        scope, eid, alias, cfg = normalize_scene_sensor_entry(
            {
                "scope": "scene",
                "alias": "overview",
                "config": {"pos": [1.0, -1.0, 1.0], "lookat": [0.0, 0.0, 0.0]},
            },
            0,
        )
        self.assertEqual(scope, "scene")
        self.assertIsNone(eid)
        self.assertEqual(alias, "overview")
        self.assertEqual(cfg["type"], "camera")

        scope2, eid2, alias2, _cfg2 = normalize_scene_sensor_entry(
            {"entity_id": "franka", "alias": "wrist", "config": {"type": "camera", "link": "hand"}},
            1,
        )
        self.assertEqual((scope2, eid2, alias2), ("entity", "franka", "wrist"))

        with self.assertRaises(ValueError):
            normalize_scene_sensor_entry(
                {"scope": "scene", "entity_id": "franka", "config": {"type": "camera"}},
                0,
            )
        with self.assertRaises(ValueError):
            normalize_scene_sensor_entry(
                {"scope": "scene", "config": {"type": "tactile"}},
                0,
            )
        with self.assertRaises(ValueError):
            normalize_scene_sensor_entry({"config": {"type": "camera"}}, 0)

    def test_validate_general_scene_catches_common_mistakes(self) -> None:
        bad_scene = {
            "camera": {"pos": [1, 2, 3]},
            "sim_options": {"timestep": 0.002, "gravity": [0, 0, -9.81]},
            "create_scene": True,
            "entities": [
                {"id": "a", "type": "box", "pos": [0, 0, 0.1], "rotation": [2, 0, 0, 0], "euler": [0, 0, 0]},
                {"id": "a", "type": "mesh"},
            ],
            "sensors": [
                {
                    "scope": "scene",
                    "alias": "bad_cam",
                    "config": {"type": "camera", "pos": [0, 0, 1], "lookat": [0, 0, 1]},
                }
            ],
        }
        errors, _warnings = validate_general_scene(bad_scene, require_cameras=True)
        categories = {e["category"] for e in errors}
        self.assertIn("schema_error", categories)
        self.assertIn("invalid_quaternion", categories)
        self.assertIn("duplicate_entity_id", categories)
        self.assertIn("camera_config_error", categories)

        no_cam_errors, _ = validate_general_scene(
            {"entities": [{"id": "floor", "type": "plane", "position": [0, 0, 0]}]},
            require_cameras=True,
        )
        self.assertEqual([e["category"] for e in no_cam_errors], ["missing_camera"])

    def test_static_validation_checks_assets_lfs_and_mesh_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obj_path = root / "cube.obj"
            _write_unit_cube_obj(obj_path)
            lfs_path = root / "pointer.glb"
            lfs_path.write_text(
                "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 123\n",
                encoding="utf-8",
            )
            scene_yaml = root / "scene.yaml"
            scene_yaml.write_text(
                "\n".join(
                    [
                        "entities:",
                        "  - id: floor",
                        "    type: plane",
                        "    position: [0.0, 0.0, 0.0]",
                        "  - id: obj_cube",
                        "    type: mesh",
                        "    file: cube.obj",
                        "    position: [0.0, 0.0, 0.05]",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            valid_res = run_static_scene_validation(scene_yaml)
            self.assertTrue(valid_res["passed"])
            self.assertEqual(
                valid_res["digests"]["scene.yaml"],
                hashlib.sha256(scene_yaml.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                valid_res["digests"]["asset:cube.obj"],
                hashlib.sha256(obj_path.read_bytes()).hexdigest(),
            )
            if "obj_cube" in valid_res["mesh_summaries"]:
                self.assertEqual(valid_res["mesh_summaries"]["obj_cube"]["vertex_count"], 8)

            bad_yaml = root / "bad.yaml"
            bad_yaml.write_text(
                "\n".join(
                    [
                        "entities:",
                        "  - id: ptr",
                        "    type: mesh",
                        "    file: pointer.glb",
                        "  - id: missing",
                        "    type: mesh",
                        "    file: missing.glb",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            bad_res = run_static_scene_validation(bad_yaml)
            self.assertFalse(bad_res["passed"])
            cats = {e["category"] for e in bad_res["errors"]}
            self.assertIn("lfs_pointer", cats)
            self.assertIn("missing_asset", cats)

    def test_materialize_and_base_env_support_scope_scene_cameras_mujoco(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scene_yaml = Path(tmp) / "scene.yaml"
            scene_yaml.write_text(_grounded_box_yaml(with_camera=True, box_z=0.05), encoding="utf-8")

            sim = Unisis(backend="mujoco", service=None, device=Device.CPU)
            sim.initialize()
            try:
                entities, aliases = materialize_scene(
                    sim,
                    SceneSpec(
                        raw={
                            "entities": [
                                {"id": "floor", "type": "plane", "fixed": True, "position": [0, 0, 0]},
                                {"id": "crate", "type": "box", "size": [0.1, 0.1, 0.1], "position": [0, 0, 0.05]},
                            ],
                            "sensors": [
                                {
                                    "scope": "scene",
                                    "alias": "overview",
                                    "config": {
                                        "type": "camera",
                                        "pos": [0.5, -0.5, 0.4],
                                        "lookat": [0.0, 0.0, 0.05],
                                        "res": [96, 72],
                                    },
                                }
                            ],
                        }
                    ),
                    show_viewer=False,
                    enable_unity_sync=False,
                )
                self.assertIn("crate", entities)
                self.assertIn("overview", aliases)
                out = sim.get_sensor_output(aliases["overview"], source=FrameSource.PHYSICS)
                self.assertIn("rgb", out)
            finally:
                sim.close_scene()

            env = UnisisBaseEnv(
                BaseEnvConfig(backend="mujoco", device=Device.CPU, show_viewer=False, enable_unity_sync=False)
            )
            try:
                ents, handles = env.load_scene_from_yaml(scene_yaml, auto_build=True)
                self.assertIn("crate", ents)
                self.assertIn("front_view", handles)
                self.assertIn("front_view", env.sensor_handles_by_name)
            finally:
                env.close()

    def test_check_scene_mujoco_grounded_pass_and_floating_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grounded_yaml = root / "grounded.yaml"
            grounded_yaml.write_text(_grounded_box_yaml(with_camera=True, box_z=0.05), encoding="utf-8")
            pass_dir = root / "out_pass"
            res_pass = check_scene(
                grounded_yaml,
                backend="mujoco",
                steps=60,
                tolerance=0.05,
                output_dir=pass_dir,
            )
            self.assertTrue(res_pass["passed"])
            self.assertTrue(res_pass["physics_passed"])
            self.assertTrue((pass_dir / "validation.json").is_file())
            self.assertTrue((pass_dir / "physics_check.json").is_file())
            self.assertTrue((pass_dir / "scene_check.json").is_file())
            self.assertTrue((pass_dir / "images.json").is_file())
            saved_check = json.loads((pass_dir / "scene_check.json").read_text(encoding="utf-8"))
            self.assertTrue(saved_check["passed"])

            floating_yaml = root / "floating.yaml"
            floating_yaml.write_text(_grounded_box_yaml(with_camera=False, box_z=0.75), encoding="utf-8")
            fail_dir = root / "out_fail"
            res_fail = check_scene(
                floating_yaml,
                backend="mujoco",
                steps=120,
                tolerance=0.05,
                output_dir=fail_dir,
            )
            self.assertFalse(res_fail["passed"])
            self.assertFalse(res_fail["physics_passed"])
            self.assertTrue(res_fail["auto_cameras_used"])
            self.assertEqual(res_fail["camera_count"], 2)
            self.assertTrue(
                any(err["category"] == "unsupported_fall" for err in res_fail["scene_errors"])
            )

            static_res = check_scene(
                floating_yaml,
                backend="mujoco",
                static_only=True,
            )
            self.assertTrue(static_res["passed"])
            self.assertIsNone(static_res["physics_passed"])
            self.assertTrue(static_res["physics_skipped"])

    def test_check_scene_genesis_grounded_and_floating(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grounded_yaml = root / "grounded.yaml"
            grounded_yaml.write_text(_grounded_box_yaml(with_camera=True, box_z=0.05), encoding="utf-8")
            res_pass = check_scene(
                grounded_yaml,
                backend="genesis",
                steps=40,
                tolerance=0.05,
                output_dir=root / "gs_pass",
            )
            self.assertTrue(res_pass["passed"])
            self.assertTrue(res_pass["physics_passed"])

            floating_yaml = root / "floating.yaml"
            floating_yaml.write_text(_grounded_box_yaml(with_camera=False, box_z=0.65), encoding="utf-8")
            res_fail = check_scene(
                floating_yaml,
                backend="genesis",
                steps=80,
                tolerance=0.05,
                output_dir=root / "gs_fail",
            )
            self.assertFalse(res_fail["passed"])
            self.assertEqual(res_fail["scene_errors"][0]["category"], "unsupported_fall")

    @unittest.skipUnless(importlib.util.find_spec("newton"), "newton not installed")
    def test_check_scene_newton_grounded_and_floating(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grounded_yaml = root / "grounded.yaml"
            grounded_yaml.write_text(_grounded_box_yaml(with_camera=True, box_z=0.05), encoding="utf-8")
            res_pass = check_scene(
                grounded_yaml,
                backend="newton",
                steps=40,
                tolerance=0.05,
                output_dir=root / "nw_pass",
            )
            self.assertTrue(res_pass["passed"])
            self.assertTrue(res_pass["physics_passed"])
            self.assertEqual(res_pass["views_captured"], 2)

            floating_yaml = root / "floating.yaml"
            floating_yaml.write_text(_grounded_box_yaml(with_camera=False, box_z=0.75), encoding="utf-8")
            res_fail = check_scene(
                floating_yaml,
                backend="newton",
                steps=100,
                tolerance=0.05,
                output_dir=root / "nw_fail",
            )
            self.assertFalse(res_fail["passed"])
            self.assertEqual(res_fail["scene_errors"][0]["category"], "unsupported_fall")
            self.assertEqual(res_fail["views_captured"], 4)
            iso_hashes = {
                v["phase"]: v["sha256"]
                for v in res_fail["views"]
                if v["alias"] == "auto_front_iso"
            }
            self.assertNotEqual(iso_hashes["initial"], iso_hashes["final"])

    def test_root_level_options_merged_and_tilted_object_tipped_caught(self) -> None:
        from unisis.validation.spec import load_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            merged_yaml = root / "merged.yaml"
            merged_yaml.write_text(
                "\n".join(
                    [
                        "sim_options:",
                        "  dt: 0.004",
                        "rigid_options:",
                        "  iterations: 50",
                        "scene:",
                        "  entities:",
                        "    - id: floor",
                        "      type: plane",
                        "      fixed: true",
                        "      position: [0.0, 0.0, 0.0]",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            scene_spec, _task = load_bundle(merged_yaml)
            self.assertIsNotNone(scene_spec)
            assert scene_spec is not None
            self.assertEqual(scene_spec.raw["sim_options"]["dt"], 0.004)
            self.assertEqual(scene_spec.raw["rigid_options"]["iterations"], 50)

            tipped_yaml = root / "tipped.yaml"
            tipped_yaml.write_text(
                "\n".join(
                    [
                        "schema: unisis.validation/v1",
                        "scene:",
                        "  sim_options:",
                        "    dt: 0.002",
                        "    gravity: [0.0, 0.0, -9.81]",
                        "  entities:",
                        "    - id: floor",
                        "      type: plane",
                        "      fixed: true",
                        "      position: [0.0, 0.0, 0.0]",
                        "    - id: tall_rod",
                        "      type: box",
                        "      size: [0.04, 0.04, 0.30]",
                        "      position: [0.0, 0.0, 0.136]",
                        "      rotation: [0.953717, 0.300706, 0.0, 0.0]",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            res = check_scene(
                tipped_yaml,
                backend="mujoco",
                steps=250,
                tolerance=0.5,
                angle_tolerance_deg=15.0,
                render_views=False,
            )
            self.assertFalse(res["passed"])
            self.assertTrue(
                any(err["category"] == "object_tipped" for err in res["scene_errors"]),
                res,
            )
            rod = next(e for e in res["entities"] if e["id"] == "tall_rod")
            self.assertGreater(rod["rotation_deg"], 15.0)

    def test_robot_token_boundary_matching_avoids_scene_object_false_positives(self) -> None:
        for cfg in (
            {"id": "chair1", "type": "urdf", "file": "/tmp/r1/cabinet.urdf"},
            {"id": "drawer2", "type": "urdf", "file": "drawer2.urdf"},
            {"id": "rug1", "type": "mjcf", "file": "rug1.xml"},
            {"id": "aluminum_can", "type": "urdf", "file": "can.urdf"},
            {"id": "franka_prop", "type": "urdf", "file": "franka.urdf", "robot": False},
        ):
            self.assertFalse(is_robot_like_entity(cfg), cfg)

        for cfg in (
            {"id": "franka_panda", "type": "urdf", "file": "panda.urdf"},
            {"id": "unitree_g1", "type": "urdf", "file": "g1.urdf"},
            {"id": "arm", "type": "urdf", "file": "assets/robots/galaxea/r1/urdf/robot.urdf"},
            {"id": "custom_arm", "type": "urdf", "file": "custom.urdf", "robot": True},
        ):
            self.assertTrue(is_robot_like_entity(cfg), cfg)

    def test_check_scene_arg_validation_clean_stdout_and_nan_catching(self) -> None:
        from unisis.engine.base_engine import NumericalInstabilityError
        from unisis.engine.unisis import Unisis

        with tempfile.TemporaryDirectory() as tmp:
            grounded_yaml = Path(tmp) / "grounded.yaml"
            grounded_yaml.write_text(_grounded_box_yaml(with_camera=False, box_z=0.05), encoding="utf-8")

            with self.assertRaises(ValueError):
                check_scene(grounded_yaml, backend="mujoco", device="tpu", render_views=False)
            with self.assertRaises(ValueError):
                check_scene(grounded_yaml, backend="mujoco", newton_solver="steel", render_views=False)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = check_scene(grounded_yaml, backend="mujoco", steps=5, render_views=False)
            self.assertTrue(res["passed"])
            self.assertEqual(res["device"], "cpu")
            self.assertNotIn("Skip manifest", buf.getvalue())

            with patch.object(Unisis, "step", side_effect=NumericalInstabilityError("boom NaN")):
                nan_res = check_scene(grounded_yaml, backend="mujoco", steps=5, render_views=False)
            self.assertFalse(nan_res["passed"])
            self.assertFalse(nan_res["physics_passed"])
            self.assertTrue(
                any(err["category"] == "physics_nan" for err in nan_res["scene_errors"]),
                nan_res,
            )

    def test_mujoco_multi_camera_distinct_fov_no_crosstalk(self) -> None:
        import numpy as np

        sim = Unisis(backend="mujoco", service=None, device=Device.CPU)
        sim.initialize()
        try:
            _, aliases = materialize_scene(
                sim,
                SceneSpec(
                    raw={
                        "entities": [
                            {"id": "floor", "type": "plane", "fixed": True, "position": [0, 0, 0]},
                            {
                                "id": "crate",
                                "type": "box",
                                "size": [0.12, 0.12, 0.12],
                                "position": [0.0, 0.0, 0.06],
                                "surface_color": [0.85, 0.25, 0.15],
                            },
                        ],
                        "sensors": [
                            {
                                "scope": "scene",
                                "alias": "cam_wide",
                                "config": {
                                    "type": "camera",
                                    "pos": [0.5, -0.5, 0.4],
                                    "lookat": [0.0, 0.0, 0.06],
                                    "res": [96, 72],
                                    "fov": 55.0,
                                },
                            },
                            {
                                "scope": "scene",
                                "alias": "cam_narrow",
                                "config": {
                                    "type": "camera",
                                    "pos": [0.5, -0.5, 0.4],
                                    "lookat": [0.0, 0.0, 0.06],
                                    "res": [96, 72],
                                    "fov": 25.0,
                                },
                            },
                        ],
                    }
                ),
                show_viewer=False,
                enable_unity_sync=False,
            )
            wide_0 = np.asarray(
                sim.get_sensor_output(aliases["cam_wide"], source=FrameSource.PHYSICS)["rgb"],
                dtype=np.int16,
            )
            narrow_0 = np.asarray(
                sim.get_sensor_output(aliases["cam_narrow"], source=FrameSource.PHYSICS)["rgb"],
                dtype=np.int16,
            )
            wide_1 = np.asarray(
                sim.get_sensor_output(aliases["cam_wide"], source=FrameSource.PHYSICS)["rgb"],
                dtype=np.int16,
            )
            narrow_1 = np.asarray(
                sim.get_sensor_output(aliases["cam_narrow"], source=FrameSource.PHYSICS)["rgb"],
                dtype=np.int16,
            )
            self.assertEqual(int(np.max(np.abs(wide_0 - wide_1))), 0)
            self.assertEqual(int(np.max(np.abs(narrow_0 - narrow_1))), 0)
            self.assertGreater(float(np.mean(np.abs(wide_0 - narrow_0))), 5.0)
        finally:
            sim.close_scene()


if __name__ == "__main__":
    unittest.main()
