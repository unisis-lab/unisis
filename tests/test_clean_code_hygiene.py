"""Clean-code hygiene, geometry unit tests, and structural size guardrails."""

from __future__ import annotations

import ast
import math
import re
import unittest
from pathlib import Path

from unisis.engine.geometry import (
    auto_uv_cylindrical,
    auto_uv_planar,
    box_vertices_faces,
    box_vertices_faces_uvs,
    capsule_vertices_faces,
    cylinder_vertices_faces,
    entity_pose_pos_quat_wxyz,
    euler_degrees_to_quat_wxyz,
    has_non_origin_pose,
    rpy_radians_to_quat_wxyz,
    sphere_vertices_faces,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
UNISIS_ROOT = REPO_ROOT / "unisis"


class CleanCodeHygieneTests(unittest.TestCase):
    def test_no_bare_or_broad_pass_excepts(self) -> None:
        violations: list[str] = []
        for py_file in sorted(UNISIS_ROOT.rglob("*.py")):
            tree = ast.parse(
                py_file.read_text(encoding="utf-8"), filename=str(py_file)
            )
            for node in ast.walk(tree):
                if not isinstance(node, ast.ExceptHandler):
                    continue
                is_bare = node.type is None
                is_broad_pass = (
                    isinstance(node.type, ast.Name)
                    and node.type.id in ("Exception", "BaseException")
                    and len(node.body) == 1
                    and isinstance(node.body[0], ast.Pass)
                )
                if is_bare or is_broad_pass:
                    rel = py_file.relative_to(REPO_ROOT)
                    kind = "bare except:" if is_bare else f"except {node.type.id}: pass"
                    violations.append(f"{rel}:{node.lineno} ({kind})")
        self.assertEqual(violations, [], f"Disallowed except handlers: {violations}")

    def test_no_print_calls_in_engine_or_scene(self) -> None:
        violations: list[str] = []
        for subpkg in ("engine", "scene"):
            for py_file in sorted((UNISIS_ROOT / subpkg).rglob("*.py")):
                tree = ast.parse(
                    py_file.read_text(encoding="utf-8"), filename=str(py_file)
                )
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id == "print"
                    ):
                        rel = py_file.relative_to(REPO_ROOT)
                        violations.append(f"{rel}:{node.lineno}")
        self.assertEqual(violations, [], f"Disallowed library print() calls: {violations}")

    def test_file_size_guardrails(self) -> None:
        unisis_lines = len(
            (UNISIS_ROOT / "engine" / "unisis.py")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        self.assertLessEqual(
            unisis_lines, 800, f"unisis/engine/unisis.py is {unisis_lines} lines (>800)"
        )
        oversized = []
        for path in sorted(UNISIS_ROOT.rglob("*.py")):
            lines = len(path.read_text(encoding="utf-8").splitlines())
            if lines > 1000:
                oversized.append(f"{path.relative_to(REPO_ROOT)}:{lines}")
        self.assertEqual(oversized, [], f"Oversized Python files (>1000 lines): {oversized}")

    def test_lockfiles_use_canonical_pypi_registry(self) -> None:
        lockfiles = [
            REPO_ROOT / "uv.lock",
            *sorted((REPO_ROOT / "profiles").glob("*/uv.lock")),
        ]
        violations: list[str] = []
        for lockfile in lockfiles:
            registries = set(
                re.findall(
                    r'registry\s*=\s*"([^"]+)"',
                    lockfile.read_text(encoding="utf-8"),
                )
            )
            non_pypi = sorted(r for r in registries if r != "https://pypi.org/simple")
            if non_pypi:
                rel = lockfile.relative_to(REPO_ROOT)
                violations.append(f"{rel}: {non_pypi}")
        self.assertEqual(
            violations,
            [],
            "Lockfiles must use canonical https://pypi.org/simple "
            "(re-lock with UV_DEFAULT_INDEX=https://pypi.org/simple uv lock): "
            f"{violations}",
        )


class GeometryHelpersTests(unittest.TestCase):
    def test_euler_and_rpy_to_quat_wxyz(self) -> None:
        q_id = euler_degrees_to_quat_wxyz((0.0, 0.0, 0.0))
        self.assertEqual(q_id, (1.0, 0.0, 0.0, 0.0))

        q_z90 = euler_degrees_to_quat_wxyz((0.0, 0.0, 90.0))
        q_z90_rad = rpy_radians_to_quat_wxyz((0.0, 0.0, math.pi / 2.0))
        for a, b in zip(q_z90, q_z90_rad):
            self.assertAlmostEqual(a, b, places=6)
        self.assertAlmostEqual(q_z90[0], math.sqrt(0.5), places=6)
        self.assertAlmostEqual(q_z90[3], math.sqrt(0.5), places=6)

    def test_entity_pose_and_non_origin_detection(self) -> None:
        pos, quat = entity_pose_pos_quat_wxyz({})
        self.assertEqual(pos, [0.0, 0.0, 0.0])
        self.assertEqual(quat, [1.0, 0.0, 0.0, 0.0])
        self.assertFalse(has_non_origin_pose({}))

        self.assertTrue(has_non_origin_pose({"position": [0.1, 0.0, 0.0]}))
        self.assertTrue(has_non_origin_pose({"euler": [0.0, 0.0, 45.0]}))
        pos2, quat2 = entity_pose_pos_quat_wxyz({"position": [1, 2, 3], "euler": [90, 0, 0]})
        self.assertEqual(pos2, [1.0, 2.0, 3.0])
        self.assertAlmostEqual(quat2[0], math.sqrt(0.5), places=6)
        self.assertAlmostEqual(quat2[1], math.sqrt(0.5), places=6)

    def test_primitive_triangulations_and_uvs(self) -> None:
        v_uv, f_uv, uvs = box_vertices_faces_uvs(0.5, 0.25, 0.1)
        self.assertEqual(len(v_uv), 24 * 3)
        self.assertEqual(len(f_uv), 12 * 3)
        self.assertEqual(len(uvs), 24 * 2)

        v_box, f_box = box_vertices_faces(1.0, 1.0, 1.0)
        self.assertEqual(len(v_box), 8 * 3)
        self.assertEqual(len(f_box), 12 * 3)
        self.assertIsNotNone(auto_uv_planar(v_box))
        self.assertIsNotNone(auto_uv_cylindrical(v_box))

        v_sph, f_sph = sphere_vertices_faces(0.5, n_div=2)
        self.assertGreater(len(v_sph), 18)
        self.assertGreater(len(f_sph), 24)
        self.assertEqual(len(f_sph) % 3, 0)

        v_cyl, f_cyl = cylinder_vertices_faces(0.2, 0.4, n_seg=8)
        self.assertEqual(len(v_cyl), (2 + 16) * 3)
        self.assertEqual(len(f_cyl), 8 * 4 * 3)

        v_cap, f_cap = capsule_vertices_faces(0.2, 0.4, n_seg=6)
        self.assertEqual(len(v_cap), (2 + 12) * 3)
        self.assertEqual(len(f_cap), 6 * 4 * 3)


if __name__ == "__main__":
    unittest.main()
