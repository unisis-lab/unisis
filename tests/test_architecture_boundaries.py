"""Architecture and packaging boundary invariants for the unisis library."""

import ast
import tomllib
import unittest
from pathlib import Path

import setuptools

REPO_ROOT = Path(__file__).resolve().parents[1]
UNISIS_ROOT = REPO_ROOT / "unisis"
TOP_LEVEL_PACKAGES = frozenset(
    {"engine", "policies", "scene", "sensors", "synthesis", "teleop", "utils", "validation", "workflows"}
)
FORBIDDEN_UTILS_PACKAGES = frozenset({"genesis", "mujoco", "newton", "warp", "torch"})


def _iter_imported_modules(py_file: Path) -> list[tuple[str, ...]]:
    """Return resolved module-path tuples imported by a Python source file."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    pkg_parts = list(py_file.relative_to(REPO_ROOT).parent.parts)
    modules: list[tuple[str, ...]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(tuple(alias.name.split(".")) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = tuple(node.module.split(".")) if node.module else ()
            else:
                keep = len(pkg_parts) - (node.level - 1)
                prefix = tuple(pkg_parts[: max(keep, 0)])
                base = prefix + tuple(node.module.split(".")) if node.module else prefix
            if node.module:
                modules.append(base)
            if node.module is None or base[:1] == ("unisis",):
                for alias in node.names:
                    if alias.name != "*":
                        modules.append(base + (alias.name,))
    return modules


class ArchitectureBoundaryTests(unittest.TestCase):
    def test_top_level_packages_match_documented_layout(self):
        actual = {
            p.name
            for p in UNISIS_ROOT.iterdir()
            if p.is_dir() and p.name != "__pycache__" and not p.name.startswith(".")
        }
        self.assertEqual(actual, TOP_LEVEL_PACKAGES)

    def test_top_level_package_graph_is_acyclic(self):
        graph: dict[str, set[str]] = {pkg: set() for pkg in TOP_LEVEL_PACKAGES}
        for py_file in UNISIS_ROOT.rglob("*.py"):
            rel_parts = py_file.relative_to(UNISIS_ROOT).parts
            if "__pycache__" in rel_parts or len(rel_parts) < 2 or rel_parts[0] not in TOP_LEVEL_PACKAGES:
                continue
            src = rel_parts[0]
            for mod in _iter_imported_modules(py_file):
                if len(mod) >= 2 and mod[0] == "unisis" and mod[1] in TOP_LEVEL_PACKAGES and mod[1] != src:
                    graph[src].add(mod[1])

        state: dict[str, int] = {}
        stack: list[str] = []
        cycles: list[list[str]] = []

        def dfs(node: str) -> None:
            state[node] = 1
            stack.append(node)
            for nbr in sorted(graph[node]):
                if state.get(nbr) == 1:
                    cycles.append([*stack[stack.index(nbr) :], nbr])
                elif state.get(nbr) is None:
                    dfs(nbr)
            stack.pop()
            state[node] = 2

        for pkg in sorted(TOP_LEVEL_PACKAGES):
            if state.get(pkg) is None:
                dfs(pkg)
        self.assertEqual(cycles, [])

    def test_utils_is_pure_leaf_package(self):
        for py_file in (UNISIS_ROOT / "utils").rglob("*.py"):
            if "__pycache__" in py_file.parts:
                continue
            for mod in _iter_imported_modules(py_file):
                if mod and mod[0] == "unisis" and len(mod) >= 2 and mod[1] != "utils":
                    self.fail(f"{py_file} imports non-utils unisis module {'.'.join(mod)}")
                if mod and mod[0] in FORBIDDEN_UTILS_PACKAGES:
                    self.fail(f"{py_file} imports forbidden backend/domain package {mod[0]}")

    def test_library_has_no_test_or_example_imports_or_shell_scripts(self):
        for py_file in UNISIS_ROOT.rglob("*.py"):
            if "__pycache__" in py_file.parts:
                continue
            for mod in _iter_imported_modules(py_file):
                if mod and mod[0] in {"examples", "tests"}:
                    self.fail(f"{py_file} imports {'.'.join(mod)}")
        self.assertEqual(list(UNISIS_ROOT.rglob("*.sh")), [])

    def test_synthesis_utils_catchall_removed(self):
        self.assertFalse((UNISIS_ROOT / "synthesis" / "utils").exists())
        for base in (UNISIS_ROOT, REPO_ROOT / "tests", REPO_ROOT / "examples"):
            for py_file in base.rglob("*.py"):
                if "__pycache__" in py_file.parts or ".venv" in py_file.parts:
                    continue
                for mod in _iter_imported_modules(py_file):
                    if len(mod) >= 3 and mod[:3] == ("unisis", "synthesis", "utils"):
                        self.fail(f"{py_file} still imports legacy {'.'.join(mod)}")

    def test_removed_legacy_directories_absent_and_never_imported(self):
        removed = (
            ("unisis", "synthesis", "llm_sim"),
            ("unisis", "engine", "relations"),
            ("unisis", "engine", "actions"),
        )
        for parts in removed:
            self.assertFalse((REPO_ROOT.joinpath(*parts)).exists())
        for base in (UNISIS_ROOT, REPO_ROOT / "tests", REPO_ROOT / "examples"):
            for py_file in base.rglob("*.py"):
                if "__pycache__" in py_file.parts or ".venv" in py_file.parts:
                    continue
                for mod in _iter_imported_modules(py_file):
                    for prefix in removed:
                        if len(mod) >= len(prefix) and mod[: len(prefix)] == prefix:
                            self.fail(
                                f"{py_file} still imports removed legacy module {'.'.join(mod)}"
                            )

    def test_all_python_directories_are_packaged_by_setuptools(self):
        found = set(setuptools.find_packages(where=str(REPO_ROOT), include=["unisis", "unisis.*"]))
        expected = {
            ".".join(d.relative_to(REPO_ROOT).parts)
            for py_file in UNISIS_ROOT.rglob("*.py")
            if "__pycache__" not in py_file.parts
            for d in (py_file.parent, *py_file.parent.parents)
            if d == UNISIS_ROOT or UNISIS_ROOT in d.parents
        }
        self.assertEqual(expected - found, set())

    def test_profile_lockfiles_match_root_unisis_extras(self):
        root_pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        root_extras = set(root_pyproject.get("project", {}).get("optional-dependencies", {}).keys())
        checked = 0
        for lock_path in sorted((REPO_ROOT / "profiles").glob("*/uv.lock")):
            lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
            for pkg in lock.get("package", []):
                if pkg.get("name") == "unisis" and pkg.get("source", {}).get("editable") in ("../..", "../../"):
                    checked += 1
                    lock_extras = set(pkg.get("metadata", {}).get("provides-extras", []))
                    self.assertEqual(
                        lock_extras,
                        root_extras,
                        f"{lock_path.relative_to(REPO_ROOT)} has stale unisis extras; "
                        f"re-lock with `uv lock --offline --project {lock_path.parent.relative_to(REPO_ROOT)}`",
                    )
        self.assertGreater(checked, 0)
