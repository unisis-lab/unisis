from __future__ import annotations

import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENE_ROOT = ROOT / "examples" / "synthesis" / "scene_yaml" / "libero"
SCRIPT_ROOT = ROOT / "examples" / "synthesis" / "libero"
MIGRATED_SUITES = ("libero_90", "libero_goal", "libero_spatial")


def test_remaining_libero_suites_have_script_for_each_scene_yaml() -> None:
    missing = []
    for suite in MIGRATED_SUITES:
        for scene_yaml_path in sorted((SCENE_ROOT / suite).glob("*.yaml")):
            script_path = SCRIPT_ROOT / suite / f"{scene_yaml_path.name}.py"
            if not script_path.is_file():
                missing.append(script_path.relative_to(ROOT).as_posix())

    assert missing == []


def test_remaining_libero_scripts_are_valid_python() -> None:
    for suite in MIGRATED_SUITES:
        for script_path in sorted((SCRIPT_ROOT / suite).glob("*.yaml.py")):
            py_compile.compile(str(script_path), doraise=True)
