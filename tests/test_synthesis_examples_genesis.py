from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from examples.synthesis.API.contact import screw_to_rack_contact, tube_to_rack_contact


class SynthesisGenesisExampleTests(unittest.TestCase):
    @staticmethod
    def _make_headless_scene_yaml(source_path: Path, tmp_dir: str) -> Path:
        with source_path.open(encoding="utf-8") as f:
            scene_data = yaml.safe_load(f) or {}

        create_scene = dict(scene_data.get("create_scene") or {})
        create_scene["show_viewer"] = False
        scene_data["create_scene"] = create_scene

        for entity in scene_data.get("entities", []):
            file_path = entity.get("file")
            if not isinstance(file_path, str):
                continue
            candidate = Path(file_path).expanduser()
            if candidate.is_absolute():
                continue
            resolved = (source_path.parent / candidate).resolve()
            if resolved.exists():
                entity["file"] = str(resolved)

        patched_path = Path(tmp_dir) / source_path.name
        with patched_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(scene_data, f, sort_keys=False, allow_unicode=True)

        return patched_path

    def test_tube_to_rack_contact_runs_without_error(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp_dir:
            scene_yaml = self._make_headless_scene_yaml(
                repo_root / "examples" / "synthesis" / "scene_yaml" / "franka_lab.yaml",
                tmp_dir,
            )
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp_dir)
                with (
                    patch.object(
                        sys,
                        "argv",
                        ["tube_to_rack_contact.py", "--headless"],
                    ),
                    patch.object(
                        tube_to_rack_contact,
                        "_default_scene_yaml",
                        return_value=scene_yaml,
                    ),
                ):
                    tube_to_rack_contact.main()
            finally:
                os.chdir(old_cwd)

    def test_screw_to_rack_contact_runs_without_error(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp_dir:
            scene_yaml = self._make_headless_scene_yaml(
                repo_root
                / "examples"
                / "synthesis"
                / "scene_yaml"
                / "franka_screw.yaml",
                tmp_dir,
            )
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp_dir)
                with (
                    patch.object(
                        sys,
                        "argv",
                        ["screw_to_rack_contact.py", "--headless"],
                    ),
                    patch.object(
                        screw_to_rack_contact,
                        "_default_scene_yaml",
                        return_value=scene_yaml,
                    ),
                ):
                    screw_to_rack_contact.main()
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
