from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import yaml

from examples.synthesis.scene_yaml.minimal_franka_yaml_env import MinimalFrankaYamlEnv
from unisis.synthesis.utils import (
    close_gripper,
    has_collision,
    is_in_contact,
    open_gripper,
)
from unisis.synthesis.utils.grasp.geometry import extract_entity_trimesh


@unittest.skipUnless(
    importlib.util.find_spec("newton") is not None,
    "newton package is not installed",
)
class NewtonSynthesisSmokeTests(unittest.TestCase):
    @staticmethod
    def _make_newton_scene_yaml(source_path: Path, tmp_dir: str) -> Path:
        with source_path.open(encoding="utf-8") as f:
            scene_data = yaml.safe_load(f) or {}

        create_scene = dict(scene_data.get("create_scene") or {})
        create_scene["show_viewer"] = False
        scene_data["create_scene"] = create_scene

        import genesis as gs

        genesis_assets = Path(gs.__file__).resolve().parent / "assets"
        project_assets = source_path.parents[3] / "assets"

        for entity in scene_data.get("entities", []):
            if entity.get("id") == "franka" and entity.get("type") == "mjcf":
                fr3_urdf = (
                    project_assets
                    / "franka_emika_panda"
                    / "urdf"
                    / "fr3_franka_hand.urdf"
                )
                if not fr3_urdf.exists():
                    raise FileNotFoundError(
                        f"Expected Newton smoke robot URDF at {fr3_urdf}"
                    )
                entity["type"] = "urdf"
                entity["file"] = str(fr3_urdf.resolve())
                entity["use_fixed_base"] = True
            file_path = entity.get("file")
            if not isinstance(file_path, str):
                continue
            candidate = Path(file_path).expanduser()
            if candidate.is_absolute():
                continue

            local_resolved = (source_path.parent / candidate).resolve()
            if local_resolved.exists():
                entity["file"] = str(local_resolved)
                continue

            genesis_resolved = (genesis_assets / candidate).resolve()
            if genesis_resolved.exists():
                entity["file"] = str(genesis_resolved)

        patched_path = Path(tmp_dir) / source_path.name
        with patched_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(scene_data, f, sort_keys=False, allow_unicode=True)
        return patched_path

    def test_newton_scene_load_and_basic_queries(self) -> None:
        source_yaml = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "synthesis"
            / "scene_yaml"
            / "franka_lab.yaml"
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            scene_yaml = self._make_newton_scene_yaml(source_yaml, tmp_dir)
            env = MinimalFrankaYamlEnv(
                scene_yaml_path=scene_yaml,
                backend="newton",
                show_viewer=False,
            )
            try:
                env.load_scene_from_yaml(
                    env.scene_yaml_path,
                    project_root=str(source_yaml.parents[2]),
                    auto_build=True,
                )
                env.step(20)
                open_gripper(env)
                close_gripper(env)
                tube = env.require_entity("tube")
                mesh = extract_entity_trimesh(tube, prefer_visual=True)
                self.assertIsNotNone(mesh)
                self.assertFalse(has_collision(env, "tube"))
                self.assertFalse(is_in_contact(env, "tube", "rack"))
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
