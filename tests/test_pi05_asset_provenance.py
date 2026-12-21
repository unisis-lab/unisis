"""Policy provenance hashes resolved entity XML bytes, not scene aliases."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from examples.policies.pi05_genesis import loaded_entity_xml_fingerprints


class PI05AssetProvenanceTests(unittest.TestCase):
    @staticmethod
    def env(entities):
        manager = SimpleNamespace(get_all_entities=lambda: entities)
        return SimpleNamespace(sim=SimpleNamespace(get_entity_manager=lambda: manager))

    def test_resolved_preset_and_object_xml_are_hashed_without_dependency_recursion(
        self,
    ):
        from unisis.synthesis.env.base_env import UnisisBaseEnv

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp).resolve()
            panda = directory / "resolved-panda.xml"
            included = directory / "hand.xml"
            soup = directory / "soup.xml"
            urdf = directory / "robot.urdf"
            panda.write_bytes(b'<mujoco><include file="hand.xml"/></mujoco>')
            included.write_bytes(b"<mujoco/>")
            soup.write_bytes(b'<mujoco model="soup"/>')
            urdf.write_bytes(b'<robot name="robot"/>')
            # Use the existing scene resolver; the fingerprint helper must read
            # its resolved config and never interpret the preset itself.
            base_env = object.__new__(UnisisBaseEnv)
            with patch(
                "unisis.synthesis.env.base_env.resolve_asset_path_preset",
                return_value=str(panda),
            ):
                config = base_env._resolve_scene_entity_config(
                    {"id": "franka", "type": "mjcf", "file_preset": "franka"},
                    bundle_dir=directory,
                    project_root=None,
                )
            self.assertNotIn("file_preset", config)
            entities = [
                SimpleNamespace(id="franka", type="mjcf", config=config),
                SimpleNamespace(
                    id="alphabet_soup_1", type="mjcf", config={"file": str(soup)}
                ),
                SimpleNamespace(
                    id="urdf_robot", type="urdf", config={"file": str(urdf)}
                ),
                SimpleNamespace(id="ground", type="plane", config={}),
            ]
            env = self.env(entities)
            snapshot = loaded_entity_xml_fingerprints(env)
            self.assertEqual(set(snapshot), {"franka", "alphabet_soup_1", "urdf_robot"})
            for name, path in (
                ("franka", panda),
                ("alphabet_soup_1", soup),
                ("urdf_robot", urdf),
            ):
                self.assertEqual(snapshot[name]["path"], str(path))
                self.assertEqual(
                    snapshot[name]["sha256"],
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            included.write_bytes(b'<mujoco model="changed dependency"/>')
            self.assertEqual(loaded_entity_xml_fingerprints(env), snapshot)
            soup.write_bytes(b'<mujoco model="corrected inertia"/>')
            after = loaded_entity_xml_fingerprints(env)
            self.assertNotEqual(
                after["alphabet_soup_1"]["sha256"],
                snapshot["alphabet_soup_1"]["sha256"],
            )
            self.assertEqual(
                snapshot["alphabet_soup_1"]["sha256"],
                hashlib.sha256(b'<mujoco model="soup"/>').hexdigest(),
            )

    def test_missing_or_unresolved_paths_identify_the_entity(self):
        with tempfile.TemporaryDirectory() as tmp:
            for file in (
                None,
                "",
                "unresolved-panda.xml",
                str(Path(tmp) / "missing.xml"),
            ):
                with self.subTest(file=file):
                    entity = SimpleNamespace(
                        id="franka", type="mjcf", config={"file": file}
                    )
                    with self.assertRaisesRegex((ValueError, RuntimeError), "franka"):
                        loaded_entity_xml_fingerprints(self.env([entity]))


if __name__ == "__main__":
    unittest.main()
