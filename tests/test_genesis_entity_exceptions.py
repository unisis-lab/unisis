"""Regression tests for GenesisException handling in GenesisEntity."""

import importlib.util
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from unisis.scene.entities.genesis_entity import (
    GenesisEntity,
    _genesis_backend_errors,
)


class GenesisEntityExceptionUnitTests(unittest.TestCase):
    def test_genesis_exception_is_caught_by_get_links_and_get_link(self):
        class FakeGenesisException(Exception):
            pass

        fake_gs = types.SimpleNamespace(
            GenesisException=FakeGenesisException,
            engine=types.SimpleNamespace(
                entities=types.SimpleNamespace(RigidEntity=object)
            ),
        )

        class FakeLink:
            name = "pelvis"
            idx = 1
            idx_local = 0
            parent_idx = -1

            def get_pos(self):
                raise FakeGenesisException("RigidLink is not built yet.")

            def get_quat(self):
                raise FakeGenesisException("RigidLink is not built yet.")

        class FakeBackend:
            link_start = 1
            links = (FakeLink(),)

            def get_link(self, name):
                raise FakeGenesisException(f"Link '{name}' not found.")

        with patch.dict(
            sys.modules,
            {
                "genesis": fake_gs,
                "genesis.engine": fake_gs.engine,
                "genesis.engine.entities": fake_gs.engine.entities,
            },
        ):
            self.assertIn(FakeGenesisException, _genesis_backend_errors())
            entity = GenesisEntity(
                entity_id="g1",
                entity_type="urdf",
                backend_entity=FakeBackend(),
            )
            links = entity.get_links()
            self.assertEqual(len(links), 1)
            self.assertEqual(links[0]["name"], "pelvis")
            self.assertNotIn("position", links[0])
            self.assertIsNone(entity.get_link("missing"))
            with self.assertRaisesRegex(ValueError, "missing"):
                entity.get_link_pose("missing")


@unittest.skipUnless(importlib.util.find_spec("genesis"), "requires Genesis")
class GenesisEntityRealExceptionTests(unittest.TestCase):
    def test_prebuild_get_links_and_missing_get_link_on_real_genesis(self):
        from unisis import Unisis
        from unisis.engine.config import Device, SimOptionsConfig

        sim = Unisis(backend="genesis", device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        sim.add_entity({"type": "plane"})
        box = sim.add_entity(
            {
                "type": "box",
                "size": [0.1, 0.1, 0.1],
                "position": [0.0, 0.0, 0.05],
            }
        )
        sim.create_scene(
            auto_build=False,
            show_viewer=False,
            enable_unity_sync=False,
            sim_options=SimOptionsConfig(dt=0.01, gravity=(0, 0, -9.81)),
        )
        prebuild_links = box.get_links()
        self.assertIsInstance(prebuild_links, list)
        self.assertTrue(len(prebuild_links) >= 1)

        sim.build_scene()
        self.assertIsNone(box.get_link("nonexistent_link_xyz"))
        with self.assertRaisesRegex(ValueError, "nonexistent_link_xyz"):
            box.get_link_pose("nonexistent_link_xyz")
        pos = np.asarray(box.get_pos()).reshape(3)
        self.assertTrue(np.isfinite(pos).all())


if __name__ == "__main__":
    unittest.main()
