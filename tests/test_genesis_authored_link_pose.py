"""Aligned Genesis free bodies must expose asset frames for semantic MJCF sites."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASKET = ROOT / "assets/libero/assets/stable_scanned_objects/basket/basket_unisis_visual.xml"
SCENE = ROOT / "examples/policies/scenes/libero_object_0.yaml"
HAS_PHYSICS = bool(
    importlib.util.find_spec("genesis") and importlib.util.find_spec("mujoco")
)

FREE_CHILD_XML = """<mujoco>
  <compiler angle="degree"/>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="asset_root">
      <freejoint/>
      <geom type="box" size=".02 .01 .03" pos="-.02 .01 .04" mass=".2"/>
      <body name="object" pos=".03 -.02 .07" euler="20 -15 35">
        <geom type="box" size=".025 .04 .015" pos=".018 .013 .012"
              euler="30 10 20" mass=".8"/>
        <site name="contain_region" type="box" pos=".01 -.015 .03"
              euler="-10 25 15" size=".04 .05 .06"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


@unittest.skipUnless(HAS_PHYSICS, "requires Genesis and MuJoCo")
class GenesisAuthoredLinkPoseTests(unittest.TestCase):
    def make_sim(self):
        from unisis import Unisis
        from unisis.engine.config import Device

        sim = Unisis(backend="genesis", device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        # The tested root must have a nonzero global index; root_idx is not local.
        sim.add_entity(
            {"type": "box", "size": [.02] * 3, "position": [-2, 0, 0], "fixed": True}
        )
        return sim

    def build(self, sim, *, n_envs=0):
        from unisis.engine.config import SimOptionsConfig

        sim.create_scene(
            auto_build=False,
            show_viewer=False,
            enable_unity_sync=False,
            sim_options=SimOptionsConfig(dt=.002, gravity=(0, 0, 0)),
        )
        sim.build_scene(sync_entity_pose=False, n_envs=n_envs)

    @staticmethod
    def reference(model, position, quaternion):
        import mujoco

        data = mujoco.MjData(model)
        data.qpos[:3], data.qpos[3:7] = position, quaternion
        mujoco.mj_forward(model, data)
        return data

    def test_rotated_fixed_child_matches_mujoco_and_preserves_tensor_batch(self):
        import mujoco
        import torch
        from scipy.spatial.transform import Rotation

        from unisis.synthesis.engines.grasp.geometry import make_transform
        from unisis.synthesis.engines.placement.site_engine import (
            _load_mjcf_sites,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "aligned.xml"
            path.write_text(FREE_CHILD_XML)
            model = mujoco.MjModel.from_xml_path(str(path))
            sim = self.make_sim()
            entity = sim.add_entity({"type": "mjcf", "file": str(path), "align": True})
            unaligned = sim.add_entity(
                {"type": "mjcf", "file": str(path), "align": False, "position": [2, 0, 0]}
            )
            self.build(sim, n_envs=2)
            backend = entity._backend_entity
            child = backend.get_link("object")
            root = backend.links[child.root_idx - backend.link_start]
            self.assertGreater(backend.link_start, 0)
            self.assertTrue(root.aligned)

            positions = np.array([[.2, -.1, .4], [-.3, .2, .5]])
            quaternions = Rotation.from_euler("xyz", [[.3, -.4, .6], [-.2, .5, -.7]]).as_quat()
            quaternions = quaternions[:, [3, 0, 1, 2]]
            backend.set_pos(positions)
            backend.set_quat(quaternions)
            before = backend.get_qpos().clone()
            pos, quat = entity.get_link_pose("object")
            self.assertIsInstance(pos, torch.Tensor)
            self.assertIsInstance(quat, torch.Tensor)
            self.assertEqual(pos.shape, (2, 3))
            self.assertEqual(quat.shape, (2, 4))
            self.assertEqual((pos.dtype, pos.device), (before.dtype, before.device))
            np.testing.assert_allclose(
                entity.get_link_orientation_quat("object"), quat.cpu().numpy().reshape(-1), atol=1e-7
            )
            torch.testing.assert_close(backend.get_qpos(), before, rtol=0, atol=0)
            local_site = _load_mjcf_sites(entity)["contain_region"]["link_local_transform"]
            for i in range(2):
                reference = self.reference(model, positions[i], quaternions[i])
                child_id = model.body("object").id
                actual = make_transform(pos[i], quat[i])
                np.testing.assert_allclose(actual[:3, 3], reference.xpos[child_id], atol=2e-6)
                np.testing.assert_allclose(
                    actual[:3, :3], reference.xmat[child_id].reshape(3, 3), atol=2e-6
                )
                site = actual @ local_site
                site_id = model.site("contain_region").id
                np.testing.assert_allclose(site[:3, 3], reference.site_xpos[site_id], atol=2e-6)
                np.testing.assert_allclose(
                    site[:3, :3], reference.site_xmat[site_id].reshape(3, 3), atol=2e-6
                )
            self.assertGreater(float(torch.linalg.vector_norm(pos - child.get_pos())), .01)
            for actual, expected in zip(
                entity.get_link_pose(root.idx_local), (root.get_pos(), root.get_quat())
            ):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            plain = unaligned._backend_entity.get_link("object")
            for actual, expected in zip(
                unaligned.get_link_pose("object"), (plain.get_pos(), plain.get_quat())
            ):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(BASKET.is_file() and SCENE.is_file(), "requires LIBERO basket assets")
    def test_real_basket_site_and_containment_use_the_authored_frame(self):
        import mujoco
        import yaml

        from unisis.synthesis.libero_goal_checker.bddl import (
            problem_from_scene_yaml,
        )
        from unisis.synthesis.libero_goal_checker.object_states import (
            LiberoObjectState,
            LiberoRegionState,
        )

        config = next(
            item for item in yaml.safe_load(SCENE.read_text())["entities"]
            if item["id"] == "basket_1"
        )
        sim = self.make_sim()
        basket = sim.add_entity({**config, "file": str(BASKET)})
        self.build(sim)
        model = mujoco.MjModel.from_xml_path(str(BASKET))
        reference = self.reference(model, config["position"], config["rotation"])
        point = np.array([.022606, .28255, .048078])
        object_entity = SimpleNamespace(config={}, get_pos=lambda: point.copy())
        entities = {"basket_1": basket, "alphabet_soup_1": object_entity}
        env = SimpleNamespace(require_entity=entities.__getitem__)
        problem = problem_from_scene_yaml(SCENE)
        region = LiberoRegionState(
            env, "basket_1_contain_region", problem, problem.region("basket_1_contain_region")
        )
        obj = LiberoObjectState(env, "alphabet_soup_1", problem)
        center, rotation, size = region._region_pose_size()
        site_id = model.site("contain_region").id
        np.testing.assert_allclose(center, reference.site_xpos[site_id], atol=2e-6)
        np.testing.assert_allclose(rotation, reference.site_xmat[site_id].reshape(3, 3), atol=2e-6)
        self.assertAlmostEqual(center[2], .06726683, delta=2e-6)
        self.assertTrue(region.check_contain(obj))
        point[:] = center + [float(np.abs(rotation @ size)[0]) + .001, 0, 0]
        self.assertFalse(region.check_contain(obj))


if __name__ == "__main__":
    unittest.main()
