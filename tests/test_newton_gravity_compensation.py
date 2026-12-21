"""Imported robots receive COM compensation while scene objects retain gravity."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

FREE_BODY = """<mujoco><worldbody><body name="body">
  <freejoint/><geom type="box" size=".02 .03 .04" mass="1"/>
</body></worldbody></mujoco>"""

PENDULUM = """<robot name="gravity_probe">
  <link name="base"><inertial><mass value="1"/>
    <inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/></inertial></link>
  <link name="arm"><inertial><origin xyz=".5 0 0"/><mass value="1"/>
    <inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/></inertial></link>
  <joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/>
    <axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="50" velocity="20"/></joint>
</robot>"""


@unittest.skipUnless(importlib.util.find_spec("newton"), "requires Newton")
class NewtonGravityCompensationTests(unittest.TestCase):
    def new_sim(self):
        from unisis import Unisis
        from unisis.engine.config import Device

        sim = Unisis(backend="newton", device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return sim, Path(directory.name)

    @staticmethod
    def build(sim, *, gravity=(0, 0, -9.81), substeps=1):
        from unisis.engine.config import SimOptionsConfig

        sim.create_scene(
            auto_build=False, show_viewer=False, enable_unity_sync=False,
            newton_solver="steel", steel_options={"drive_mode": "rows"},
            add_ground_plane=False,
            sim_options=SimOptionsConfig(dt=.002, substeps=substeps, gravity=gravity),
        )
        sim.build_scene()
        return sim.get_scene()

    def test_mjcf_compensation_is_per_body_dynamic_and_applied_each_substep(self):
        sim, directory = self.new_sim()
        path = directory / "free.xml"
        path.write_text(FREE_BODY)
        entities = [
            sim.add_entity({"type": "mjcf", "file": str(path), "position": [i, 0, 1],
                            "gravity_compensation": factor})
            for i, factor in enumerate((1, .5, 0))
        ]
        scene = self.build(sim, gravity=(1, -2, -9.81), substeps=3)
        initial = [entity.get_pos().copy() for entity in entities]
        for _ in range(40):
            sim.step()
        shifts = [np.asarray(entity.get_pos()) - pos for entity, pos in zip(entities, initial)]
        np.testing.assert_allclose(shifts[0], 0, atol=2e-6)
        self.assertLess(shifts[2][2], -.02)
        np.testing.assert_allclose(shifts[1], .5 * shifts[2], atol=3e-6)
        actual_gravity = scene.model.gravity.numpy()
        np.testing.assert_allclose(
            actual_gravity,
            np.broadcast_to((1, -2, -9.81), actual_gravity.shape),
            atol=1e-6,
        )
        body = entities[0]._backend_entity.body_start
        scene.queue_external_body_force(body, np.array([2, 0, 0]))
        sim.step()
        # Compensation removes weight, not inertia or response to other forces.
        self.assertGreater(float(scene.state_0.body_qd.numpy()[body, 0]), .003)
        self.assertTrue(scene._runtime_is_finite())

    def test_urdf_arm_compensation_cancels_gravity_torque(self):
        sim, directory = self.new_sim()
        path = directory / "arm.urdf"
        path.write_text(PENDULUM)
        entities = [
            sim.add_entity({"type": "urdf", "file": str(path), "position": [i * 2, 0, 1],
                            "use_fixed_base": True, "gravity_compensation": factor})
            for i, factor in enumerate((1, 0))
        ]
        scene = self.build(sim)
        for entity in entities:
            ids = entity.get_joint_indices(["hinge"])
            self.assertEqual(len(ids), 1)
            entity.set_joint_gains(0, 0, ids)
            entity.control_joint_forces([0], ids)
        for _ in range(50):
            sim.step()
        self.assertAlmostEqual(float(entities[0].get_dof_positions()[0]), 0, delta=2e-6)
        self.assertGreater(abs(float(entities[1].get_dof_positions()[0])), .05)
        self.assertTrue(scene._runtime_is_finite())

    def test_imported_compensation_requires_a_finite_fraction(self):
        from unisis.engine.newton_engine import NewtonBackendBody

        for kind in ("mjcf", "urdf"):
            for value in (-1, 1.1, np.nan, np.inf, [1], "invalid"):
                with self.subTest(kind=kind, value=value), self.assertRaises(ValueError):
                    NewtonBackendBody(0, "probe", kind, {"gravity_compensation": value})


if __name__ == "__main__":
    unittest.main()
