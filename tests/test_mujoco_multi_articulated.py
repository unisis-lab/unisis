"""Tests for multiple URDF and mixed URDF/MJCF scenes in MuJoCo."""

import importlib.util
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

ARM_URDF = """<robot name="hinge_arm">
  <link name="base"><inertial><mass value="1"/>
    <inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/></inertial></link>
  <link name="link1"><inertial><origin xyz=".25 0 0"/><mass value="0.5"/>
    <inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/></inertial>
    <collision><origin xyz=".25 0 0"/><geometry><box size=".5 .04 .04"/></geometry></collision></link>
  <joint name="hinge" type="revolute"><parent link="base"/><child link="link1"/>
    <axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="50" velocity="20"/></joint>
</robot>"""

FREE_MJCF = """<mujoco><worldbody><body name="box_body">
  <freejoint/><geom type="box" size=".03 .03 .03" mass="1"/>
</body></worldbody></mujoco>"""


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires MuJoCo")
class MuJoCoMultiArticulatedTests(unittest.TestCase):
    def _init_sim(self):
        from unisis import Unisis
        from unisis.engine.config import Device

        sim = Unisis(backend="mujoco", device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        return sim

    def test_multiple_urdf_arms_independent_control_and_poses(self):
        from unisis.engine.config import SimOptionsConfig

        with tempfile.TemporaryDirectory() as tmpdir:
            urdf_path = Path(tmpdir) / "arm.urdf"
            urdf_path.write_text(ARM_URDF, encoding="utf-8")

            sim = self._init_sim()
            left = sim.add_entity(
                {
                    "type": "urdf",
                    "id": "arm_left",
                    "file": str(urdf_path),
                    "position": [0.0, 0.0, 1.0],
                    "fixed": True,
                }
            )
            right = sim.add_entity(
                {
                    "type": "urdf",
                    "id": "arm_right",
                    "file": str(urdf_path),
                    "position": [2.0, 0.0, 1.0],
                    "fixed": True,
                }
            )
            sim.create_scene(
                auto_build=False,
                show_viewer=False,
                enable_unity_sync=False,
                add_default_ground=False,
                sim_options=SimOptionsConfig(dt=0.002, substeps=1, gravity=(0.0, 0.0, 0.0)),
            )
            sim.build_scene()

            id_left = left.get_joint_indices(["hinge"])
            id_right = right.get_joint_indices(["hinge"])
            self.assertNotEqual(id_left, id_right)

            left.control_joint_positions([0.6], id_left)
            right.control_joint_positions([-0.6], id_right)
            for _ in range(120):
                sim.step()

            q_left = float(left.get_dof_positions(id_left)[0])
            q_right = float(right.get_dof_positions(id_right)[0])
            self.assertGreater(q_left, 0.2)
            self.assertLess(q_right, -0.2)

            p_left = np.asarray(left.get_link_pose("link1")[0])
            p_right = np.asarray(right.get_link_pose("link1")[0])
            self.assertAlmostEqual(float(p_left[0]), 0.0, delta=0.2)
            self.assertAlmostEqual(float(p_right[0]), 2.0, delta=0.2)

    def test_mixed_urdf_and_mjcf_entities_in_one_scene(self):
        from unisis.engine.config import SimOptionsConfig

        with tempfile.TemporaryDirectory() as tmpdir:
            urdf_path = Path(tmpdir) / "arm.urdf"
            urdf_path.write_text(ARM_URDF, encoding="utf-8")
            mjcf_path = Path(tmpdir) / "box.xml"
            mjcf_path.write_text(FREE_MJCF, encoding="utf-8")

            sim = self._init_sim()
            sim.add_entity({"type": "plane"})
            arm = sim.add_entity(
                {
                    "type": "urdf",
                    "id": "urdf_arm",
                    "file": str(urdf_path),
                    "position": [0.0, 0.0, 1.0],
                    "fixed": True,
                    "gravity_compensation": 1.0,
                }
            )
            dyn_box = sim.add_entity(
                {
                    "type": "mjcf",
                    "id": "dyn_box",
                    "file": str(mjcf_path),
                    "position": [1.0, 0.0, 1.0],
                    "fixed": False,
                }
            )
            fixed_box = sim.add_entity(
                {
                    "type": "mjcf",
                    "id": "fixed_box",
                    "file": str(mjcf_path),
                    "position": [1.5, 0.0, 1.0],
                    "fixed": True,
                }
            )
            sim.create_scene(
                auto_build=False,
                show_viewer=False,
                enable_unity_sync=False,
                add_default_ground=False,
                sim_options=SimOptionsConfig(dt=0.002, substeps=1, gravity=(0.0, 0.0, -9.81)),
            )
            sim.build_scene()

            jid = arm.get_joint_indices(["hinge"])
            arm.control_joint_positions([0.5], jid)
            z0_dyn = float(np.asarray(dyn_box.get_pos())[2])
            z0_fix = float(np.asarray(fixed_box.get_pos())[2])
            for _ in range(80):
                sim.step()

            q_arm = float(arm.get_dof_positions(jid)[0])
            dz_dyn = float(np.asarray(dyn_box.get_pos())[2]) - z0_dyn
            dz_fix = float(np.asarray(fixed_box.get_pos())[2]) - z0_fix
            self.assertGreater(q_arm, 0.15)
            self.assertLess(dz_dyn, -0.02)
            self.assertAlmostEqual(dz_fix, 0.0, delta=1e-4)

    def test_attach_implicitfast_mjcf_with_primitives_emits_no_integrator_conflict(self):
        import mujoco

        from unisis.engine.config import SimOptionsConfig

        with tempfile.TemporaryDirectory() as tmpdir:
            mjcf_path = Path(tmpdir) / "implicit_arm.xml"
            mjcf_path.write_text(
                "<mujoco><option integrator='implicitfast'/><worldbody>"
                "<body name='b0'><freejoint/><geom type='box' size='.04 .04 .04' mass='1'/></body>"
                "</worldbody></mujoco>",
                encoding="utf-8",
            )
            sim = self._init_sim()
            sim.add_entity({"type": "plane"})
            sim.add_entity({"type": "box", "id": "extra_box", "size": [0.1, 0.1, 0.1], "position": [0.5, 0.0, 0.05]})
            sim.add_entity({"type": "mjcf", "id": "arm", "file": str(mjcf_path), "position": [0.0, 0.0, 0.1]})
            sim.create_scene(
                auto_build=False,
                show_viewer=False,
                enable_unity_sync=False,
                add_default_ground=False,
                sim_options=SimOptionsConfig(dt=0.002, substeps=1, gravity=(0.0, 0.0, -9.81)),
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                sim.build_scene()
            conflicts = [
                str(w.message) for w in caught if "Attach conflict" in str(w.message)
            ]
            self.assertEqual(conflicts, [])
            self.assertEqual(
                int(sim.get_scene().model.opt.integrator),
                int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST),
            )


if __name__ == "__main__":
    unittest.main()
