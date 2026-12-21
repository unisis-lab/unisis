"""Real Steel actuation checks: effort limits and passive properties affect motion."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

SLIDER = """<robot name="actuator_probe">
  <link name="base">
    <inertial><mass value="1"/><inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/></inertial>
  </link>
  <link name="slider">
    <inertial><mass value="1"/><inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/></inertial>
  </link>
  <joint name="slide" type="prismatic">
    <parent link="base"/><child link="slider"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="100" velocity="10"/>
  </joint>
</robot>"""


@unittest.skipUnless(importlib.util.find_spec("newton"), "requires Newton")
class NewtonActuatorPropertiesTests(unittest.TestCase):
    def build(self, drive_mode="rows"):
        from unisis import Unisis
        from unisis.engine.config import Device, SimOptionsConfig

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "slider.urdf"
        path.write_text(SLIDER)
        sim = Unisis(backend="newton", device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        # Prepend a free body so the slider's local index differs from its global DOF.
        sim.add_entity({"type": "box", "size": [.02] * 3, "position": [2, 0, 1], "collision": False})
        robot = sim.add_entity({"type": "urdf", "file": str(path), "use_fixed_base": True})
        sim.create_scene(
            auto_build=False,
            show_viewer=False,
            enable_unity_sync=False,
            newton_solver="steel",
            steel_options={"drive_mode": drive_mode},
            sim_options=SimOptionsConfig(dt=.002, gravity=(0, 0, 0), substeps=1),
        )
        sim.build_scene()
        scene = sim.get_scene()
        scene.nan_recovery = "raise"
        return sim, scene, robot

    def test_position_and_force_effort_limits_and_runtime_passive_properties(self):
        sim, scene, robot = self.build()
        local = robot.get_joint_indices(["slide"])
        self.assertEqual(len(local), 1)
        global_dof = robot._backend_entity._global_dof_indices[local[0]]
        self.assertNotEqual(global_dof, local[0])
        original_limits = scene.model.joint_effort_limit.numpy().copy()
        robot.set_joint_force_range(-2, 2, local)
        changed_limits = scene.model.joint_effort_limit.numpy()
        expected_limits = original_limits.copy()
        expected_limits[global_dof] = 2
        np.testing.assert_array_equal(changed_limits, expected_limits)
        robot.set_joint_passive_properties(damping=0, armature=1, frictionloss=0, joint_indices=local)
        robot.set_joint_gains(1000, 0, local)
        robot.control_joint_positions([.5], local)
        sim.step()
        # Unit slider mass + unit armature, driven at the 2 N limit for 2 ms.
        self.assertAlmostEqual(float(robot.get_dof_velocities(local)[0]), .002, delta=2e-5)

        robot.set_dofs_position([0], local)
        robot.control_joint_forces([100], local)
        self.assertEqual(float(scene.control.joint_f.numpy()[global_dof]), 2)
        sim.step()
        self.assertAlmostEqual(float(robot.get_dof_velocities(local)[0]), .002, delta=2e-5)

        robot.set_dofs_position([0], local)
        robot.set_joint_passive_properties(armature=0, joint_indices=local)
        sim.step()
        # The narrower inertial notification refreshes Steel's factored mass.
        self.assertAlmostEqual(float(robot.get_dof_velocities(local)[0]), .004, delta=2e-5)
        robot.control_joint_forces([0], local)
        robot.set_joint_passive_properties(damping=100, joint_indices=local)
        before = float(robot.get_dof_velocities(local)[0])
        sim.step()
        after = float(robot.get_dof_velocities(local)[0])
        self.assertGreater(after, 0)
        self.assertLess(after, before * .95)
        self.assertTrue(scene._runtime_is_finite())
        scene.solver.check_constraint_capacity()

    def test_unsupported_friction_and_invalid_limits_do_not_mutate_model(self):
        _, scene, robot = self.build()
        local = robot.get_joint_indices(["slide"])
        before = scene.model.joint_damping.numpy().copy()
        with self.assertRaisesRegex(NotImplementedError, "CUDA"):
            robot.set_joint_passive_properties(damping=100, frictionloss=1, joint_indices=local)
        np.testing.assert_array_equal(scene.model.joint_damping.numpy(), before)
        limits = scene.model.joint_effort_limit.numpy().copy()
        for lower, upper in ((-1, 2), (0, 0), (-np.inf, np.inf), (1, -1)):
            with self.subTest(lower=lower, upper=upper), self.assertRaises(ValueError):
                robot.set_joint_force_range(lower, upper, local)
        np.testing.assert_array_equal(scene.model.joint_effort_limit.numpy(), limits)

    def test_augmented_drives_reject_full_effort_limit_contract(self):
        _, _, robot = self.build(drive_mode="augmented")
        with self.assertRaisesRegex(NotImplementedError, "drive_mode='rows'"):
            robot.set_joint_force_range(-20, 20, robot.get_joint_indices(["slide"]))

    def test_reset_restores_position_mode_with_gains_configured_after_baseline(self):
        sim, scene, robot = self.build()
        ids = robot.get_joint_indices(["slide"])
        dof = robot._backend_entity._global_dof_indices[ids[0]]
        robot.set_joint_gains(100, 10, ids)
        robot.control_joint_positions([.1], ids)
        scene.save_reset_baseline()
        # Policy gripper configuration happens after the environment snapshots
        # the initialized robot; those gains must survive subsequent resets.
        robot.set_joint_gains(1000, 0, ids)
        robot.set_joint_force_range(-20, 20, ids)
        for _ in range(2):
            robot.control_joint_forces([-20], ids)
            sim.step()
            self.assertEqual(float(scene.model.joint_target_ke.numpy()[dof]), 0)
            sim.reset_scene()
            self.assertNotIn(ids[0], robot._force_mode)
            self.assertEqual(float(scene.model.joint_target_ke.numpy()[dof]), 1000)
            self.assertEqual(float(scene.model.joint_target_kd.numpy()[dof]), 0)
            self.assertEqual(float(scene.control.joint_f.numpy()[dof]), 0)
            np.testing.assert_allclose(robot.get_dof_positions(ids), [0], atol=1e-8)
            sim.step()
            # With no new position command, the restored drive already acts.
            self.assertAlmostEqual(float(robot.get_dof_velocities(ids)[0]), .04, delta=2e-5)

    def test_reset_restores_force_mode_and_honors_new_gains_and_effort_limit(self):
        sim, scene, robot = self.build()
        ids = robot.get_joint_indices(["slide"])
        dof = robot._backend_entity._global_dof_indices[ids[0]]
        robot.set_joint_gains(100, 10, ids)
        robot.control_joint_forces([4], ids)
        scene.save_reset_baseline()
        robot.set_joint_gains(1000, 0, ids)  # Reconfigure while the drive is disabled.
        robot.set_joint_force_range(-2, 2, ids)
        for _ in range(2):
            robot.control_joint_positions([.5], ids)
            self.assertEqual(float(scene.model.joint_target_ke.numpy()[dof]), 1000)
            sim.step()
            sim.reset_scene()
            self.assertIn(ids[0], robot._force_mode)
            self.assertEqual(float(scene.model.joint_target_ke.numpy()[dof]), 0)
            self.assertEqual(float(scene.model.joint_target_kd.numpy()[dof]), 0)
            self.assertEqual(float(scene.control.joint_f.numpy()[dof]), 2)
            np.testing.assert_allclose(robot.get_dof_positions(ids), [0], atol=1e-8)
            sim.step()
            self.assertAlmostEqual(float(robot.get_dof_velocities(ids)[0]), .004, delta=2e-5)


if __name__ == "__main__":
    unittest.main()
