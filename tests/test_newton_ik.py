"""Newton IK must query physics without teleporting other entities."""

import importlib.util
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HAS_NEWTON = importlib.util.find_spec("newton") is not None
URDF = (
    Path(__file__).resolve().parents[1]
    / "assets/franka_emika_panda/urdf/fr3_franka_hand.urdf"
)


@unittest.skipUnless(HAS_NEWTON and URDF.is_file(), "requires Newton and Franka assets")
class NewtonIKTests(unittest.TestCase):
    def setUp(self):
        from examples.robot.franka._model import FR3_INITIAL_POSE, JOINTS_FR3
        from unisis import Unisis
        from unisis.engine.config import Device, RigidOptionsConfig, SimOptionsConfig

        self.sim = Unisis(backend="newton", device=Device.CPU, service=None)
        self.sim.initialize()
        self.addCleanup(self.sim.close_scene)
        # Importing/collapsing a robot must not reindex a previously added free body.
        self.marker = self.sim.add_entity(
            {
                "type": "box",
                "size": [0.05] * 3,
                "position": [0.5, 0, 0.3],
                "gravity_compensation": 1.0,
                "collision": False,
            }
        )
        self.robot = self.sim.add_entity(
            {
                "type": "urdf",
                "file": str(URDF),
                "use_fixed_base": True,
            }
        )
        self.sim.create_scene(
            auto_build=False,
            show_viewer=False,
            enable_unity_sync=False,
            sim_options=SimOptionsConfig(dt=0.002, gravity=(0, 0, -9.81)),
            rigid_options=RigidOptionsConfig(iterations=100),
        )
        self.sim.build_scene()
        self.scene = self.sim.get_scene()
        self.scene.nan_recovery = "raise"
        self.indices = self.robot.get_joint_indices(list(JOINTS_FR3))
        self.robot.set_dofs_position(FR3_INITIAL_POSE, self.indices)
        self.robot.set_joint_gains(
            [4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100],
            [450, 450, 350, 350, 200, 200, 200, 10, 10],
            self.indices,
        )

    def snapshot(self):
        return [
            (arr, arr.numpy().copy())
            for owner in (self.scene.model, self.scene.state_0, self.scene.state_1)
            for name in ("joint_q", "joint_qd", "body_q", "body_qd")
            if (arr := getattr(owner, name, None)) is not None
        ]

    def test_ik_is_read_only_including_failure_and_error_query(self):
        # Give maximal-coordinate state a residual which FK must not erase.
        state = self.scene.state_0
        poses = state.body_q.numpy()
        poses[-1, 0] += 0.001
        state.body_q.assign(poses)
        for return_error in (False, True):
            before = self.snapshot()
            result = self.robot.inverse_kinematics(
                [0.5, 0, 0.3],
                "fr3_hand_tcp",
                return_error=return_error,
            )
            self.assertTrue(np.isfinite(result[0]).all())
            if return_error:
                self.assertLess(result[1], 0.01)
            for arr, expected in before:
                np.testing.assert_array_equal(arr.numpy(), expected)
        with patch.object(
            self.robot._ik_solver, "step", side_effect=RuntimeError("injected")
        ):
            before = self.snapshot()
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.robot.inverse_kinematics([0.5, 0, 0.3], "fr3_hand_tcp")
            for arr, expected in before:
                np.testing.assert_array_equal(arr.numpy(), expected)

    def test_moving_marker_preserves_robot_physics(self):
        # Physics advances independently of model.joint_q; leave the latter stale.
        self.robot.control_joint_positions(
            [0.1, -0.5, 0.1, -2, 0.1, 1.4, 0.7, 0.03, 0.03], self.indices
        )
        for _ in range(10):
            self.sim.step()
        be = self.robot._backend_entity
        before = self.snapshot()
        self.marker.set_position([0.6, 0.1, 0.4])
        self.marker.sync_to_backend()
        for arr, old in before:
            new = arr.numpy()
            if old.ndim == 2:  # body transforms/velocities
                np.testing.assert_array_equal(
                    new[be.body_start : be.body_end], old[be.body_start : be.body_end]
                )
            else:
                indices = (
                    be._global_q_coord_indices
                    if len(old) == self.scene.model.joint_coord_count
                    else be._global_dof_indices
                )
                np.testing.assert_array_equal(new[indices], old[indices])
        pose = self.scene.state_0.body_q.numpy()[self.marker._backend_entity.body_start]
        np.testing.assert_allclose(pose[:3], [0.6, 0.1, 0.4], atol=1e-6)

    def test_collapsed_frames_and_inertial_properties(self):
        import xml.etree.ElementTree as ET

        be = self.robot._backend_entity
        model = self.scene.model
        names = {link["name"].split("/")[-1] for link in self.robot.get_links()}
        authored = ET.parse(URDF).getroot()
        self.assertEqual(
            names, {link.attrib["name"] for link in authored.findall("link")}
        )
        masses = model.body_mass.numpy()[be.body_start : be.body_end]
        self.assertTrue((masses > 0).all())
        expected_mass = sum(
            float(m.attrib["value"]) for m in authored.findall("link/inertial/mass")
        )
        self.assertAlmostEqual(float(masses.sum()), expected_mass, places=4)
        # TCP is a retained coordinate frame on the merged hand, not the body's origin.
        tcp = np.array(self.robot.get_link("fr3_hand_tcp")["position"])
        hand = np.array(self.robot.get_link("fr3_hand")["position"])
        self.assertGreater(np.linalg.norm(tcp - hand), 0.05)
        self.assertEqual(len(self.indices), 9)
        # Damping from URDF is physical damping, independent of the servo gains.
        dofs = be._global_dof_indices
        np.testing.assert_allclose(model.joint_damping.numpy()[dofs[:7]], [0.003] * 7)
        np.testing.assert_allclose(
            model.joint_target_kd.numpy()[dofs[:7]], [450, 450, 350, 350, 200, 200, 200]
        )

    def test_local_reset_preserves_other_coordinates_and_velocity_reset_preserves_pose(
        self,
    ):
        self.robot.control_joint_positions(
            [0.3, -0.6, 0.2, -2, 0.1, 1.4, 0.7, 0.03, 0.03], self.indices
        )
        for _ in range(60):
            self.sim.step()
        q = self.robot.get_dof_positions().copy()
        velocity = self.robot.get_dof_velocities().copy()
        self.robot.set_dofs_position([float(q[-1])], [self.indices[-1]])
        np.testing.assert_array_equal(self.robot.get_dof_positions()[:-1], q[:-1])
        np.testing.assert_array_equal(
            self.robot.get_dof_velocities()[:-1], velocity[:-1]
        )
        pose = self.scene.state_0.body_q.numpy().copy()
        self.robot.zero_all_dofs_velocity()
        np.testing.assert_array_equal(self.scene.state_0.body_q.numpy(), pose)
        np.testing.assert_array_equal(self.robot.get_dof_velocities(), np.zeros(9))

    def test_zero_gains_and_force_position_mode_switch(self):
        robot, model, control = self.robot, self.scene.model, self.scene.control
        g = robot._backend_entity._global_dof_indices[0]
        robot.set_joint_gains([0], [0], [0])
        robot.control_joint_positions([0.1], [0])
        self.assertEqual(model.joint_target_ke.numpy()[g], 0)
        self.assertEqual(model.joint_target_kd.numpy()[g], 0)
        robot.set_joint_gains([123], [12], [0])
        robot.control_joint_forces([5], [0])
        self.assertEqual(control.joint_f.numpy()[g], 5)
        self.assertEqual(model.joint_target_ke.numpy()[g], 0)
        self.assertEqual(model.joint_target_kd.numpy()[g], 0)
        robot.control_joint_positions([0.1], [0])
        self.assertEqual(control.joint_f.numpy()[g], 0)
        self.assertEqual(model.joint_target_ke.numpy()[g], 123)
        self.assertEqual(model.joint_target_kd.numpy()[g], 12)
        with self.assertRaises(NotImplementedError):
            robot.set_joint_force_range(-1, 1, [0])

    def test_full_target_cycle_uses_physics_without_recovery(self):
        errors = []
        for step in range(900):
            t = step * 0.002
            angle = 2 * math.pi * 0.6 * t
            target = [
                0.5,
                0.2 * math.sin(angle),
                0.15 + 0.15 * (1 + math.sin(angle - math.pi / 2)),
            ]
            self.marker.set_position(target)
            self.marker.sync_to_backend()
            (q,) = self.robot.inverse_kinematics(target, "fr3_link7")
            self.robot.control_joint_positions(q, self.indices)
            self.sim.step()
            self.assertTrue(self.scene._runtime_is_finite())
            if step >= 400:
                actual = np.array(self.robot.get_link("fr3_link7")["position"])
                errors.append(np.linalg.norm(actual - target))
        self.assertEqual(self.scene.cur_step_global, 900)
        self.assertLess(max(errors), 0.1)
        self.assertLess(float(np.mean(errors)), 0.07)


if __name__ == "__main__":
    unittest.main()
