"""Real CPU integration checks for Newton's Steel solver (no learned policy)."""

import importlib.util
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np

FR3_URDF = (
    Path(__file__).resolve().parents[1]
    / "assets/franka_emika_panda/urdf/fr3_franka_hand.urdf"
)

SLIDER_URDF = """<?xml version="1.0"?>
<robot name="steel_test_slider">
  <link name="base">
    <inertial><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
  </link>
  <link name="slider">
    <inertial><mass value="1"/><inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/></inertial>
    <visual><geometry><box size="0.05 0.05 0.05"/></geometry></visual>
    <collision><geometry><box size="0.05 0.05 0.05"/></geometry></collision>
  </link>
  <joint name="slide" type="prismatic">
    <parent link="base"/><child link="slider"/><origin xyz="0 0 0.3"/>
    <axis xyz="1 0 0"/><limit lower="-0.2" upper="0.2" effort="20" velocity="1"/>
  </joint>
</robot>
"""


@unittest.skipUnless(importlib.util.find_spec("newton"), "requires Newton 1.8+")
class NewtonSteelTests(unittest.TestCase):
    def new_sim(self):
        from unisis import Unisis
        from unisis.engine.config import Device

        sim = Unisis(backend="newton", device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        return sim

    def build(
        self, sim, *, options=None, gravity=(0, 0, -9.81), camera=False, dt=1 / 240
    ):
        from newton.solvers import SolverSteel

        from unisis.engine.config import SimOptionsConfig

        sim.create_scene(
            auto_build=False,
            show_viewer=False,
            enable_unity_sync=False,
            newton_solver="steel",
            steel_options=options or {},
            sim_options=SimOptionsConfig(dt=dt, substeps=1, gravity=gravity),
        )
        handle = None
        if camera:
            handle = sim.add_scene_camera(
                {
                    "pos": [0.6, -0.7, 0.5],
                    "lookat": [0, 0, 0.08],
                    "res": [64, 48],
                    "fov": 50,
                    "output": ["rgb", "depth"],
                }
            )
        sim.build_scene()
        scene = sim.get_scene()
        scene.nan_recovery = "raise"
        self.assertIsInstance(scene.solver, SolverSteel)
        self.assertEqual(str(scene.model.device), "cpu")
        return scene, handle

    def test_rigid_contact_reset_and_camera_use_real_steel(self):
        sim = self.new_sim()
        box = sim.add_entity(
            {"type": "box", "size": [0.1] * 3, "position": [0, 0, 0.3]}
        )
        scene, camera = self.build(sim, camera=True)
        initial = scene.state_0.joint_q.numpy().copy()
        heights = []
        for _ in range(240):
            sim.step()
            heights.append(float(box._backend_entity.get_pos()[2]))
        first = scene.state_0.body_q.numpy().copy()
        contact_count = int(scene.contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(contact_count, 0)
        self.assertLess(heights[30], heights[0] - 0.03)
        self.assertTrue(0.045 < heights[-1] < 0.065, heights[-1])
        self.assertLess(float(np.ptp(heights[-30:])), 0.001)
        scene.solver.check_constraint_capacity()
        with patch.object(scene.solver, "reset", wraps=scene.solver.reset) as reset:
            sim.reset_scene()
            self.assertGreater(reset.call_count, 0)
        np.testing.assert_array_equal(scene.state_0.joint_q.numpy(), initial)
        for _ in range(240):
            sim.step()
        np.testing.assert_allclose(
            scene.state_0.body_q.numpy(), first, atol=1e-5, rtol=0
        )
        image = sim.get_sensor_output(camera)
        self.assertEqual(image["rgb"].shape, (48, 64, 3))
        self.assertEqual(image["depth"].shape, (48, 64))
        self.assertTrue(np.isfinite(image["depth"]).all())
        self.assertGreater(float(np.std(image["rgb"])), 1)
        self.evidence_arrays = {
            "rgb": image["rgb"],
            "depth": image["depth"],
            "drop_heights": np.asarray(heights),
        }
        self.evidence = {
            "solver": type(scene.solver).__name__,
            "device": str(scene.model.device),
            "rest_height_m": heights[-1],
            "contacts": contact_count,
            "reset_repeat_max_abs": float(
                np.max(np.abs(scene.state_0.body_q.numpy() - first))
            ),
            "camera_shape": list(image["rgb"].shape),
        }

    def test_articulation_drive_and_teleport_reset_solver_history(self):
        sim = self.new_sim()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        urdf = Path(directory.name) / "slider.urdf"
        urdf.write_text(SLIDER_URDF)
        robot = sim.add_entity(
            {"type": "urdf", "file": str(urdf), "use_fixed_base": True}
        )
        marker = sim.add_entity(
            {
                "type": "box",
                "size": [0.02] * 3,
                "position": [0.4, 0, 0.4],
                "gravity_compensation": 1.0,
                "collision": False,
            }
        )
        scene, _ = self.build(sim, options={"drive_mode": "rows"}, gravity=(0, 0, 0))
        indices = robot.get_joint_indices(["slide"])
        robot.set_joint_gains([100], [20], indices)
        robot.control_joint_positions([0.12], indices)
        for _ in range(300):
            sim.step()
        position = float(robot.get_dof_positions()[0])
        self.assertAlmostEqual(position, 0.12, delta=0.01)
        robot.control_joint_positions([0.4], indices)
        for _ in range(240):
            sim.step()
        limited_position = float(robot.get_dof_positions()[0])
        self.assertTrue(0.18 < limited_position <= 0.205, limited_position)
        before = robot.get_dof_positions().copy()
        with patch.object(scene.solver, "reset", wraps=scene.solver.reset) as reset:
            marker.set_position([0.5, 0.1, 0.4])
            marker.sync_to_backend()
            self.assertGreater(reset.call_count, 0)
        np.testing.assert_array_equal(robot.get_dof_positions(), before)
        with patch.object(scene.solver, "reset", wraps=scene.solver.reset) as reset:
            robot.set_dofs_position([-0.1], indices)
            robot.zero_all_dofs_velocity()
            self.assertGreater(reset.call_count, 0)
        robot.control_joint_positions([-0.1], indices)
        for _ in range(30):
            sim.step()
        self.assertAlmostEqual(float(robot.get_dof_positions()[0]), -0.1, delta=0.002)
        scene.solver.check_constraint_capacity()
        self.assertTrue(scene._runtime_is_finite())
        self.evidence = {
            "target_m": 0.12,
            "driven_position_m": position,
            "limited_position_m": limited_position,
            "teleport_position_m": float(robot.get_dof_positions()[0]),
            "finite": True,
        }

    def test_invalid_solver_and_options_never_fall_back(self):
        cases = [
            {"newton_solver": "steeel"},
            {"newton_solver": ""},
            {"newton_solver": 0},
            {"newton_solver": False},
            {"newton_solver": "steel", "steel_options": {"not_an_option": True}},
            {"newton_solver": "steel", "steel_options": []},
            {"newton_solver": "xpbd", "steel_options": {"iterations": 4}},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                sim = self.new_sim()
                with self.assertRaises((TypeError, ValueError)):
                    sim.create_scene(
                        show_viewer=False, enable_unity_sync=False, **kwargs
                    )

    @unittest.skipUnless(FR3_URDF.is_file(), "requires Franka FR3 assets")
    def test_default_franka_preserves_shape_gap_and_tracks_without_overflow(self):
        import newton

        from examples.robot.franka._model import FR3_INITIAL_POSE, JOINTS_FR3

        sim = self.new_sim()
        robot = sim.add_entity(
            {"type": "urdf", "file": str(FR3_URDF), "use_fixed_base": True}
        )
        # Leave self-collision and collapse enabled; use the default capacity.
        original_import = newton.ModelBuilder.add_urdf
        with (
            patch.dict(os.environ, {"UNISIS_NEWTON_RIGID_GAP": "0.001"}),
            patch.object(
                newton.ModelBuilder,
                "add_urdf",
                autospec=True,
                side_effect=original_import,
            ) as import_urdf,
        ):
            scene, _ = self.build(sim, dt=0.002)
        self.assertTrue(import_urdf.call_args.kwargs["enable_self_collisions"])
        authored_links = len(ET.parse(FR3_URDF).getroot().findall("link"))
        self.assertLess(scene.model.body_count, authored_links)
        self.assertEqual(scene.solver.articulation_constraint_max, 256)
        body = robot._backend_entity
        owners = scene.model.shape_body.numpy()
        robot_shapes = (owners >= body.body_start) & (owners < body.body_end)
        gaps = scene.model.shape_gap.numpy()[robot_shapes]
        self.assertGreater(gaps.size, 0)
        np.testing.assert_allclose(gaps, 0.001, atol=1e-8, rtol=0)
        indices = robot.get_joint_indices(list(JOINTS_FR3))
        robot.set_dofs_position(FR3_INITIAL_POSE, indices)
        robot.set_joint_gains(
            [4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100],
            [450, 450, 350, 350, 200, 200, 200, 10, 10],
            indices,
        )
        robot.control_joint_positions(FR3_INITIAL_POSE, indices)
        maximum_error = 0.0
        for _ in range(100):
            sim.step()
            q = robot.get_dof_positions()
            self.assertTrue(np.isfinite(q).all())
            maximum_error = max(
                maximum_error, float(np.max(np.abs(q - FR3_INITIAL_POSE)))
            )
        self.assertLess(maximum_error, 0.03)
        scene.solver.check_constraint_capacity()
        self.evidence = {
            "default_fr3_steps": 100,
            "self_collisions": True,
            "collapsed_body_count": scene.model.body_count,
            "articulation_constraint_max": scene.solver.articulation_constraint_max,
            "shape_gap_m": float(gaps.max()),
            "max_joint_error": maximum_error,
        }

    def test_collapsed_urdf_preserves_custom_gravity_and_gap(self):
        sim = self.new_sim()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        urdf = Path(directory.name) / "slider.urdf"
        urdf.write_text(SLIDER_URDF)
        robot = sim.add_entity(
            {"type": "urdf", "file": str(urdf), "use_fixed_base": True}
        )
        gravity = (1.25, -0.5, -3.25)
        with patch.dict(os.environ, {"UNISIS_NEWTON_RIGID_GAP": "0.0025"}):
            scene, _ = self.build(sim, gravity=gravity)
        actual_gravity = scene.model.gravity.numpy()
        np.testing.assert_allclose(
            actual_gravity,
            np.broadcast_to(gravity, actual_gravity.shape),
            atol=1e-7,
            rtol=0,
        )
        body = robot._backend_entity
        owners = scene.model.shape_body.numpy()
        robot_shapes = (owners >= body.body_start) & (owners < body.body_end)
        gaps = scene.model.shape_gap.numpy()[robot_shapes]
        self.assertGreater(gaps.size, 0)
        np.testing.assert_allclose(gaps, 0.0025, atol=1e-8, rtol=0)

    def test_insufficient_constraint_capacity_raises_instead_of_accepting_step(self):
        sim = self.new_sim()
        sim.add_entity({"type": "box", "size": [0.1] * 3, "position": [0, 0, 0.05]})
        scene, _ = self.build(
            sim,
            options={"free_body_constraint_max": 1, "warn_constraint_overflow": False},
        )
        # Four ground contacts cannot fit in one row; an otherwise finite step
        # must be rejected rather than returned as a usable transition.
        with self.assertRaisesRegex(RuntimeError, "dropped contacts|capacity"):
            sim.step()
        self.assertTrue(np.any(scene.solver.constraint_overflow.numpy()))

    def test_cpu_rejects_cuda_only_friction_option(self):
        sim = self.new_sim()
        sim.add_entity({"type": "box", "size": [0.1] * 3, "position": [0, 0, 0.3]})
        with self.assertRaises(NotImplementedError):
            self.build(sim, options={"enable_joint_friction": True})

    def test_gradients_are_rejected_before_scene_build(self):
        from unisis.engine.config import SimOptionsConfig

        sim = self.new_sim()
        with self.assertRaisesRegex(NotImplementedError, "differentiable|gradient"):
            sim.create_scene(
                newton_solver="steel",
                auto_build=False,
                enable_unity_sync=False,
                sim_options=SimOptionsConfig(requires_grad=True),
            )

    def test_warmstart_allocates_matching_contacts_and_steps(self):
        sim = self.new_sim()
        sim.add_entity({"type": "box", "size": [0.1] * 3, "position": [0, 0, 0.05]})
        scene, _ = self.build(sim, options={"contact_warmstart": True})
        self.assertIsNotNone(scene.contacts.rigid_contact_match_index)
        for _ in range(3):
            sim.step()
        scene.solver.check_constraint_capacity()
        self.assertGreater(int(scene.contacts.rigid_contact_count.numpy()[0]), 0)
        self.assertTrue(scene._runtime_is_finite())
        with patch.object(
            scene._collision_pipeline,
            "reset_contact_matching",
            wraps=scene._collision_pipeline.reset_contact_matching,
        ) as reset_matching:
            sim.reset_scene()
            self.assertGreater(reset_matching.call_count, 0)
        for _ in range(3):
            sim.step()
        scene.solver.check_constraint_capacity()

    def test_explicit_steel_is_not_overridden_by_mjcf_import(self):
        sim = self.new_sim()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "box.xml"
        path.write_text(
            '<mujoco><worldbody><body pos="0 0 0.3"><freejoint/><geom type="box" size="0.05 0.05 0.05" mass="1"/></body></worldbody></mujoco>'
        )
        sim.add_entity({"type": "mjcf", "file": str(path)})
        scene, _ = self.build(sim)
        sim.step()
        self.assertTrue(scene._runtime_is_finite())

    def test_explicit_gravity_overrides_mjcf_disable_flag(self):
        sim = self.new_sim()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "gravity_disabled.xml"
        path.write_text(
            '<mujoco><option><flag gravity="disable"/></option>'
            '<worldbody><body pos="0 0 0.3"><freejoint/>'
            '<geom type="box" size="0.05 0.05 0.05" mass="1"/>'
            '</body></worldbody></mujoco>'
        )
        sim.add_entity({"type": "mjcf", "file": str(path)})
        gravity = (1.25, -0.5, -3.25)
        scene, _ = self.build(sim, gravity=gravity)
        actual = scene.model.gravity.numpy()
        np.testing.assert_allclose(
            actual, np.broadcast_to(gravity, actual.shape), atol=1e-7, rtol=0
        )

    def test_explicit_xpbd_still_uses_xpbd(self):
        from newton.solvers import SolverXPBD

        sim = self.new_sim()
        sim.add_entity({"type": "box", "size": [0.1] * 3, "position": [0, 0, 0.3]})
        sim.create_scene(
            newton_solver="xpbd", show_viewer=False, enable_unity_sync=False
        )
        self.assertIsInstance(sim.get_scene().solver, SolverXPBD)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires MuJoCo")
    def test_explicit_mujoco_still_uses_native_mujoco_cpu(self):
        from newton.solvers import SolverMuJoCo

        sim = self.new_sim()
        sim.add_entity({"type": "box", "size": [0.1] * 3, "position": [0, 0, 0.3]})
        sim.create_scene(
            newton_solver="mujoco",
            mujoco_use_cpu=True,
            mujoco_nconmax=16,
            mujoco_njmax=32,
            show_viewer=False,
            enable_unity_sync=False,
        )
        self.assertIsInstance(sim.get_scene().solver, SolverMuJoCo)
        sim.get_scene().nan_recovery = "raise"
        sim.step()
        self.assertTrue(sim.get_scene()._runtime_is_finite())


if __name__ == "__main__":
    unittest.main()
