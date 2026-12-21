"""Public operations must preserve model semantics and unrelated state."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires MuJoCo")
class MuJoCoContracts(unittest.TestCase):
    def test_urdf_adjacent_base_filter_and_plane_sync_binding(self):
        from unisis import Unisis
        from unisis.engine.config import Device
        from unisis.engine.data.collectors.mujoco_state import MuJoCoStateCollector
        xml = '''<robot name="overlap">
          <link name="base"><collision><geometry><sphere radius=".1"/></geometry></collision></link>
          <link name="arm"><inertial><mass value="1"/><inertia ixx=".01" iyy=".01" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial>
          <collision><geometry><sphere radius=".1"/></geometry></collision></link>
          <joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/>
          <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="10" velocity="10"/></joint></robot>'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "overlap.urdf"
            path.write_text(xml)
            for adjacent, expected in ((False, 0), (True, 1)):
                sim = Unisis(backend="mujoco", device=Device.CPU, service=None)
                sim.initialize()
                try:
                    sim.add_entity({"type": "plane", "position": [0, 0, -.5]})
                    sim.add_entity({"type": "urdf", "file": str(path), "use_fixed_base": True,
                                    "enable_adjacent_collision": adjacent})
                    sim.create_scene(show_viewer=False, enable_unity_sync=False)
                    scene = sim.get_scene()
                    self.assertEqual(scene.data.ncon, expected)
                    state = MuJoCoStateCollector().collect_state(scene)
                    self.assertEqual(len(state["entities"]), 2)
                    robot_links = state["entities"][1]["links"]
                    self.assertEqual({link["name"] for link in robot_links}, {"robot_root_body", "base", "arm"})
                    for link in robot_links:
                        self.assertEqual(link["idx_local"], link["idx"] - 1)
                        np.testing.assert_allclose(link["position"], scene.data.xpos[link["idx"]])
                    np.testing.assert_allclose(state["entities"][0]["position"], [0, 0, -.5])
                finally:
                    sim.close_scene()

    def test_last_mesh_is_exported_and_matches_all_owned_link_poses(self):
        import mujoco

        from unisis.engine.data.collectors.mujoco_mesh import MuJoCoMeshCollector
        from unisis.engine.data.collectors.mujoco_state import MuJoCoStateCollector
        from unisis.engine.mujoco_engine import _MuJoCoSceneWrapper
        from unisis.scene.entities.mujoco_entity import MuJoCoEntity
        model = mujoco.MjModel.from_xml_string('''<mujoco><asset>
          <mesh name="last" vertex="0 0 0  1 0 0  0 1 0  0 0 1" face="0 2 1 0 1 3 0 3 2 1 2 3"/>
          </asset><worldbody><body name="base"><body name="hand" pos="1 2 3">
          <geom type="mesh" mesh="last" contype="0" conaffinity="0"/>
          </body></body><body name="other" pos="4 5 6"><geom size=".1"/></body>
          </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        entity = MuJoCoEntity("robot", "urdf")
        entity._bind_mujoco(model, data, body_id=1)
        entity._set_idx(0)
        scene = _MuJoCoSceneWrapper()
        scene.model, scene.data, scene.entity_refs = model, data, [entity]
        meshes = MuJoCoMeshCollector().collect_mesh_data(entity)["links"]
        self.assertEqual(len(meshes), 1)
        geom = meshes[0]["geoms"][0]
        self.assertEqual(len(geom["vertices"]), 12)
        self.assertEqual(len(geom["faces"]), 12)
        links = MuJoCoStateCollector().collect_state(scene)["entities"][0]["links"]
        self.assertEqual({link["name"] for link in links}, {"base", "hand"})
        self.assertIn(meshes[0]["link_idx_local"], [link["idx_local"] for link in links])

    def test_scene_composition_preserves_native_model(self):
        import mujoco

        from unisis.engine.mujoco_engine import _MuJoCoSceneWrapper
        from unisis.scene.entities.mujoco_entity import MuJoCoEntity

        xml = """<mujoco><option timestep=".007"/><default><joint damping="2"/></default>
        <worldbody><body name="arm"><joint name="j" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
        <tendon><fixed name="t"><joint joint="j" coef="1"/></fixed></tendon>
        <actuator><position tendon="t" kp="100"/></actuator><sensor><jointpos name="position" joint="j"/></sensor></mujoco>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot.xml"
            path.write_text(xml)
            native = mujoco.MjModel.from_xml_path(str(path))
            for extra in (False, True):
                scene = _MuJoCoSceneWrapper()
                self.addCleanup(scene.close)
                robot = MuJoCoEntity("robot", "mjcf")
                scene.add_entity_config({"type": "mjcf", "file": str(path)}, robot)
                if extra:
                    scene.add_entity_config(
                        {"type": "box", "position": [2, 0, 0]},
                        MuJoCoEntity("box", "box"),
                    )
                scene.build()
                self.assertEqual(scene.model.opt.timestep, native.opt.timestep)
                self.assertEqual(scene.model.nu, native.nu)
                self.assertEqual(scene.model.ntendon, native.ntendon)
                self.assertEqual(scene.model.nsensor, native.nsensor)
                np.testing.assert_array_equal(
                    scene.model.dof_damping[:1], native.dof_damping
                )
                np.testing.assert_array_equal(
                    scene.model.actuator_gainprm, native.actuator_gainprm
                )
                self.assertEqual(robot.get_joint_indices(), [0])

    def test_unsupported_composition_never_generates_placeholder_bodies(self):
        from unisis.engine.mujoco_engine import _MuJoCoSceneWrapper
        from unisis.scene.entities.mujoco_entity import MuJoCoEntity

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot.urdf"
            path.write_text('<robot name="r"><link name="base"/></robot>')
            scene = _MuJoCoSceneWrapper()
            scene.add_entity_config(
                {"type": "urdf", "file": str(path)}, MuJoCoEntity("0", "urdf")
            )
            scene.add_entity_config(
                {"type": "body_ref", "body_name": "base"}, MuJoCoEntity("1", "body_ref")
            )
            with self.assertRaisesRegex(
                NotImplementedError, "body_ref requires an MJCF scene"
            ):
                scene.build()
            self.assertIsNone(scene.model)
            self.assertFalse(scene._built)

            usd_scene = _MuJoCoSceneWrapper()
            usd_scene.add_entity_config(
                {"type": "usd", "file": str(path)}, MuJoCoEntity("usd", "usd")
            )
            with self.assertRaisesRegex(
                NotImplementedError, "cannot import entity type 'usd'"
            ):
                usd_scene.build()
            self.assertIsNone(usd_scene.model)
            self.assertFalse(usd_scene._built)

    def make_entity(self, actuator='position joint="j" kp="100" kv="10" gear="2"'):
        import mujoco

        from unisis.scene.entities.mujoco_entity import MuJoCoEntity

        model = mujoco.MjModel.from_xml_string(f"""<mujoco><option gravity="0 0 0"/>
        <worldbody><body name="root"><body><joint name="j" type="slide"/><geom size=".1" mass="1"/></body></body></worldbody>
        <actuator><{actuator}/></actuator></mujoco>""")
        data = mujoco.MjData(model)
        entity = MuJoCoEntity("r", "mjcf")
        entity._bind_mujoco(model, data, body_id=1)
        return model, data, entity

    def test_root_pose_changes_do_not_write_joint_coordinates(self):
        model, data, entity = self.make_entity()
        data.qpos[:] = 0.2
        data.qvel[:] = 0.3
        entity.set_position([1, 2, 3])
        entity.set_rotation([1, 0, 0, 0])
        np.testing.assert_array_equal(data.qpos, [0.2])
        np.testing.assert_array_equal(data.qvel, [0.3])
        np.testing.assert_array_equal(model.body_pos[1], [1, 2, 3])
        entity._body_id = -1
        entity._qpos_slice = (0, 1)
        with self.assertRaises(NotImplementedError):
            entity.set_position([4, 5, 6])
        np.testing.assert_array_equal(data.qpos, [0.2])
        entity._body_id = 0
        with self.assertRaises(NotImplementedError):
            entity.set_position([4, 5, 6])
        np.testing.assert_array_equal(model.body_pos[0], [0, 0, 0])

    def test_zero_gains_force_limits_and_mode_switching(self):
        import mujoco

        model, data, entity = self.make_entity()
        entity.set_joint_gains(0, 0, [0])
        entity.control_joint_positions([0.2], [0])
        self.assertEqual(model.actuator_gainprm[0, 0], 0)
        entity.set_joint_gains(100, 10, [0])
        entity.control_joint_positions([0.2], [0])
        self.assertEqual(
            model.actuator_gainprm[0, 0], 25
        )  # joint-space gain / gear squared
        self.assertAlmostEqual(data.ctrl[0], 0.4)
        entity.set_joint_force_range(-3, 3, [0])
        entity.control_joint_forces([10], [0])
        mujoco.mj_forward(model, data)
        self.assertAlmostEqual(data.qfrc_actuator[0], 3)
        self.assertNotIn(0, entity._target_qpos)
        entity.control_joint_positions([0.1], [0])
        self.assertNotIn(0, entity._force_targets)
        self.assertEqual(model.actuator_gainprm[0, 0], 25)
        self.assertAlmostEqual(data.ctrl[0], 0.2)
        np.testing.assert_array_equal(data.qpos, [0])

    def test_separate_gain_setters_keep_the_other_component(self):
        model, data, entity = self.make_entity()
        entity.set_dofs_kp([200], [0])
        entity.set_dofs_kv([30], [0])
        self.assertEqual(model.actuator_gainprm[0, 0], 50)
        self.assertEqual(model.actuator_biasprm[0, 2], -7.5)

    def test_motor_gain_and_gear_are_inverted_for_force_command(self):
        import mujoco

        model, data, entity = self.make_entity('general joint="j" gainprm="2" gear="3"')
        entity.control_joint_forces([12], [0])
        mujoco.mj_forward(model, data)
        self.assertAlmostEqual(data.ctrl[0], 2)
        self.assertAlmostEqual(data.qfrc_actuator[0], 12)


if __name__ == "__main__":
    unittest.main()
