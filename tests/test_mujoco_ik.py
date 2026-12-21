"""IK and servo commands must not teleport MuJoCo simulation state."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('mujoco') and importlib.util.find_spec('mink'),
                     'requires MuJoCo and Mink')
class MuJoCoIKTests(unittest.TestCase):
    def setUp(self):
        import mink
        import mujoco

        from unisis.engine.mujoco_engine import _MuJoCoSceneWrapper
        from unisis.scene.entities.mujoco_entity import MuJoCoEntity
        self.model = mujoco.MjModel.from_xml_string('''<mujoco>
          <option gravity="0 0 0" timestep=".002" integrator="implicitfast"/>
          <worldbody>
            <body name="hand"><joint name="joint" type="slide" axis="1 0 0"/>
              <geom type="sphere" size=".1" mass="1"/></body>
            <body pos="0 1 0"><joint name="passive" type="slide" axis="1 0 0"/>
              <geom type="sphere" size=".1" mass="1"/></body>
          </worldbody>
          <actuator><position joint="joint" kp="100" kv="10" forcerange="-20 20"/></actuator>
        </mujoco>''')
        config = mink.Configuration(self.model)
        self.data = config.data
        self.entity = MuJoCoEntity('robot', 'mjcf')
        self.scene = _MuJoCoSceneWrapper()
        self.scene.model, self.scene.data = self.model, self.data
        self.scene._built = True
        self.scene.entity_refs = [self.entity]
        self.entity._bind_mujoco(self.model, self.data, actuator_indices=[0],
                                 mink_configuration=config, scene_ref=self.scene)
        self.data.qvel[:] = [.2, .3]
        self.data.ctrl[:] = .1
        mujoco.mj_forward(self.model, self.data)

    def snapshot(self):
        return {k: getattr(self.data, k).copy() for k in
                ('qpos', 'qvel', 'ctrl', 'qfrc_applied', 'xpos', 'xquat', 'qacc_warmstart')}

    def assert_snapshot(self, before):
        self.assertIs(self.scene.data, self.data)
        self.assertIs(self.entity._data, self.data)
        for k, expected in before.items():
            np.testing.assert_array_equal(getattr(self.data, k), expected)

    def test_ik_and_failed_solve_are_read_only(self):
        before = self.snapshot()
        result = self.entity.inverse_kinematics([.3, 0, 0], 'hand',
                     init_qpos=[.1, 0], dofs_idx_local=[0], return_error=True)
        self.assertGreater(result[0][0], .1)
        self.assert_snapshot(before)
        with patch.object(self.entity._mink_ik, 'solve_pose_wxyz', side_effect=RuntimeError('injected')):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                self.entity.inverse_kinematics([.3, 0, 0], 'hand')
        self.assert_snapshot(before)

    def test_servo_moves_only_when_physics_steps_and_preserves_passive_velocity(self):
        q, v = self.data.qpos.copy(), self.data.qvel.copy()
        self.entity.set_joint_gains([200], [20], [0])
        self.entity.control_joint_positions([.3], [0])
        np.testing.assert_array_equal(self.data.qpos, q)
        np.testing.assert_array_equal(self.data.qvel, v)
        self.assertEqual(self.model.actuator_gainprm[0, 0], 200)
        self.assertEqual(self.model.actuator_biasprm[0, 2], -20)
        for _ in range(300):
            self.scene.step()
        self.assertAlmostEqual(self.data.qpos[0], .3, delta=.005)
        self.assertAlmostEqual(self.data.qvel[1], .3)
        self.assertLessEqual(abs(self.data.actuator_force[0]), 20)

    def test_invalid_control_does_not_partially_apply(self):
        before = self.snapshot()
        for q, ids in (([float('nan')], [0]), ([.3], [10]), ([.3, .2], [0])):
            with self.assertRaises(ValueError):
                self.entity.control_joint_positions(q, ids)
            self.assert_snapshot(before)

    def test_fixed_joint_tendon_uses_authored_transmission(self):
        import mujoco
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body><joint name="finger1" type="slide"/><geom size=".1" mass="1"/></body>
          <body pos="1 0 0"><joint name="finger2" type="slide"/><geom size=".1" mass="1"/></body>
          </worldbody><tendon><fixed name="grip"><joint joint="finger1" coef=".5"/>
          <joint joint="finger2" coef=".5"/></fixed></tendon>
          <actuator><general tendon="grip" gainprm="1" biastype="affine"
          biasprm="0 -100 -10" ctrlrange="0 4"/></actuator></mujoco>''')
        data = mujoco.MjData(model)
        self.entity._bind_mujoco(model, data)
        self.entity.control_joint_positions([.02, .04], [0, 1])
        self.assertAlmostEqual(data.ctrl[0], 3)
        np.testing.assert_array_equal(data.qpos, [0, 0])
        np.testing.assert_array_equal(data.qfrc_applied, [0, 0])

    def test_franka_urdf_tracks_with_native_servos_and_effort_limits(self):
        import math
        import xml.etree.ElementTree as ET
        from pathlib import Path

        from examples.robot.franka._model import FR3_INITIAL_POSE, FR3_URDF, JOINTS_FR3
        from unisis import Unisis
        from unisis.engine.config import Device, SimOptionsConfig
        if not Path(FR3_URDF).is_file():
            self.skipTest('requires Franka assets')
        sim = Unisis(backend='mujoco', device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        robot = sim.add_entity({'type': 'urdf', 'file': FR3_URDF, 'use_fixed_base': True})
        sim.create_scene(auto_build=False, show_viewer=False, enable_unity_sync=False,
                         sim_options=SimOptionsConfig(dt=.002))
        sim.build_scene()
        ids = robot.get_joint_indices(list(JOINTS_FR3))
        robot.set_dofs_position(FR3_INITIAL_POSE, ids)
        robot.set_joint_gains([4500,4500,3500,3500,2000,2000,2000,100,100],
                              [450,450,350,350,200,200,200,10,10], ids)
        model = sim.get_scene().model
        limits = {j.attrib['name']: float(j.find('limit').attrib['effort'])
                  for j in ET.parse(FR3_URDF).getroot().findall('joint')
                  if j.get('type') in ('revolute', 'prismatic')}
        np.testing.assert_allclose(model.actuator_forcerange[:, 1], [limits[n] for n in JOINTS_FR3])
        errors = []
        for step in range(900):
            angle = 2 * math.pi * .6 * step * .002
            target = [.5, .2 * math.sin(angle), .15 + .15 * (1 + math.sin(angle - math.pi/2))]
            q, = robot.inverse_kinematics(target, 'fr3_link7')
            robot.control_joint_positions(q[ids], ids)
            sim.step()
            self.assertTrue(np.isfinite(sim.get_scene().data.qpos).all())
            if step >= 400:
                errors.append(np.linalg.norm(robot.get_link_pose('fr3_link7')[0] - target))
        self.assertLess(float(np.mean(errors)), .1)
        self.assertLess(max(errors), .2)


if __name__ == '__main__':
    unittest.main()
