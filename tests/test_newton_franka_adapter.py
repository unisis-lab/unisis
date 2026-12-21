"""Newton synthesis control must retain Panda names, frames, and finger ownership."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from unisis.synthesis.adapters.franka_adapter import NewtonFrankaAdapter

ROOT = Path(__file__).resolve().parents[1]
GENESIS_SPEC = importlib.util.find_spec("genesis")
PANDA = (
    Path(GENESIS_SPEC.origin).parent / "assets/xml/franka_emika_panda/panda.xml"
    if GENESIS_SPEC and GENESIS_SPEC.origin else Path("/nonexistent/panda.xml")
)


class NewtonFrankaMappingTests(unittest.TestCase):
    def entity(self, names):
        return SimpleNamespace(
            get_joint_names=lambda: list(names),
            get_joint_indices=lambda requested: [
                names.index(name) for name in requested if name in names
            ],
        )

    def test_panda_mapping_uses_names_even_when_local_dofs_are_permuted(self):
        names = list(NewtonFrankaAdapter.PANDA_JOINT_NAMES)
        names = names[7:] + names[:7]
        adapter = NewtonFrankaAdapter(self.entity(names))
        self.assertEqual(adapter.get_motion_joint_indices(), list(range(2, 9)))
        self.assertEqual(adapter.fingers_dof, [0, 1])
        self.assertEqual(adapter.resolve_joint_index("joint1"), 2)
        with self.assertRaisesRegex(ValueError, "Unknown joint"):
            adapter.resolve_joint_index("missing")

    def test_fr3_mapping_and_missing_joint_rejection(self):
        names = list(NewtonFrankaAdapter.JOINT_NAMES)
        adapter = NewtonFrankaAdapter(self.entity(names))
        self.assertEqual(adapter.get_motion_joint_indices(), list(range(7)))
        self.assertEqual(adapter.fingers_dof, [7, 8])
        invalid = NewtonFrankaAdapter(self.entity(names[:-1]))
        with self.assertRaisesRegex(ValueError, "all nine named joints"):
            invalid.get_motion_joint_indices()
        wrong_fingers = NewtonFrankaAdapter(self.entity(names), fingers_dof=[0, 1])
        with self.assertRaisesRegex(ValueError, "fingers_dof"):
            wrong_fingers.get_motion_joint_indices()


@unittest.skipUnless(
    importlib.util.find_spec("newton") and importlib.util.find_spec("mujoco") and PANDA.is_file(),
    "requires Newton, MuJoCo, and cached Panda MJCF assets",
)
class NewtonFrankaPhysicsTests(unittest.TestCase):
    def test_mjcf_hand_frame_ik_and_arm_servo_preserve_finger_commands(self):
        import mujoco
        import yaml

        from unisis.engine.config import Device
        from unisis.synthesis.engines.grasp.geometry import quat_to_rotmat_wxyz
        from unisis.synthesis.env.base_env import BaseEnvConfig, UnisisBaseEnv

        config = next(
            item for item in yaml.safe_load(
                (ROOT / "examples/policies/scenes/libero_object_0.yaml").read_text()
            )["entities"] if item["id"] == "franka"
        )
        default = np.asarray(config["robot_adapter_kwargs"]["default_qpos"])
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        marker_xml = Path(directory.name) / "marker.xml"
        marker_xml.write_text(
            '<mujoco><worldbody><body name="marker"><freejoint/>'
            '<geom type="box" size=".01 .01 .01" mass=".1"/>'
            '</body></worldbody></mujoco>'
        )
        env = UnisisBaseEnv(BaseEnvConfig(
            backend="newton", device=Device.CPU, enable_unity_sync=False,
            dt=.002, gravity=(0, 0, 0),
            scene_kwargs={"newton_solver": "steel", "steel_options": {"drive_mode": "rows"}},
        ))
        env.initialize()
        sim = env.sim
        self.addCleanup(env.close)
        marker = env.add_entity({
            "type": "mjcf", "file": str(marker_xml), "position": [2, 0, .5],
        })
        robot = env.add_robot({
            "type": "mjcf", "file": str(PANDA), "position": config["position"],
        }, adapter_cls=NewtonFrankaAdapter, adapter_kwargs={"default_qpos": default})
        adapter = env.require_robot_adapter()
        # Wrist-camera attachment asks for the hand before the physics model exists.
        self.assertEqual(adapter.get_ee_link_name(), "hand")
        env.create_scene(auto_build=False)
        env.build_scene()
        scene = sim.get_scene()
        scene.nan_recovery = "raise"
        self.assertEqual(adapter.joint_names, adapter.PANDA_JOINT_NAMES)
        self.assertEqual(adapter.fingers_dof, [7, 8])
        np.testing.assert_allclose(adapter.get_current_qpos(), default, atol=1e-7)

        native_model = mujoco.MjModel.from_xml_path(str(PANDA))
        native = mujoco.MjData(native_model)
        native.qpos[:] = default
        mujoco.mj_forward(native_model, native)
        hand = native_model.body("hand").id
        pos, quat = adapter.get_ee_pose()
        np.testing.assert_allclose(pos, native.xpos[hand] + config["position"], atol=2e-6)
        np.testing.assert_allclose(
            quat_to_rotmat_wxyz(quat), native.xmat[hand].reshape(3, 3), atol=2e-6
        )
        initial_marker = marker.get_pose()
        snapshot = [scene.state_0.joint_q.numpy().copy(), scene.state_0.body_q.numpy().copy()]
        initial_target = scene.control.joint_target_q.numpy().copy()
        target = pos + [.01, 0, 0]
        solution = adapter.solve_ik_to_pose(target_pos=target, target_quat=quat, init_qpos=default)
        for actual, expected in zip(
            (scene.state_0.joint_q.numpy(), scene.state_0.body_q.numpy()), snapshot
        ):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(solution[adapter.fingers_dof], default[-2:], atol=1e-7)
        adapter.open_gripper(.05)
        adapter.control_motion_qpos(solution)
        finger_targets = [robot._backend_entity._global_target_q_indices[i] for i in adapter.fingers_dof]
        np.testing.assert_allclose(scene.control.joint_target_q.numpy()[finger_targets], [.025, .025])
        for _ in range(250):
            sim.step()
        self.assertTrue(np.isfinite(adapter.get_current_qpos()).all())
        self.assertLess(float(np.linalg.norm(adapter.get_ee_pose()[0] - target)), .005)
        self.assertAlmostEqual(adapter.get_gripper_opening(), .05, delta=.004)
        adapter.apply_grasp_force()
        adapter.release_grasp_force()
        self.assertFalse(robot._force_mode)
        sim.reset_scene()
        np.testing.assert_allclose(adapter.get_current_qpos(), default, atol=1e-7)
        np.testing.assert_allclose(robot.get_dof_velocities(), 0, atol=1e-7)
        np.testing.assert_array_equal(scene.control.joint_target_q.numpy(), initial_target)
        np.testing.assert_allclose(adapter.get_ee_pose()[0], pos, atol=2e-6)
        for actual, expected in zip(marker.get_pose(), initial_marker):
            np.testing.assert_allclose(actual, expected, atol=1e-7)
        sim.step()
        self.assertLess(float(np.linalg.norm(adapter.get_current_qpos() - default)), .001)


if __name__ == "__main__":
    unittest.main()
