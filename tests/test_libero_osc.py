"""Real Steel checks for official OSC frame conversion and reset ownership."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from examples.policies.libero_gripper import GRASP_CENTER_IN_HAND, LiberoPolicyEvalEnv
from examples.policies.libero_osc import CONTROL_MODE, NewtonOSCPolicyEvalEnv
from examples.policies.pi05_genesis import normalized_to_delta, policy_to_hand_delta

ROOT = Path(__file__).resolve().parents[1]
GENESIS_SPEC = importlib.util.find_spec("genesis")
PANDA = (
    Path(GENESIS_SPEC.origin).parent / "assets/xml/franka_emika_panda/panda.xml"
    if GENESIS_SPEC and GENESIS_SPEC.origin else Path("/nonexistent/panda.xml")
)


class NewtonOSCImportTests(unittest.TestCase):
    def test_importing_policy_controller_keeps_newton_optional(self):
        result = subprocess.run(
            [sys.executable, "-c", """
import sys

class MissingNewton:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'newton', 'warp'}:
            raise ModuleNotFoundError(fullname, name=fullname)

sys.meta_path.insert(0, MissingNewton())
import examples.policies.libero_osc
assert 'newton' not in sys.modules
assert 'warp' not in sys.modules
"""],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(
    importlib.util.find_spec("newton") and PANDA.is_file(),
    "requires Newton and cached Panda MJCF assets",
)
class NewtonOSCPhysicsTests(unittest.TestCase):
    @contextmanager
    def make_env(self, cls=NewtonOSCPolicyEvalEnv):
        import yaml

        from unisis.engine.config import Device
        from unisis.synthesis.adapters.franka_adapter import NewtonFrankaAdapter
        from unisis.synthesis.env.base_env import BaseEnvConfig

        config = next(
            item for item in yaml.safe_load(
                (ROOT / "examples/policies/scenes/libero_object_0.yaml").read_text()
            )["entities"] if item["id"] == "franka"
        )
        with tempfile.TemporaryDirectory() as directory:
            marker_xml = Path(directory) / "marker.xml"
            marker_xml.write_text(
                '<mujoco><worldbody><body name="marker"><freejoint/>'
                '<geom type="box" size=".01 .01 .01" mass=".1"/>'
                '</body></worldbody></mujoco>'
            )
            env = cls(BaseEnvConfig(
                backend="newton", device=Device.CPU, enable_unity_sync=False,
                dt=.002, gravity=(0, 0, -9.81),
                scene_kwargs={
                    "newton_solver": "steel", "add_ground_plane": False,
                    "steel_options": {"drive_mode": "rows", "articulation_constraint_max": 1024},
                },
            ))
            try:
                env.initialize()
                # This free joint separates global DOF and coordinate indices,
                # and must retain gravity while the robot is compensated.
                env.add_entity({
                    "type": "mjcf", "file": str(marker_xml), "position": [2, 0, 5],
                })
                env.add_robot({
                    "type": "mjcf", "file": str(PANDA), "position": config["position"],
                    "gravity_compensation": 1.0,
                }, adapter_cls=NewtonFrankaAdapter, adapter_kwargs=config["robot_adapter_kwargs"])
                env.create_scene(auto_build=False)
                env.build_for_policy_eval(replay_hz=20)
                env.sim.get_scene().nan_recovery = "raise"
                yield env
            finally:
                env.close()

    @staticmethod
    def snapshot(env):
        state = env.sim.get_scene().state_0
        return {
            name: getattr(state, name).numpy().copy()
            for name in ("joint_q", "joint_qd", "body_q", "body_qd")
        }

    def assert_same_snapshot(self, actual, expected):
        for name in expected:
            with self.subTest(state_array=name):
                np.testing.assert_array_equal(actual[name], expected[name])

    def assert_control_ownership(self, env):
        adapter = env.require_robot_adapter()
        robot = adapter.robot_entity
        scene = env.sim.get_scene()
        global_dofs = np.asarray(robot._backend_entity._global_dof_indices)
        arm = global_dofs[adapter.get_motion_joint_indices()]
        fingers = global_dofs[adapter.fingers_dof]
        self.assertEqual(robot._force_mode, set(adapter.get_motion_joint_indices()))
        np.testing.assert_array_equal(scene.model.joint_target_ke.numpy()[arm], 0)
        np.testing.assert_array_equal(scene.model.joint_target_kd.numpy()[arm], 0)
        np.testing.assert_array_equal(scene.model.joint_target_ke.numpy()[fingers], [1000, 1000])
        np.testing.assert_array_equal(scene.model.joint_target_kd.numpy()[fingers], [0, 0])
        np.testing.assert_array_equal(scene.control.joint_f.numpy()[fingers], [0, 0])
        np.testing.assert_array_equal(scene.control.joint_f.numpy()[:6], 0)
        limits = scene.model.joint_effort_limit.numpy()
        np.testing.assert_array_equal(limits[arm], [87, 87, 87, 87, 12, 12, 12])
        np.testing.assert_array_equal(limits[fingers], [20, 20])
        self.assertTrue(np.all(np.abs(scene.control.joint_f.numpy()[arm]) <= limits[arm]))

    def test_reset_restores_ik_initial_state_then_force_control_without_owning_fingers(self):
        with self.make_env(LiberoPolicyEvalEnv) as baseline:
            baseline.reset_episode(settle_steps=200, num_steps_wait=10)
            expected = self.snapshot(baseline)
            arm = baseline.require_robot_adapter().get_motion_joint_indices()
            ids = baseline.require_robot_adapter().robot_entity._backend_entity._global_dof_indices
            expected_arm_gains = baseline.sim.get_scene().model.joint_target_ke.numpy()[np.asarray(ids)[arm]]

        with self.make_env() as env:
            scene = env.sim.get_scene()
            adapter = env.require_robot_adapter()
            controller = env._osc
            shape_labels = list(scene.model.shape_label)
            env.build_for_policy_eval(replay_hz=20)
            self.assertIs(env._osc, controller)
            self.assertEqual(list(scene.model.shape_label), shape_labels)
            self.assertEqual(sum(label.endswith(env.TOOL_SITE) for label in shape_labels), 1)
            warmup_modes = []
            original_control = adapter.control_motion_qpos

            def observe_warmup(*args, **kwargs):
                result = original_control(*args, **kwargs)
                warmup_modes.append(env._osc_enabled)
                self.assertFalse(adapter.robot_entity._force_mode)
                ids = np.asarray(adapter.robot_entity._backend_entity._global_dof_indices)[arm]
                np.testing.assert_array_equal(scene.model.joint_target_ke.numpy()[ids], expected_arm_gains)
                return result

            for episode in range(2):
                with self.subTest(episode=episode), patch.object(
                    adapter, "control_motion_qpos", side_effect=observe_warmup
                ):
                    env.reset_episode(settle_steps=200, num_steps_wait=10)
                self.assert_same_snapshot(self.snapshot(env), expected)
                self.assert_control_ownership(env)
                metadata = env.controller_metadata()
                self.assertEqual(metadata["executed_osc_substeps"], 0)
                self.assertEqual(metadata["controlled_global_dofs"], list(range(6, 13)))
                self.assertEqual(metadata["control_mode"], CONTROL_MODE)
                self.assertEqual(metadata["public_class"], "newton.controllers.ControllerOperationalSpace")
                self.assertFalse(metadata["coriolis_compensation_added"])
                self.assertFalse(metadata["controller_gravity_compensation"])
                self.assertEqual(metadata["body_gravity_compensation"], 1.0)
                self.assertEqual(metadata["controller_update_hz"], 500)
                self.assertEqual(metadata["target_update_hz"], 20)
                np.testing.assert_array_equal(
                    metadata["nullspace_reference_q"], adapter.get_current_qpos()[arm]
                )
                np.testing.assert_allclose(
                    metadata["tool_transform_body_xyzw"], [[0, 0, .103, 0, 0, 0, 1]], atol=1e-8
                )
                json.dumps(metadata, allow_nan=False)
                initial_hand = adapter.get_ee_pose()[0].copy()
                initial_marker_z = float(scene.state_0.joint_q.numpy()[2])
                state = env.step_action([0, 0, 0, 0, 0, 0, 1], sync_reference=True)
                self.assert_control_ownership(env)
                self.assertAlmostEqual(state["target_gripper_opening"], .07, places=12)
                self.assertLess(np.linalg.norm(state["actual_ee_pos"] - initial_hand), .001)
                self.assertLess(float(scene.state_0.joint_q.numpy()[2]), initial_marker_z)
                self.assertEqual(env.controller_metadata()["executed_osc_substeps"], 25)
                self.assertGreater(env.controller_metadata()["max_applied_torque_Nm"], 0)
                scene.solver.check_constraint_capacity()
            self.assertEqual(warmup_modes, [False] * 20)

    def test_physical_hand_delta_reconstructs_tcp_target_and_world_rotation_once(self):
        with self.make_env() as env:
            env.reset_episode(settle_steps=200, num_steps_wait=10)
            adapter = env.require_robot_adapter()
            hand_pos, hand_wxyz = adapter.get_ee_pose()
            hand_xyzw = np.asarray(hand_wxyz)[[1, 2, 3, 0]]
            rotation = Rotation.from_quat(hand_xyzw)
            action = np.array([.08, -.04, .02, .02, -.03, .04, 1])
            scaled = normalized_to_delta(action)
            physical_hand_delta = policy_to_hand_delta(action, hand_xyzw)
            expected_tcp = hand_pos + rotation.apply(GRASP_CENTER_IN_HAND) + scaled[:3]
            expected_rotation = Rotation.from_rotvec(scaled[3:6]) * rotation

            state = env.step_action(physical_hand_delta, sync_reference=True)

            np.testing.assert_allclose(state["target_tcp_pos"], expected_tcp, atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                state["target_ee_pos"], expected_tcp - expected_rotation.apply(GRASP_CENTER_IN_HAND),
                atol=1e-12, rtol=0,
            )
            np.testing.assert_allclose(
                Rotation.from_quat(state["target_ee_quat"][[1, 2, 3, 0]]).as_matrix(),
                expected_rotation.as_matrix(), atol=1e-12, rtol=0,
            )
            np.testing.assert_array_equal(
                env._osc_input.desired_tool_pose_operational.numpy(),
                np.r_[expected_tcp, expected_rotation.as_quat()].astype(np.float32)[None],
            )
            self.assert_control_ownership(env)
            self.assertTrue(np.isfinite(state["actual_tcp_pos"]).all())

            # The public replay API still supports accumulating from the last
            # target, while sync_reference=True deliberately uses measured pose.
            next_delta = np.array([.001, 0, 0, 0, 0, 0, 0])
            accumulated = env.step_action(next_delta, sync_reference=False)
            np.testing.assert_allclose(
                accumulated["target_ee_pos"], state["target_ee_pos"] + next_delta[:3], atol=1e-12,
            )
            measured_hand = adapter.get_ee_pose()[0].copy()
            measured = env.step_action(np.zeros(7), sync_reference=True)
            np.testing.assert_allclose(measured["target_ee_pos"], measured_hand, atol=1e-12)
            self.assertEqual(env.controller_metadata()["executed_osc_substeps"], 75)
            self.assert_control_ownership(env)

            before = self.snapshot(env)
            with self.assertRaisesRegex(ValueError, "finite physical hand-delta"):
                env.step_action([0, 0, 0, np.nan, 0, 0, 0], sync_reference=True)
            self.assert_same_snapshot(self.snapshot(env), before)
            self.assertEqual(env.controller_metadata()["executed_osc_substeps"], 75)


if __name__ == "__main__":
    unittest.main()
