"""Genesis IK coordinate conversion must not use live physics as scratch space."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

URDF = (
    Path(__file__).resolve().parents[1]
    / "assets/franka_emika_panda/urdf/fr3_franka_hand.urdf"
)


@unittest.skipUnless(
    importlib.util.find_spec("genesis") and URDF.is_file(),
    "requires Genesis and Franka assets",
)
class GenesisIKTests(unittest.TestCase):
    def test_floating_base_seed_and_solution_preserve_live_state(self):
        from examples.robot.franka._model import FR3_INITIAL_POSE, JOINTS_FR3
        from unisis import Unisis
        from unisis.engine.config import Device, SimOptionsConfig

        sim = Unisis(backend="genesis", device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        robot = sim.add_entity(
            {
                "type": "urdf",
                "file": str(URDF),
                "use_fixed_base": False,
                "position": [0, 0, 1],
            }
        )
        sim.create_scene(
            auto_build=False,
            show_viewer=False,
            enable_unity_sync=False,
            sim_options=SimOptionsConfig(dt=0.002),
        )
        sim.build_scene()
        be = robot._backend_entity
        robot.set_dofs_position(
            FR3_INITIAL_POSE, robot.get_joint_indices(list(JOINTS_FR3))
        )
        first = robot.get_joint_indices(["fr3_joint1"])[0]
        robot.set_joint_gains(0, 0, ["fr3_joint1"])
        self.assertEqual(float(be.get_dofs_kp().cpu().numpy()[first]), 0)
        robot.set_joint_gains(123, 12, ["fr3_joint1"])
        self.assertEqual(float(be.get_dofs_kp().cpu().numpy()[first]), 123)
        with self.assertRaises(ValueError):
            robot.set_joint_gains(float("nan"), 1, ["fr3_joint1"])
        with self.assertRaises(ValueError):
            robot.set_dofs_position([float("nan")], [first])
        # Include nontrivial base rotation and velocity, which the old conversion erased.
        dofs = be.get_dofs_position().cpu().numpy().copy()
        dofs[3:6] = [0.1, -0.2, 0.3]
        be.set_dofs_position(dofs)
        be.set_dofs_velocity([0.1] * be.n_dofs)
        qpos = be.get_qpos().cpu().numpy().copy()
        np.testing.assert_allclose(
            robot._convert_joint_positions(qpos, to_qpos=False), dofs, atol=1e-6
        )
        np.testing.assert_allclose(
            robot._convert_joint_positions(dofs, to_qpos=True), qpos, atol=1e-6
        )

        def snapshot():
            out = []
            for k in (
                "get_qpos",
                "get_dofs_velocity",
                "get_links_pos",
                "get_links_quat",
                "get_dofs_control_force",
            ):
                val = getattr(be, k)()
                out.append(None if val is None else val.cpu().numpy().copy())
            return out

        before = snapshot()
        with (
            patch.object(be, "set_qpos", side_effect=AssertionError("IK wrote qpos")),
            patch.object(
                be, "set_dofs_position", side_effect=AssertionError("IK wrote DOFs")
            ),
        ):
            for seed in (None, dofs, qpos):
                result = robot.inverse_kinematics(
                    [0.5, 0, 1.3], "fr3_link7", init_qpos=seed, return_error=True
                )
                self.assertEqual(result[0].size, be.n_dofs)
                self.assertTrue(np.isfinite(result[0]).all())
                for actual, expected in zip(snapshot(), before):
                    if expected is None:
                        self.assertIsNone(actual)
                    else:
                        np.testing.assert_array_equal(actual, expected)
            with patch.object(
                be, "inverse_kinematics", side_effect=RuntimeError("injected")
            ):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    robot.inverse_kinematics([0.5, 0, 1.3], "fr3_link7", init_qpos=dofs)
            for actual, expected in zip(snapshot(), before):
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
