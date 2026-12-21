"""Recovery must restore live state, including XPBD's joint buffers."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from unisis.engine.newton_engine import NewtonScene


class Array:
    def __init__(self, values):
        self.values = np.array(values, dtype=float)

    def numpy(self):
        return self.values.copy()

    def assign(self, values):
        self.values[:] = values


class NewtonRecoveryTests(unittest.TestCase):
    def test_live_joints_and_body_state_survive_recovery(self):
        for use_mujoco in (False, True):
            with self.subTest(use_mujoco=use_mujoco):
                scene = NewtonScene.__new__(NewtonScene)
                scene._use_mujoco_solver = use_mujoco
                scene.model = SimpleNamespace(joint_q=Array([0]), joint_qd=Array([0]))
                def state():
                    return SimpleNamespace(
                        joint_q=Array([0.4]), joint_qd=Array([0.2]),
                        body_q=Array([[1, 2, 3, 0, 0, 0, 1]]),
                        body_qd=Array([[1, 2, 3, 4, 5, 6]]), clear_forces=Mock(),
                    )
                scene.state_0, scene.state_1 = state(), state()
                snapshot = scene._snapshot_runtime_state()
                # A joint-only NaN must be detected even while model/body arrays are finite.
                scene.state_0.joint_q.assign([np.nan])
                self.assertFalse(scene._runtime_is_finite())
                for st in (scene.state_0, scene.state_1):
                    for name in ('joint_q', 'joint_qd', 'body_q', 'body_qd'):
                        arr = getattr(st, name)
                        arr.assign(np.full_like(arr.numpy(), np.nan))
                scene._restore_runtime_state(snapshot)
                self.assertTrue(scene._runtime_is_finite())
                for st in (scene.state_0, scene.state_1):
                    for name, key in [('joint_q', 's0_joint_q'), ('joint_qd', 's0_joint_qd'),
                                      ('body_q', 'state0_body_q'), ('body_qd', 'state0_body_qd')]:
                        np.testing.assert_array_equal(getattr(st, name).numpy(), snapshot[key])
                    st.clear_forces.assert_called_once()
                np.testing.assert_array_equal(scene.model.joint_q.numpy(), [0.4])
                np.testing.assert_array_equal(scene.model.joint_qd.numpy(), [0.2])


if __name__ == '__main__':
    unittest.main()
