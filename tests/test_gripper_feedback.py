"""Replay feedback uses the same total-opening units as gripper commands."""

import unittest
from types import SimpleNamespace

import numpy as np

from unisis.synthesis.adapters.franka_adapter import (
    GenesisFrankaAdapter,
    NewtonFrankaAdapter,
)
from unisis.synthesis.adapters.r5a_adapter import GenesisR5aAdapter
from unisis.synthesis.adapters.realbot29_adapter import GenesisRealbot29Adapter
from unisis.synthesis.adapters.rizon4_adapter import GenesisRizon4Adapter
from unisis.synthesis.adapters.umi_adapter import GenesisUmiAdapter
from unisis.synthesis.env.base_env import _get_gripper_opening


def backend(positions):
    values = np.asarray(positions, dtype=float)
    return SimpleNamespace(
        get_dofs_position=lambda indices: values[indices],
        get_dof_positions=lambda indices: (
            values if indices is None else values[indices]
        ),
    )


class GripperFeedbackTests(unittest.TestCase):
    def test_parallel_fingers_sum_measured_dofs_not_last_qpos(self):
        for cls in (GenesisFrankaAdapter, GenesisR5aAdapter, GenesisUmiAdapter):
            with self.subTest(adapter=cls.__name__):
                adapter = cls(backend([4, 0.02, 5, 0.03, 6]), fingers_dof=[1, 3])
                self.assertAlmostEqual(_get_gripper_opening(adapter), 0.05)

    def test_single_width_driver_is_not_doubled(self):
        adapter = GenesisRizon4Adapter(backend([4, 0.06, 5]), fingers_dof=[1])
        self.assertAlmostEqual(_get_gripper_opening(adapter), 0.06)

    def test_rotary_driver_feedback_inverts_command_mapping(self):
        for width in (0, 0.045, 0.09):
            adapter = GenesisRealbot29Adapter(backend([0, 0, 4]), fingers_dof=[1])
            angle = adapter.opening_width_to_finger_qpos(width)
            adapter.robot_entity = backend([0, angle, 4])
            self.assertAlmostEqual(_get_gripper_opening(adapter), width)

    def test_legacy_newton_fingers_use_total_width(self):
        adapter = NewtonFrankaAdapter(
            backend([0, 0.01, 0, 0.03, 2]), fingers_dof=[1, 3]
        )
        self.assertAlmostEqual(_get_gripper_opening(adapter), 0.04)

    def test_nonfinite_feedback_fails(self):
        adapter = GenesisFrankaAdapter(backend([0, float("nan")]), fingers_dof=[1])
        with self.assertRaisesRegex(ValueError, "finite"):
            _get_gripper_opening(adapter)

    def test_cube_replay_reuses_shared_feedback(self):
        from examples.synthesis.recorder.replay_cube_dataset import (
            _get_gripper_opening as cube_opening,
        )

        self.assertIs(cube_opening, _get_gripper_opening)


if __name__ == "__main__":
    unittest.main()
